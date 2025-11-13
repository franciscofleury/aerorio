#!/usr/bin/env python3

"""
Autonomous UAV Mission Script using Behavior Trees (py_trees) and a REST API.

This script implements the "pole passing" mission as described, using a robust,
two-threaded architecture as recommended by best practices.

- Thread 1: FailsafeMonitor (Asyncio Polling)
  - Polls all API telemetry endpoints (/ned, /general, /battery_info) [1]
  - Calls the mock camera() function
  - Updates the thread-safe WorldState object at 10Hz.

- Thread 2: BehaviorTree (Mission Logic)
  - Runs a py_trees [4] Behavior Tree at 2Hz.
  - Reads from WorldState to make decisions.
  - Calls non-blocking API action endpoints (/go_to_ned, /arm, /takeoff) [1]
"""

import asyncio
import aiohttp
import requests
import threading
import time
import math
import random
import logging
import py_trees
from py_trees.behaviour import Behaviour
from py_trees.composites import Sequence, Selector
from py_trees.common import Status

# --- Constants ---------------------------------------------------------------

# API Configuration
API_BASE_URL = "http://127.0.0.1:8000"  # Example API base URL

# Mission Configuration
TARGET_ALTITUDE_METERS = 10.0
WAYPOINT_TOLERANCE_METERS = 1.5
PASS_DISTANCE_METERS = 5.0  # How far to the side to pass the pole
POLE_DETECTION_RANGE_METERS = 15.0 # How close we must be to "see" a pole
POLE_COLORS = ["red", "blue", "green", "yellow", "purple"]
PASS_ORDER = ["right", "left", "right", "left", "right"]

# A mock database of known pole locations (N, E, D) in the 100x100m area
# We fly to these locations to "search" for the poles.
MOCK_POLE_LOCATIONS = {
    "red": {"n": 20.0, "e": 15.0, "d": -TARGET_ALTITUDE_METERS},
    "blue": {"n": 40.0, "e": -10.0, "d": -TARGET_ALTITUDE_METERS},
    "green": {"n": 10.0, "e": 30.0, "d": -TARGET_ALTITUDE_METERS},
    "yellow": {"n": -15.0, "e": -25.0, "d": -TARGET_ALTITUDE_METERS},
    "purple": {"n": -30.0, "e": 20.0, "d": -TARGET_ALTITUDE_METERS},
}

# Failsafe Configuration
BATTERY_FAILSAFE_VOLTAGE = 10.5  # Example voltage

# --- Thread-Safe WorldState --------------------------------------------------

class WorldState:
    """
    A thread-safe class to store the drone's state.
    Updated by the FailsafeMonitor, read by the BehaviorTree.
    """
    def __init__(self):
        self._lock = threading.Lock()
        
        # Telemetry Data
        self._ned_position = {"n": 0.0, "e": 0.0, "d": 0.0}
        self._is_armed = False
        self._altitude = 0.0
        self._battery_voltage = 12.6
        self._sensor_status = {}
        self._errors = {}
        
        # Camera / Mission Data
        self._seen_objects = []
        self._passed_pole_colors = []
        self._current_target_waypoint = None
        self._mission_log = logging.getLogger("MissionLog")
        self._mission_log.addHandler(logging.FileHandler("mission.log"))
        self._mission_log.setLevel(logging.INFO)
        self._current_target_pole = None # Details of the pole we're focused on

    def _log(self, message):
        """Internal log helper"""
        print(f" {message}")
        self._mission_log.info(f"{time.time()}: {message}")

    # --- Setters (Called by FailsafeMonitor) ---
    def update_telemetry(self, ned, battery):
        with self._lock:
            if ned:
                self._ned_position = {
                    "n": ned["info"]["position"]["x"],
                    "e": ned["info"]["position"]["y"],
                    "d": ned["info"]["position"]["z"]
                }
                self._altitude = -ned["info"]["position"]["z"]
            if battery:
                self._battery_voltage = battery["info"]["voltage"]

    def set_seen_objects(self, objects):
        with self._lock:
            self._seen_objects = objects
            
    # --- Getters (Called by BehaviorTree) ---
    def get_ned_position(self):
        with self._lock:
            return self._ned_position.copy()
            
    def get_is_armed(self):
        with self._lock:
            return self._is_armed
            
    def get_altitude(self):
        with self._lock:
            return self._altitude
            
    def get_battery_voltage(self):
        with self._lock:
            return self._battery_voltage

    def get_seen_objects(self):
        with self._lock:
            return self._seen_objects[:]
            
    def get_passed_pole_colors(self):
        with self._lock:
            return self._passed_pole_colors[:]

    # --- Mission Logic (Called by BehaviorTree) ---
    def set_current_target_waypoint(self, waypoint_ned, log_msg=""):
        with self._lock:
            self._current_target_waypoint = waypoint_ned
            if log_msg:
                self._log(log_msg)

    def get_current_target_waypoint(self):
        with self._lock:
            return self._current_target_waypoint

    def set_target_pole(self, pole_obj):
        with self._lock:
            self._current_target_pole = pole_obj
            self._log(f"Targeting pole: {pole_obj['color']}")

    def get_target_pole(self):
        with self._lock:
            return self._current_target_pole

    def mark_pole_as_passed(self, color):
        with self._lock:
            if color not in self._passed_pole_colors:
                self._passed_pole_colors.append(color)
                self._log(f"SUCCESS: Pole '{color}' has been passed.")
                self._current_target_pole = None

# --- Mock Camera Function ----------------------------------------------------

def camera(current_ned_pos, passed_colors):
    """
    Mock camera function as requested.
    It "sees" poles from the MOCK_POLE_LOCATIONS DB if the drone is
    within POLE_DETECTION_RANGE_METERS.
    """
    seen = []
    for color, pos in MOCK_POLE_LOCATIONS.items():
        if color in passed_colors:
            continue
            
        dist_n = current_ned_pos['n'] - pos['n']
        dist_e = current_ned_pos['e'] - pos['e']
        dist_2d = math.sqrt(dist_n**2 + dist_e**2)
        
        # Simulate 5m range and 60-deg FOV (simplified to just range)
        if dist_2d < POLE_DETECTION_RANGE_METERS:
            # Within range, add to seen list
            seen.append({
                "color": color,
                "distance": dist_2d,
                "position_ned": pos  # Return the pole's known NED position
            })
    return seen

# --- FailsafeMonitor Thread (Asyncio Polling) --------------------------------

class FailsafeMonitor(threading.Thread):
    """
    Polls all telemetry endpoints concurrently and updates the WorldState.
    """
    def __init__(self, world_state):
        super().__init__()
        self.world_state = world_state
        self._running = True
        self._start_polling = False  # Add this flag

    async def fetch(self, session, endpoint):
        """Helper to fetch data from a single API endpoint."""
        try:
            async with session.get(f"{API_BASE_URL}{endpoint}") as resp:
                if resp.status == 200:
                    return await resp.json()
                else:
                    print(f"API Error {endpoint}: {resp.status}")
                    return None
        except aiohttp.ClientError as e:
            print(f"API Connection Error {endpoint}: {e}")
            return None

    async def monitor_loop(self):
        """The main async event loop for polling."""
        async with aiohttp.ClientSession() as session:
            while self._running:
                
                if not self._start_polling:
                    await asyncio.sleep(0.1)
                    continue

                # 1. Define all telemetry tasks
                tasks = [
                    self.fetch(session, "/telemetry/ned"),
                    self.fetch(session, "/telemetry/battery_info"),
                ]
                
                # 2. Run all requests concurrently
                results = await asyncio.gather(*tasks, return_exceptions=True)
                
                # 3. Process results and update WorldState
                
                ned_data = results[0] if not isinstance(results, Exception) else None
                battery_data = results[1] if not isinstance(results[1], Exception) else None
                
                self.world_state.update_telemetry(ned_data, battery_data)
                
                # 4. Call the camera() function
                current_pos = self.world_state.get_ned_position()
                passed = self.world_state.get_passed_pole_colors()
                seen_objects = camera(current_pos, passed)
                self.world_state.set_seen_objects(seen_objects)
                
                # 5. Loop at 2Hz
                await asyncio.sleep(0.5)

    def run(self):
        """Called by thread.start()"""
        asyncio.run(self.monitor_loop())

    def stop(self):
        self._running = False
    
    def start_polling(self):
        """Call this to enable NED telemetry polling after takeoff"""
        self._start_polling = True

# --- API Action Helper -------------------------------------------------------

def api_call(endpoint, method='GET', json_data=None):
    """
    Synchronous, non-blocking API call function for BT Actions.
    """
    url = f"{API_BASE_URL}{endpoint}"
    try:
        if method == 'POST':
            response = requests.post(url, json=json_data, timeout=30)
        else:
            response = requests.get(url, timeout=30)
            
        if response.status_code == 200 or response.status_code == 202:
            print(f"API Call SUCCESS: {method} {endpoint}")
            return True
        else:
            print(f"API Call ERROR: {method} {endpoint} - {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"API Call FAILED: {method} {endpoint} - {e}")
        return False

# --- Behavior Tree: Custom Behaviors -----------------------------------------

class CheckBattery(Behaviour):
    """Checks if the battery is below failsafe voltage."""
    def __init__(self, world_state):
        super().__init__("CheckBatteryLow")
        self.world_state = world_state

    def update(self):
        if self.world_state.get_battery_voltage() < BATTERY_FAILSAFE_VOLTAGE:
            return Status.SUCCESS  # Success triggers the failsafe sequence
        return Status.FAILURE

class CheckPolesComplete(Behaviour):
    """Checks if all 5 poles have been passed."""
    def __init__(self, world_state):
        super().__init__("CheckPolesComplete")
        self.world_state = world_state

    def update(self):
        if len(self.world_state.get_passed_pole_colors()) >= len(POLE_COLORS):
            return Status.SUCCESS # Success triggers the RTL sequence
        return Status.FAILURE

class ExecuteRTL(Behaviour):
    """Calls the /command/rtl endpoint."""
    def __init__(self):
        super().__init__("ExecuteRTL")

    def update(self):
        api_call("/command/rtl", method='GET')
        return Status.SUCCESS # Always succeeds

class ArmAndTakeoff(Behaviour):
    """Stateful behavior to arm and then take off."""
    def __init__(self, world_state, altitude):
        super().__init__("ArmAndTakeoff")
        self.world_state = world_state
        self.target_altitude = altitude
        self.monitor_thread = None
        self.state = 'INIT'

    def update(self):
        if self.state == 'INIT':
            if api_call("/command/arm", method='GET'):
                self.state = 'TAKING_OFF'
            return Status.RUNNING

        if self.state == 'TAKING_OFF':
            # Check if takeoff has been commanded
            if not api_call("/command/takeoff?alt=10", method='GET'):
                 # Try again if API call failed
                return Status.RUNNING
            self.state = 'CLIMBING'
            # Start telemetry polling after takeoff is commanded
            if self.monitor_thread:
                self.monitor_thread.start_polling()
            return Status.SUCCESS
                
        return Status.FAILURE # Should not happen

class SearchForPole(Behaviour):
    """
    Flies to a pole's known location to "find" it with the camera.
    """
    def __init__(self, world_state, color, search_location):
        super().__init__(f"SearchForPole_{color}")
        self.world_state = world_state
        self.color = color
        self.search_location = search_location
        self.commanded = False
        
    def update(self):
        # 1. Check if we've already seen it
        seen_objects = self.world_state.get_seen_objects()
        for obj in seen_objects:
            if obj['color'] == self.color:
                self.world_state.set_target_pole(obj)
                self.commanded = False # Reset for next behavior
                return Status.SUCCESS

        # 2. If not seen, fly to its search location
        if not self.commanded:
            self.world_state.set_current_target_waypoint(
                self.search_location,
                f"Searching for pole '{self.color}' at {self.search_location}"
            )
            movement_data = {"x": self.search_location['n'],
                             "y": self.search_location['e'],
                             "z": self.search_location['d']}
            
            if not api_call("/movement/go_to_ned", method='POST', json_data=movement_data):
                return Status.FAILURE # API call failed
            self.commanded = True
            return Status.RUNNING
            
        # 3. We are flying... check if we've arrived
        pos = self.world_state.get_ned_position()
        print(pos)
        dist_n = pos['n'] - self.search_location['n']
        dist_e = pos['e'] - self.search_location['e']
        dist_2d = math.sqrt(dist_n**2 + dist_e**2)

        if dist_2d < WAYPOINT_TOLERANCE_METERS:
            # We've arrived at the search location, but haven't seen it yet
            # Keep returning RUNNING to let the camera find it
            return Status.RUNNING
        
        return Status.RUNNING # Still flying

class CalculatePassWaypoint(Behaviour):
    """
    Calculates the L/R pass waypoint based on the targeted pole.
    """
    def __init__(self, world_state, side):
        super().__init__(f"CalculatePass_{side}")
        self.world_state = world_state
        self.side = side

    def update(self):
        target_pole = self.world_state.get_target_pole()
        if not target_pole:
            return Status.FAILURE # No pole is targeted
            
        pole_pos = target_pole['position_ned']
        
        # Simple L/R logic: "right" is positive East, "left" is negative West
        offset = PASS_DISTANCE_METERS if self.side == 'right' else -PASS_DISTANCE_METERS
        
        pass_waypoint = {
            "n": pole_pos['n'],
            "e": pole_pos['e'] + offset,
            "d": -TARGET_ALTITUDE_METERS
        }
        
        self.world_state.set_current_target_waypoint(
            pass_waypoint,
            f"Calculated {self.side} pass for {target_pole['color']}"
        )
        return Status.SUCCESS

class FlyToWaypoint(Behaviour):
    """
    Generic behavior that flies to the waypoint set in WorldState.
    Returns RUNNING while flying, SUCCESS on arrival.
    """
    def __init__(self, world_state):
        super().__init__("FlyToWaypoint")
        self.world_state = world_state
        self.commanded = False
        
    def update(self):
        waypoint = self.world_state.get_current_target_waypoint()
        if not waypoint:
            return Status.FAILURE # No waypoint to fly to

        if not self.commanded:
            movement_data = {"x": waypoint['n'], "y": waypoint['e'], "z": waypoint['d']}
            if not api_call("/movement/go_to_ned", method='POST', json_data=movement_data):
                return Status.FAILURE # API call failed
            self.commanded = True
            return Status.RUNNING

        # We are flying, check for arrival
        pos = self.world_state.get_ned_position()
        dist_n = pos['n'] - waypoint['n']
        dist_e = pos['e'] - waypoint['e']
        dist_2d = math.sqrt(dist_n**2 + dist_e**2)

        if dist_2d < WAYPOINT_TOLERANCE_METERS:
            self.commanded = False # Arrived, reset for next use
            self.world_state.set_current_target_waypoint(None, "Arrived at waypoint.")
            return Status.SUCCESS
        
        return Status.RUNNING # Still flying

class MarkPoleAsPassed(Behaviour):
    """Updates the WorldState to mark the current target pole as passed."""
    def __init__(self, world_state, color):
        super().__init__(f"MarkPassed_{color}")
        self.world_state = world_state
        self.color = color

    def update(self):
        self.world_state.mark_pole_as_passed(self.color)
        return Status.SUCCESS

# --- Behavior Tree Construction ----------------------------------------------

def create_mission_behaviour_tree(world_state):
    """
    Creates the main Behavior Tree for the mission.
    
    """
    
    # Pass monitor_thread to ArmAndTakeoff - will be set after tree creation
    arm_and_takeoff = ArmAndTakeoff(world_state, TARGET_ALTITUDE_METERS)
    # Root node: Selector with memory=False (always check priorities)
    root = Selector("MissionRoot", memory=False)

    # Branch 1: Failsafe (Highest Priority)
    failsafe_branch = Sequence("FailsafeRTL", memory=True)
    failsafe_branch.add_children([
        CheckBattery(world_state),
        ExecuteRTL()
    ])
    
    # Branch 2: Mission Completion Check
    mission_complete_branch = Sequence("MissionCompleteRTL", memory=True)
    mission_complete_branch.add_children([
        CheckPolesComplete(world_state),
        ExecuteRTL()
    ])

    # Branch 3: Main Mission Logic
    run_mission_branch = Sequence("RunMission", memory=True)
    
    # Step 1: Arm and Takeoff
    run_mission_branch.add_child(
        arm_and_takeoff
    )

    # Step 2: Create a sequence for processing all 5 poles
    pole_tasks = Sequence("ProcessAllPoles", memory=True)
    for i, color in enumerate(POLE_COLORS):
        side = PASS_ORDER[i]
        search_location = MOCK_POLE_LOCATIONS[color]
        
        # Create a sub-tree (Sequence) for this one pole
        pole_task_seq = Sequence(f"Task_{color}_{side}", memory=True)
        pole_task_seq.add_children([
            SearchForPole(world_state, color, search_location),
            CalculatePassWaypoint(world_state, side),
            FlyToWaypoint(world_state),
            MarkPoleAsPassed(world_state, color)
        ])
        pole_tasks.add_child(pole_task_seq)

    run_mission_branch.add_child(pole_tasks)
    
    # Add all main branches to the root selector
    root.add_children([
        failsafe_branch,
        mission_complete_branch,
        run_mission_branch
    ])

    # Store reference to ArmAndTakeoff so main() can set the monitor thread
    tree = py_trees.trees.BehaviourTree(root)
    tree.arm_and_takeoff = arm_and_takeoff
    return tree

# --- Main Execution ----------------------------------------------------------

def main():
    print("Initializing Autonomous Mission...")
    
    # 1. Initialize shared WorldState
    world_state = WorldState()

    # 2. Start the FailsafeMonitor thread
    monitor_thread = FailsafeMonitor(world_state)
    monitor_thread.daemon = True # Exit thread when main program exits
    monitor_thread.start()
    print("Failsafe Monitor thread started (10Hz).")

    # 3. Create the Behavior Tree
    tree = create_mission_behaviour_tree(world_state)
    # Set the monitor thread reference in ArmAndTakeoff
    tree.arm_and_takeoff.monitor_thread = monitor_thread
    print("Behavior Tree created.")
    
    # 4. Run the Behavior Tree tick loop (0.5Hz)
    try:
        print("Starting Behavior Tree tick loop (0.5Hz)... Press Ctrl+C to stop.")
        while True:
            # The 'tick()' function executes the entire tree
            print("BT-TICK")
            tree.tick()
            
            # Optional: Print a debug tree
            # print(py_trees.display.unicode_tree(tree.root, show_status=True))
            time.sleep(1) # BT ticks at 0.5Hz

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Stopping mission.")
    finally:
        # Clean up
        monitor_thread.stop()
        print("Failsafe Monitor thread stopped.")
        print("Mission terminated.")

if __name__ == "__main__":
    main()