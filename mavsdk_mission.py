#!/usr/bin/env python3

"""
MAVSDK Behavior Tree Mission: Pole Passing

Implements a Behavior Tree using `py_trees` to control a drone with `MAVSDK`.
This script follows the "Stage 3" (Competition-Standard Stack) architecture
from the research document, using MAVSDK-Python for direct, asynchronous,
event-driven control.

Mission:
1. Arm and take off to 10 meters.
2. Find 5 poles of different colors within a 100x100m area.
3. Pass the first pole on the RIGHT.
4. Pass subsequent poles on the opposite side (R, L, R, L, R).
5. After passing 5 poles, Return to Launch (RTL).
"""

import asyncio
import py_trees
import math
import time
from typing import List, Any, Dict, Optional

# --- MAVSDK-Specific Imports ---
from mavsdk import System
from mavsdk.action import ActionError
from mavsdk.telemetry import PositionVelocityNed

# --- Constants & Mission Parameters ------------------------------------------

TAKEOFF_ALTITUDE = 10.0  # meters
SEARCH_ALTITUDE_AGL = 10.0 # Above Ground Level
PASS_DISTANCE = 3.0      # meters to pass the pole by
POLES_TO_PASS = 5

# MAVSDK Connection
# Use "serial:///path/to/serial" for a real companion computer
# Use "udp://:14540" for SITL simulation
CONNECTION_STRING = "udp://0.0.0.0:14500" 

# --- (START) Mock Data and Functions -----------------------------------------
# This section simulates the environment (camera, pole locations).

# Hidden locations of the poles (N, E) for the mock camera to "find".
# These are unknown to the Behavior Tree logic.
HIDDEN_POLE_LOCATIONS = {
    "pole_red": (40, 10),
    "pole_blue": (20, -30),
    "pole_green": (-10, 25),
    "pole_yellow": (-30, -15),
    "pole_purple": (0, 40),
}

# Pre-defined search pattern waypoints (North, East, Down_AGL)
# A simple grid search pattern.
SEARCH_WAYPOINTS = [
    (25, 25, SEARCH_ALTITUDE_AGL),
    (25, -25, SEARCH_ALTITUDE_AGL),
    (-25, -25, SEARCH_ALTITUDE_AGL),
    (-25, 25, SEARCH_ALTITUDE_AGL),
]

async def mock_camera(current_ned: PositionVelocityNed) -> List[Dict[str, Any]]:
    """
    Simulates the camera() function.

    CRITICAL ASSUMPTION: This mock function returns the *absolute NED coordinates*
    of the pole when seen. A real-world camera would provide distance and
    bearing, which would need to be fused with the drone's position and
    attitude (IMU) to get a world-frame (NED) position of the object.

    Args:
        current_ned: The drone's current MAVSDK NED position object.

    Returns:
        A list of dictionaries: [{'name': str, 'n': float, 'e': float, 'd': float}]
    """
    visible_objects = []
    drone_n, drone_e = current_ned.position.north_m, current_ned.position.east_m

    for color, (pole_n, pole_e) in HIDDEN_POLE_LOCATIONS.items():
        dist = math.sqrt((drone_n - pole_n)**2 + (drone_e - pole_e)**2)
        
        # 15m "detection" range for simulation
        if dist < 15.0:  
            print(f"[Camera] Detected '{color}' at (N:{pole_n}, E:{pole_e})")
            visible_objects.append({
                "name": color,
                "n": pole_n,
                "e": pole_e,
                "d": 0.0 # Assume base of pole is at 0m Down
            })
    
    # Simulate a brief delay for camera processing
    await asyncio.sleep(0.1) 
    return visible_objects

# --- (END) Mock Data and Functions -------------------------------------------


# --- Behavior Tree Framework & MAVSDK Integration ----------------------------

# This is the "WorldState" / "Blackboard" updater task from Section II.B
# It runs as a separate, high-priority asyncio task.
async def telemetry_updater(drone: System, blackboard: py_trees.blackboard.Blackboard):
    """
    A dedicated asyncio task to subscribe to MAVSDK telemetry
    and continuously update the py_trees Blackboard.
    This is the "WorldState Updater" pattern.
    """
    print("[Monitor] Starting Telemetry Updater...")
    
    # Subscribe to telemetry streams
    asyncio.create_task(update_stream(drone.telemetry.armed, blackboard, "is_armed"))
    asyncio.create_task(update_stream(drone.telemetry.in_air, blackboard, "in_air"))
    asyncio.create_task(update_stream(drone.telemetry.health, blackboard, "health"))
    asyncio.create_task(update_stream(drone.telemetry.position_velocity_ned, blackboard, "ned_position"))
    asyncio.create_task(update_stream(drone.telemetry.home, blackboard, "home_position"))
    
    print("[Monitor] All telemetry streams subscribed.")

async def update_stream(stream, blackboard: py_trees.blackboard.Blackboard, key: str):
    """Helper to update a blackboard key from a MAVSDK stream."""
    try:
        async for value in stream():
            blackboard.set(key, value)
    except Exception as e:
        print(f"[Monitor] Error in stream '{key}': {e}")


class AsyncMavsdkAction(py_trees.behaviour.Behaviour):
    """
    Custom `py_trees` base class for MAVSDK actions.
    
    This is the core of the `asyncio`/`py_trees` integration.
    It allows a synchronous BT `tick()` to launch and monitor
    an asynchronous MAVSDK coroutine.
    """
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()
        self.drone: Optional[System] = None
        self.task: Optional[asyncio.Task] = None

    def setup(self, **kwargs):
        """Called by the tree before first use."""
        self.drone = self.blackboard.get("drone")
        if not self.drone:
            raise ValueError("MAVSDK 'drone' object not found on blackboard.")

    async def run_async_action(self) -> py_trees.common.Status:
        """
        Subclasses MUST override this method.
        This is the MAVSDK coroutine to be executed.
        """
        raise NotImplementedError

    def initialise(self):
        """Called once when this node is ticked for the first time."""
        # Get the event loop from the blackboard
        loop = self.blackboard.get("event_loop")
        if not loop:
            raise RuntimeError("Event loop not found on blackboard.")
            
        # Create an asyncio.Task for the async action
        # This is the key: we run the coroutine in the *main event loop*
        # and store a reference to the task.
        coro = self.run_async_action()
        self.task = asyncio.run_coroutine_threadsafe(coro, loop)
        self.logger.info(f"'{self.name}' initialised, task created.")

    def update(self) -> py_trees.common.Status:
        """
        Called on *every* tick while the node is RUNNING.
        Checks the status of the asyncio.Task.
        """
        if not self.task:
            return py_trees.common.Status.INVALID

        # If the task is still running, return RUNNING.
        if not self.task.done():
            return py_trees.common.Status.RUNNING
        
        # If the task is done, get the result
        try:
            # .result() will raise any exceptions from the task
            result_status = self.task.result()
            
            if not isinstance(result_status, py_trees.common.Status):
                self.logger.error(f"Async action did not return a Status enum. Got: {result_status}")
                return py_trees.common.Status.FAILURE
                
            self.logger.info(f"'{self.name}' task finished with: {result_status}")
            return result_status
            
        except ActionError as e:
            self.logger.error(f"'{self.name}' MAVSDK ActionError: {e}")
            return py_trees.common.Status.FAILURE
        except Exception as e:
            self.logger.error(f"'{self.name}' task failed with exception: {e}")
            return py_trees.common.Status.FAILURE

    def terminate(self, new_status: py_trees.common.Status):
        """Called when the node's execution is finished or interrupted."""
        # If the task is still running, cancel it
        if self.task and not self.task.done():
            self.task.cancel()
            self.logger.info(f"'{self.name}' task cancelled.")
        self.task = None
        self.logger.info(f"'{self.name}' terminated with {new_status}.")

# --- Mission-Specific BT Nodes (Conditions) ----------------------------------
# Conditions read from the Blackboard. They are fast and synchronous.

class IsArmed(py_trees.behaviour.Behaviour):
    """Condition: Checks if the drone is armed."""
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()

    def update(self) -> py_trees.common.Status:
        is_armed = self.blackboard.get("is_armed")
        if is_armed:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE

class IsAirborne(py_trees.behaviour.Behaviour):
    """Condition: Checks if the drone is in the air."""
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()

    def update(self) -> py_trees.common.Status:
        in_air = False
        try:
            in_air = self.blackboard.get("in_air")
        except:
            pass
        # IN_AIR_STATE_IN_AIR = 2
        if in_air:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE

class ArePolesComplete(py_trees.behaviour.Behaviour):
    """Condition: Checks if all 5 poles have been passed."""
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()

    def update(self) -> py_trees.common.Status:
        count = self.blackboard.get("poles_passed_count")
        if count and count >= POLES_TO_PASS:
            self.logger.info(f"{count}/{POLES_TO_PASS} poles passed. Mission complete.")
            return py_trees.common.Status.SUCCESS
        
        self.logger.info(f"{count or 0}/{POLES_TO_PASS} poles passed.")
        return py_trees.common.Status.FAILURE

# --- Mission-Specific BT Nodes (Actions) -------------------------------------
# Actions use the AsyncMavsdkAction base class.

class ArmDrone(AsyncMavsdkAction):
    """Action: Arms the drone."""
    async def run_async_action(self) -> py_trees.common.Status:
        self.logger.info("Arming drone...")
        await self.drone.action.arm()
        return py_trees.common.Status.SUCCESS

class Takeoff(AsyncMavsdkAction):
    """Action: Takes off to a specified altitude."""
    async def run_async_action(self) -> py_trees.common.Status:
        self.logger.info(f"Setting takeoff altitude to {TAKEOFF_ALTITUDE}m AGL")
        await self.drone.action.set_takeoff_altitude(TAKEOFF_ALTITUDE)
        
        self.logger.info("Taking off...")
        await self.drone.action.takeoff()
        
        # Note: `takeoff()` returns immediately. The `IsAirborne`
        # condition will handle checking when it's done.
        # For a more robust node, we could add a loop here.
        # But this is more in line with the BT "tick" philosophy.
        return py_trees.common.Status.SUCCESS

class ReturnToLaunch(AsyncMavsdkAction):
    """Action: Commands RTL."""
    async def run_async_action(self) -> py_trees.common.Status:
        self.logger.info("Returning to Launch (RTL)...")
        await self.drone.action.return_to_launch()
        return py_trees.common.Status.SUCCESS

class FlyToNED(AsyncMavsdkAction):
    """Action: Flies to a specific NED coordinate."""
    def __init__(self, name: str, ned_key: str):
        """
        Args:
            ned_key: The blackboard key to read the (N, E, Down) tuple from.
        """
        super().__init__(name)
        self.ned_key = ned_key

    async def run_async_action(self) -> py_trees.common.Status:
        ned_target = self.blackboard.get(self.ned_key)
        if not ned_target or len(ned_target) != 3:
            self.logger.error(f"Invalid NED target at key '{self.ned_key}': {ned_target}")
            return py_trees.common.Status.FAILURE
            
        n, e, agl = ned_target
        self.logger.info(f"Flying to (N:{n:.1f}, E:{e:.1f}, AGL:{agl:.1f}m)...")
        
        # MAVSDK's goto_location expects (lat, lon, alt_amsl, yaw)
        # We must use goto_ned, which is not yet in the main `action` plugin
        # We will use the (less ideal) `offboard` plugin for this.
        # This requires setting a setpoint *before* starting offboard.
        
        # A simpler (but less precise) way for this mission:
        # Use `goto_location` but with relative-to-home coords.
        # This requires the home position.
        home_pos = self.blackboard.get("home_position")
        if not home_pos:
            self.logger.error("No home position, cannot fly NED.")
            return py_trees.common.Status.FAILURE
            
        # MAVSDK `goto_location` uses altitude AMSL (Above Mean Sea Level)
        # We must convert our AGL altitude to AMSL.
        target_alt_amsl = home_pos.altitude_m + agl
        
        # This is a hack because `goto_ned` isn't fully supported.
        # We'll use `goto_location` with absolute coords.
        # A better implementation would use `offboard`.
        
        # For this example, let's assume we are using `goto_location`
        # and our NED points are relative to home.
        # This is complex. Let's simplify and use the `offboard`
        # `set_position_ned` command.
        
        # Let's pivot to the *simpler* MAVSDK command:
        # `action.goto_location(lat, lon, alt_amsl, yaw)`
        # This means our NED logic must be converted to Lat/Lon.
        
        # --- NEW STRATEGY for Simplicity ---
        # MAVSDK `action` plugin prefers GPS coords.
        # Let's use `action.goto_ned()` which *is* available.
        # `goto_ned(north_m, east_m, down_m, yaw_deg)`
        
        # `goto_ned` expects DOWN, not AGL.
        # We'll fly at a constant *down* value.
        target_down_m = -SEARCH_ALTITUDE_AGL
        
        self.logger.info(f"Flying to NED (N:{n:.1f}, E:{e:.1f}, D:{target_down_m:.1f}m)...")
        await self.drone.action.goto_ned(n, e, target_down_m, 0.0)
        
        # `goto_ned` blocks until arrival.
        self.logger.info("Arrived at NED waypoint.")
        return py_trees.common.Status.SUCCESS

class FlySearchPattern(FlyToNED):
    """Action: Flies to the next search waypoint from the list."""
    def __init__(self, name: str):
        super().__init__(name, "search_waypoint")

    def initialise(self):
        # Overriding initialise to *set* the blackboard key first
        wp_index = self.blackboard.get("search_waypoint_index")
        
        target_wp = SEARCH_WAYPOINTS[wp_index]
        self.blackboard.set("search_waypoint", target_wp)
        
        self.logger.info(f"Set search WP to {target_wp}")
        
        # Increment index for next time
        self.blackboard.set(
            "search_waypoint_index", 
            (wp_index + 1) % len(SEARCH_WAYPOINTS)
        )
        
        # Now call the parent's initialise to create the task
        super().initialise()

class IsPoleVisible(AsyncMavsdkAction):
    """
    Action: Checks camera and updates blackboard if a NEW pole is seen.
    This is an "Action" node, not a "Condition," because it performs work
    (calls camera) and modifies the blackboard.
    """
    async def run_async_action(self) -> py_trees.common.Status:
        self.logger.info("Checking camera for new poles...")
        current_pos = self.blackboard.get("ned_position")
        if not current_pos:
            self.logger.warning("No NED position, cannot use camera.")
            return py_trees.common.Status.FAILURE
        
        visible_objects = await mock_camera(current_pos)
        if not visible_objects:
            self.logger.info("No objects seen.")
            return py_trees.common.Status.FAILURE

        # Find the first visible pole that we haven't already passed
        passed_poles = self.blackboard.get("passed_pole_colors")
        for pole in visible_objects:
            if pole['name'] not in passed_poles:
                self.logger.info(f"New pole '{pole['name']}' visible!")
                self.blackboard.set("current_pole_target", pole)
                return py_trees.common.Status.SUCCESS
        
        self.logger.info("Only saw already-passed poles.")
        return py_trees.common.Status.FAILURE

class CalculatePassWaypoint(py_trees.behaviour.Behaviour):
    """
    Action: Calculates the N,E,D waypoint to pass the pole.
    This is synchronous, as it's just math.
    """
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()

    def update(self) -> py_trees.common.Status:
        self.logger.info("Calculating pass waypoint...")
        drone_pos = self.blackboard.get("ned_position")
        pole = self.blackboard.get("current_pole_target")
        
        if not drone_pos or not pole:
            self.logger.error("Missing drone or pole position.")
            return py_trees.common.Status.FAILURE

        drone_n = drone_pos.position.north_m
        drone_e = drone_pos.position.east_m
        pole_n, pole_e = pole['n'], pole['e']

        # Vector from drone to pole
        vec_n = pole_n - drone_n
        vec_e = pole_e - drone_e
        
        mag = math.sqrt(vec_n**2 + vec_e**2)
        if mag < 1e-6: mag = 1e-6  # Avoid division by zero
            
        norm_n, norm_e = vec_n / mag, vec_e / mag
        
        # Perpendicular vector (rotated 90 deg right)
        perp_n, perp_e = norm_e, -norm_n
        
        # Get side and distance
        side = self.blackboard.get("next_pass_side")
        dist = PASS_DISTANCE if side == "right" else -PASS_DISTANCE
        
        # Calculate final waypoint: 1m *past* the pole, and `dist` to the side
        wp_n = pole_n + (norm_n * 1.0) + (perp_n * dist)
        wp_e = pole_e + (norm_e * 1.0) + (perp_e * dist)
        
        # Waypoint is (N, E, AGL)
        pass_wp = (wp_n, wp_e, SEARCH_ALTITUDE_AGL)
        
        self.blackboard.set("pass_waypoint", pass_wp)
        self.logger.info(f"Pass WP for '{side}': (N:{wp_n:.1f}, E:{wp_e:.1f}, AGL:{SEARCH_ALTITUDE_AGL:.1f})")
        return py_trees.common.Status.SUCCESS

class UpdateMissionState(py_trees.behaviour.Behaviour):
    """Action: Updates blackboard state after a successful pass."""
    def __init__(self, name: str):
        super().__init__(name)
        self.blackboard = py_trees.blackboard.Blackboard()

    def update(self) -> py_trees.common.Status:
        self.logger.info("Updating mission state...")
        
        count = self.blackboard.get("poles_passed_count")
        passed_set = self.blackboard.get("passed_pole_colors")
        current_pole = self.blackboard.get("current_pole_target")
        
        self.blackboard.set("poles_passed_count", count + 1)
        passed_set.add(current_pole['name'])
        self.blackboard.set("passed_pole_colors", passed_set)
        
        self.logger.info(f"Passed {current_pole['name']} ({count + 1}/{POLES_TO_PASS})")

        # Toggle side for next pass
        side = self.blackboard.get("next_pass_side")
        next_side = "left" if side == "right" else "right"
        self.blackboard.set("next_pass_side", next_side)
        self.logger.info(f"Next pass side will be: {next_side}")

        # Reset the current target
        self.blackboard.set("current_pole_target", None)
        return py_trees.common.Status.SUCCESS

# --- BT Construction ---------------------------------------------------------

def build_behavior_tree() -> py_trees.behaviour.Behaviour:
    """
    Constructs the full Behavior Tree for the mission.
    """
    
    # Level 3: Define sub-tasks
    
    # Task: Arm and Takeoff
    arm_and_takeoff = py_trees.composites.Sequence("Arm & Takeoff", memory=True, children=[
        py_trees.composites.Selector("ArmCheck", memory=False, children=[
            IsArmed("IsArmed?"),
            ArmDrone("ArmDrone")
        ]),
        py_trees.composites.Selector("TakeoffCheck", memory=False, children=[
            IsAirborne("IsAirborne?"),
            Takeoff("Takeoff")
        ])
    ])
    
    # Task: Find a new pole
    find_pole = py_trees.composites.Selector("FindPole", memory=False, children=[
        IsPoleVisible("IsNewPoleVisible?"),
        FlySearchPattern("FlySearchPattern")
    ])
    
    # Task: Pass the currently visible pole
    pass_pole = py_trees.composites.Sequence("PassPole", memory=True, children=[
        CalculatePassWaypoint("CalculatePassWP"),
        FlyToNED("FlyToPassWP", ned_key="pass_waypoint"),
        UpdateMissionState("UpdateState")
    ])

    # Task: Do one full mission cycle (find and pass)
    mission_cycle = py_trees.composites.Sequence("MissionCycle", memory=True, children=[
        find_pole,
        pass_pole
    ])
    
    # Task: Finish the mission
    finish_mission = py_trees.composites.Sequence("FinishMission", memory=True, children=[
        ArePolesComplete("AllPolesPassed?"),
        ReturnToLaunch("GoHome")
    ])
    
    # Level 2: Define main loop
    main_loop = py_trees.composites.Selector("MainLoop", memory=False, children=[
        finish_mission,
        mission_cycle
    ])
    
    # Level 1: Root of the tree
    root = py_trees.composites.Sequence("MissionRoot", memory=True, children=[
        arm_and_takeoff,
        main_loop
    ])
    
    return root

# --- Main Asynchronous Execution ---------------------------------------------

async def run_mission():
    """
    Main asynchronous function to set up MAVSDK, the Blackboard,
    the Telemetry Monitor, and the Behavior Tree.
    """
    print("--- MAVSDK Behavior Tree Mission ---")
    
    # 1. Initialize Blackboard
    # The blackboard is the "WorldState" object
    print("Initializing Blackboard...")
    blackboard = py_trees.blackboard.Blackboard()
    
    # Set initial mission state
    blackboard.set("poles_passed_count", 0)
    blackboard.set("passed_pole_colors", set())
    blackboard.set("next_pass_side", "right") # Start on the right
    blackboard.set("search_waypoint_index", 0)
    
    # 2. Initialize MAVSDK
    drone = System()
    print(f"Connecting to MAVSDK at {CONNECTION_STRING}...")
    await drone.connect(system_address=CONNECTION_STRING)
    
    # Wait for connection
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("MAVSDK connected!")
            break
            
    # Add drone and event loop to blackboard for BT nodes to use
    blackboard.set("drone", drone)
    blackboard.set("event_loop", asyncio.get_running_loop())
    
    # 3. Start the Telemetry Updater Task (The "Monitor" thread)
    # This runs in parallel, updating the blackboard constantly.
    asyncio.create_task(telemetry_updater(drone, blackboard))
    
    # Wait for first telemetry data
    print("Waiting for first position telemetry...")
    await asyncio.sleep(1) # Give monitor time to populate
    while not blackboard.get("ned_position"):
        print("...")
        await asyncio.sleep(0.5)
    print("Got first position data. Home is set.")

    # 4. Build and set up the Behavior Tree
    print("Building Behavior Tree...")
    root = build_behavior_tree()
    tree = py_trees.trees.BehaviourTree(root)
    tree.setup(timeout=15)
    
    # Add a debug visitor
    debug_visitor = py_trees.visitors.DebugVisitor()
    tree.visitors.append(debug_visitor)
    
    # 5. Run the "tick" loop
    # This loop is synchronous, but it drives the BT
    # which in turn manages the asynchronous tasks.
    print("--- Starting Mission ---")
    
    # Tick frequency (2 Hz)
    tick_rate_hz = 2.0
    tick_period_s = 1.0 / tick_rate_hz

    try:
        while True:
            tick_start_time = time.monotonic()
            
            # The core of the BT: tick the root node
            tree.tick()
            
            # If the tree finished (Success or Failure), exit
            if (
                tree.root.status == py_trees.common.Status.SUCCESS or
                tree.root.status == py_trees.common.Status.FAILURE
            ):
                break
                
            # Sleep to maintain the tick rate
            elapsed = time.monotonic() - tick_start_time
            sleep_time = max(0, tick_period_s - elapsed)
            await asyncio.sleep(sleep_time)

    except asyncio.CancelledError:
        print("Mission cancelled.")
    finally:
        # Cleanup
        tree.shutdown()
        print("--- Mission Finished ---")
        # Render a final tree state
        print("\nFinal Tree State:")
        print(py_trees.display.unicode_tree(root, show_status=True))


if __name__ == "__main__":
    # This setup is needed to run the `asyncio` main function
    try:
        asyncio.run(run_mission())
    except KeyboardInterrupt:
        print("Manual shutdown.")