import math

# A list of points to check, as (x, y) tuples
# Remember: x is vertical, y is horizontal
POINTS_TO_CHECK = [
    (5, 1),      # In front
    (10, 0),     # Far in front
    (3, -3),     # In front and to the left
    (4, 8),      # To the right (should be missed)
    (-2, 1),     # Behind (should be missed)
    (40, 0)      # In front, but too far
]

# Drone's position (dx, dy)
DRONE_POSITION = (0, 0)

# Drone's angle in degrees (0 = vertical "up", 90 = horizontal "right")
DRONE_ANGLE_DEGREES = 20.0

# Camera parameters
CAMERA_RANGE_METERS = 5.0
# Field of View: How wide the camera's vision is.
# 60 degrees is 30 degrees to the left and 30 to the right
# of the direction the drone is facing.
CAMERA_FOV_DEGREES = 60.0

class Camera:
    def __init__(self, range_meters = CAMERA_RANGE_METERS,  fov_degrees = CAMERA_FOV_DEGREES):
        self.range = range_meters
        self.fov = fov_degrees

    def point_in_view(self, point, drone_pos, drone_angle_deg):
        return is_point_in_view(
            point,
            drone_pos,
            drone_angle_deg,
            self.range,
            self.fov
        )

def is_point_in_view(drone_pos, drone_angle_deg):
    """
    Checks if a single point is within the drone's camera view.

    Assumes a non-standard coordinate system:
    - X-axis is vertical
    - Y-axis is horizontal
    - Angle is 0 degrees along the positive X-axis (vertical "up")
      and 90 degrees along the positive Y-axis (horizontal "right").

    Args:
        point (tuple): (px, py) coordinates of the target point.
        drone_pos (tuple): (dx, dy) coordinates of the drone.
        drone_angle_deg (float): The angle the drone (and camera) is facing
                                 in degrees, relative to the vertical X-axis.
        camera_range (float): The maximum distance the camera can see (in meters).
        camera_fov_deg (float): The total angular width of the camera's
                                  field of view (in degrees).

    Returns:
        bool: True if the point is in view, False otherwise.
    """
    px, py = point
    dx, dy = drone_pos

    # 1. Calculate displacement (delta) from drone to point
    # delta_x is the vertical distance
    # delta_y is the horizontal distance
    delta_x = px - dx
    delta_y = py - dy

    # 2. Check distance
    # Use the Pythagorean theorem to find the direct distance
    distance = math.sqrt(delta_x**2 + delta_y**2)

    # If the point is beyond the camera's range, or it's at the
    # exact same spot as the drone, it can't be seen.
    if distance > camera_range or distance == 0:
        return False

    # 3. Check angle
    # Convert all angles to radians for math functions
    drone_angle_rad = math.radians(drone_angle_deg)
    half_fov_rad = math.radians(camera_fov_deg / 2)

    # Calculate the angle from the drone to the point.
    # We use atan2(delta_y, delta_x) because the user's coordinate
    # system is (vertical-x, horizontal-y).
    # atan2(y, x) gives the angle from the x-axis.
    angle_to_point_rad = math.atan2(delta_y, delta_x)

    # Calculate the angular difference between where the drone is
    # facing and where the point is.
    angle_diff = angle_to_point_rad - drone_angle_rad

    # Normalize the angle difference to be between -pi and +pi (-180 to +180 deg)
    # This correctly handles "wrapping" (e.g., 359 deg vs 1 deg)
    angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi

    # Check if the absolute angular difference is within the
    # camera's "cone" (half FOV on either side).
    if abs(angle_diff) <= half_fov_rad:
        return True
    else:
        return False
