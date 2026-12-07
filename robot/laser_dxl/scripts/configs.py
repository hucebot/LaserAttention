# === Dynamixel Control Table Addresses ===
ADDR_TORQUE_ENABLE = 24
ADDR_GOAL_POSITION = 30
ADDR_PRESENT_POSITION = 36
LEN_GOAL_POSITION = 4
# === Dynamixel Settings ===
PROTOCOL_VERSION = 1.0
DXL_YAW_ID = 2      # Yaw motor
DXL_PITCH_ID = 3    # Pitch motor
BAUDRATE = 115200
DEVICENAME = "/dev/ttyUSB0"

TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

# === Position Limits ===
YAW_MIN = 100   # Corresponds to -150 degrees
YAW_MAX = 900   # Corresponds to +150 degrees
PITCH_MIN = 200  # Corresponds to -90 degrees
PITCH_MAX = 800  # Corresponds to +90 degrees
