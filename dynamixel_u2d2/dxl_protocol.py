"""
dxl_protocol.py  —  ONE servo protocol for every program that drives the gripper
================================================================================
chromasense_gui.py (sliders / grips), host/dxl_link.py (tactile grasp controller servo_grasp.py --dxl) and the
calibration tools all use these values, so the servos behave the same whichever program drives them.
Change a value here and every program follows.
"""
import os

DEVICENAME = os.environ.get("DXL_PORT") or ("/dev/u2d2" if os.path.exists("/dev/u2d2") else "/dev/ttyUSB0")
BAUDRATE = 57600
PROTOCOL_VERSION = 2.0

ROT_IDS = [1, 2, 3]               # XC430: no current sensor -> extended position (mode 4) + Goal PWM cap
FLEX_IDS = [4, 5, 6]              # XC330: current-based position (mode 5) + Goal Current cap
IDS = ROT_IDS + FLEX_IDS

# control table (X series)
ADDR_DRIVE_MODE = 10              # EEPROM, bit 2: 0 = velocity-based profile (used), 1 = time-based
ADDR_OPERATING_MODE = 11          # EEPROM, torque must be OFF to change
ADDR_PWM_LIMIT = 36               # EEPROM, 2 bytes, 0..885
ADDR_CURRENT_LIMIT = 38           # EEPROM, 2 bytes
ADDR_TORQUE_ENABLE = 64
ADDR_HW_ERROR_STATUS = 70
ADDR_GOAL_PWM = 100               # 2 bytes: force cap in position modes 3 / 4
ADDR_GOAL_CURRENT = 102           # 2 bytes
ADDR_PROFILE_ACCELERATION = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_CURRENT = 126        # 2 bytes, signed (XC430: Present Load, 0.1 %)
ADDR_PRESENT_VELOCITY = 128
ADDR_PRESENT_POSITION = 132

OP_MODE_POSITION = 3
OP_MODE_EXT_POSITION = 4
OP_MODE_CURRENT_POSITION = 5

GOAL_CURRENT_FLEX = 350           # finger grip strength (GUI slider "Grip current", kept in calib.json)
GOAL_CURRENT_ROT = 600
GOAL_PWM_ROT = 600                # ~68 % of full PWM for the rotation servos
PROFILE_VELOCITY = 120            # velocity-based profile: 0.229 rpm units (~165 deg/s top speed; the tactile
                                  # controller closes at 150 deg/s, the servo must not be the slower one)
PROFILE_ACCELERATION = 10         # 214.6 rev/min^2 units (~210 deg/s^2). Keep 10: the servo's own soft ramp is
                                  # what makes the motion smooth (30 was jerky, 30 Nov)
