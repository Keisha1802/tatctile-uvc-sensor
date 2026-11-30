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
ADDR_POS_D_GAIN = 80              # 2 bytes, RAM
ADDR_POS_I_GAIN = 82              # 2 bytes, RAM
ADDR_POS_P_GAIN = 84              # 2 bytes, RAM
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
PROFILE_VELOCITY = 50             # velocity-based profile: 0.229 rpm units (~69 deg/s top speed) - the gripper
                                  # GUI's original value; the tactile controller's defaults (fast 45 deg/s) fit in it
PROFILE_ACCELERATION = 10         # 214.6 rev/min^2 units (~210 deg/s^2): the soft ramp that makes the motion smooth

# FINGER STIFFNESS (flex servos, position PID in the servo). The tactile controller keeps the target at most 3 deg
# ahead of a finger that touches; the force on the object is then the servo's stiffness x that error. The old
# gripper's servos are stiff (0.4-0.56 N*m per finger holding a bottle, 18 Nov); the XC330 with its factory gains
# gave only a fraction of that ("a lot softer", 30 Nov). Higher P + a small I: the finger pushes up to its Goal
# Current at a few degrees of error (the Goal Current still caps the force). None = leave the servo's own value.
FLEX_P_GAIN = 2500
FLEX_I_GAIN = 300
FLEX_D_GAIN = None
GRASP_CURRENT_FLEX = 600         # finger current cap under the TACTILE controller (its own guards --grip-load /
                                  # --load-stop limit the force; the GUI keeps its own 'Grip current' slider). 900 + I 800 held
                                  # a stalled finger at high current until it tripped OVERLOAD (30 Nov)

# OVERLOAD SHUTDOWN (30 Nov: ID 5 / ID 6 tripped 'overload' while squeezing a bottle at ~0.5 N*m -> torque off ->
# the finger went limp and the bottle slipped). The XC330 is a small servo: holding the old gripper's grip force
# for many seconds counts as overload. Shutdown (addr 63, EEPROM) bit 5 = overload -> torque off. It is cleared on
# the FINGER servos only; overheat (bit 2), electrical shock (bit 4) etc. still switch the torque off, the current
# stays capped (mode 5 Goal Current) and the temperature is watched (warning at TEMP_WARN deg C).
ADDR_SHUTDOWN = 63
ADDR_PRESENT_TEMPERATURE = 146
FLEX_SHUTDOWN_CLEAR = 0x00        # bits removed from the finger servos' Shutdown register
TEMP_WARN = 65
VOLT_WARN = 11.0                  # V: below this the servo supply sags under the grip (warning)
CLOSE_EXTRA_TICKS = 100           # tactile controller: every grip closes the fingers this many encoder ticks
                                  # (~8.8 deg) PAST its saved close pose and the max close moves with it (30 Nov)
# 30 Nov 17:20: ID 5 trips 'electrical shock' as soon as it drives its motor (servo or its power line damaged).
# PROTECTION BACK ON for all fingers: overload switches the torque off again (factory Shutdown 52), current 600.
FLEX_SHUTDOWN_RESTORE = 52
