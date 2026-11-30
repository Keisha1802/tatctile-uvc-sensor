from dynamixel_sdk import *

import os
import dxl_protocol as PROTO            # the ONE servo protocol of the gripper (port, baud, profile ...)
DEVICENAME = PROTO.DEVICENAME
BAUDRATE = PROTO.BAUDRATE
PROTOCOL_VERSION = 2.0

portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

if not portHandler.openPort():
    print("Failed to open port")
    quit()

if not portHandler.setBaudRate(BAUDRATE):
    print("Failed to set baudrate")
    quit()

print("Scanning Dynamixel...")

for dxl_id in range(0, 255):
    dxl_model, result, error = packetHandler.ping(portHandler, dxl_id)

    if result == COMM_SUCCESS:
        print("Found ID:", dxl_id, "Model:", dxl_model)

    elif error != 0:
        print("ID", dxl_id, "error:", error)

portHandler.closePort()
