from dynamixel_sdk import *

import os
import dxl_protocol as PROTO            # the ONE servo protocol of the gripper (port, baud, profile ...)
DEVICENAME = PROTO.DEVICENAME
BAUDRATE = PROTO.BAUDRATE

OLD_ID = 2
NEW_ID = 3

PROTOCOL_VERSION = 2.0
ADDR_ID = 7

portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

portHandler.openPort()
portHandler.setBaudRate(BAUDRATE)

dxl_comm_result, dxl_error = packetHandler.write1ByteTxRx(
    portHandler,
    OLD_ID,
    ADDR_ID,
    NEW_ID
)

if dxl_comm_result == COMM_SUCCESS:
    print("ID changed from", OLD_ID, "to", NEW_ID)
else:
    print("Failed")

portHandler.closePort()
