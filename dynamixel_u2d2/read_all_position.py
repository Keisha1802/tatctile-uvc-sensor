from dynamixel_sdk import *

import os
import dxl_protocol as PROTO            # the ONE servo protocol of the gripper (port, baud, profile ...)
DEVICENAME = PROTO.DEVICENAME
BAUDRATE = PROTO.BAUDRATE
PROTOCOL_VERSION = 2.0

ADDR_PRESENT_POSITION = 132

IDS = [1, 2, 3]

portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(PROTOCOL_VERSION)

portHandler.openPort()
portHandler.setBaudRate(BAUDRATE)

while True:
    for dxl_id in IDS:
        position, result, error = packetHandler.read4ByteTxRx(
            portHandler,
            dxl_id,
            ADDR_PRESENT_POSITION
        )

        if result == COMM_SUCCESS:
            print("ID", dxl_id, "Position:", position)
        else:
            print("ID", dxl_id, "Error")

    print("----------------")

portHandler.closePort()
