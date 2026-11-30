from dynamixel_sdk import *

import os
import dxl_protocol as PROTO            # the ONE servo protocol of the gripper (port, baud, profile ...)
DEVICENAME = PROTO.DEVICENAME
BAUDRATE = PROTO.BAUDRATE
PROTOCOL_VERSION=2.0

port=PortHandler(DEVICENAME)
packet=PacketHandler(PROTOCOL_VERSION)

port.openPort()
port.setBaudRate(BAUDRATE)

ID=4

# torque ON
packet.write1ByteTxRx(port, ID, 64, 1)

# goal position
packet.write4ByteTxRx(port, ID, 116, 2300)

print("done")