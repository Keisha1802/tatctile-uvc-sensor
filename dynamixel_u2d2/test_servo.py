#!/usr/bin/env python3
"""
test_servo.py  -  test ONE servo on its own (nothing else may use the port)
    ./run_gripper.sh test_servo.py 5        (ID 5; any ID / baud is searched if it does not answer)
Finds the servo at any baud rate, reboots it, prints error / voltage / temperature, then moves it gently
(position mode, low PWM) +50 / -50 ticks and back, printing position, current and error after each move.
"""
import sys
import time

from dynamixel_sdk import COMM_SUCCESS, PacketHandler, PortHandler

import dxl_protocol as PROTO

want = int(sys.argv[1]) if len(sys.argv) > 1 else 5
p, k = PortHandler(PROTO.DEVICENAME), PacketHandler(2.0)
if not p.openPort():
    sys.exit(f"cannot open {PROTO.DEVICENAME} (another program on it? sudo fuser -v {PROTO.DEVICENAME})")

found = None
for b in (57600, 1000000, 115200, 9600, 2000000, 3000000, 4000000, 4500000):
    p.setBaudRate(b)
    ids, r = k.broadcastPing(p)
    if r == COMM_SUCCESS and ids:
        print(f"baud {b}: IDs {sorted(ids)} (model {[v[0] for v in ids.values()]})")
        found = (b, want if want in ids else sorted(ids)[0])
        break
if not found:
    sys.exit("NOTHING answers at any baud rate -> no 12 V servo power, broken cable, or the servo is dead")

b, i = found
p.setBaudRate(b)
r1 = lambda a: k.read1ByteTxRx(p, i, a)[0]
r2 = lambda a: k.read2ByteTxRx(p, i, a)[0]
s16 = lambda v: v - 65536 if v > 32767 else v


def r4(a):
    v = k.read4ByteTxRx(p, i, a)[0]
    return v - 2 ** 32 if v > 2 ** 31 else v


print(f"ID {i} before reboot: error {r1(70)}  torque {r1(64)}")
k.reboot(p, i)
time.sleep(1.0)
print(f"ID {i} after reboot:  error {r1(70)}  {r2(144) / 10:.1f} V  {r1(146)} C")
k.write1ByteTxRx(p, i, 64, 0)
k.write1ByteTxRx(p, i, 11, 3)          # position mode
k.write2ByteTxRx(p, i, 100, 200)       # low PWM = low force
k.write1ByteTxRx(p, i, 64, 1)
time.sleep(0.3)
p0 = r4(132)
ok = True
for t in (p0 + 50, p0 - 50, p0):
    k.write4ByteTxRx(p, i, 116, t & 0xFFFFFFFF)
    time.sleep(1.2)
    pos, err = r4(132), r1(70)
    print(f"goal {t}: pos {pos}  current {s16(r2(126))} mA  error {err}  torque {r1(64)}")
    ok = ok and abs(pos - t) < 15 and err == 0
k.write1ByteTxRx(p, i, 64, 0)
k.write1ByteTxRx(p, i, 11, 5)          # back to the gripper's mode (current-based position)
print("RESULT:", "servo WORKS (moved, no error)" if ok else
      "servo FAILS (did not follow / error) -> if error 16 again: motor or driver broken, replace it")
