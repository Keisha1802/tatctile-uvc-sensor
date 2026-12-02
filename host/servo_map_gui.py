#!/usr/bin/env python3
"""
servo_map_gui.py  —  re-assign the 6 ESP32 (Waveshare / Feetech) servos to the gripper joints, in a GUI
========================================================================================================
Same link as servo_fw.py (lab ESP32 sketch, 460800 baud). No flashing, no new servo IDs: the result is
host/servo_map.json, which servo_fw.Link (servo_grasp.py, servo_gui.py) applies to every line it reads and
every command it sends. servo_fw.py's own tools keep showing the servos' real IDs.

  ./run.sh --script=servo_map_gui.py

Window, one row per servo ID 1..6 (the sketch's servo_ids):
  angle / load live, 'moved' = how far it moved since start (the row lights up while it moves)
  [WIGGLE]  that servo moves +-5 deg and back, all others HOLD where they are -> watch which joint moves
  [role]    click to cycle: finger A / B / C, rotation A / B / C   (rotation A turns finger A, ...)
  [DIR]     normal / INVERTED: the rocker is on the servo's other horn side -> the joint turns the other way
  [SAVE]    writes servo_map.json (every role exactly once)   [RESET]  roles = ID order (1..6)
  q / ESC   quit
The controller needs: joint 1-3 = fingers A-C (the ones that close), joint 4-6 = rotations of A-C.
Afterwards: zero pose = straight / open -> ./run.sh --script=servo_fw.py zero  (zero_offset per servo ID).
"""
import json
import math
import sys
import threading
import time

import cv2
import numpy as np

import servo_fw as fw

N = fw.N
ROLES = ["finger A", "finger B", "finger C", "rotation A", "rotation B", "rotation C"]
WIN = "Servo map (WIGGLE = identify, click role to change, SAVE)"
W, ROW_H, TOP = 1040, 70, 60


class Reader(threading.Thread):
    def __init__(self, link):
        super().__init__(daemon=True)
        self.link, self.latest, self.t = link, None, 0.0
        self.lock = threading.Lock()

    def run(self):
        for ln in self.link.lines(1e9):
            f = fw.parse(ln)
            if f is not None:
                with self.lock:
                    self.latest, self.t = f, time.monotonic()


def main():
    args = sys.argv[1:]
    port = next((a.split("=", 1)[1] for a in args if a.startswith("--port=")), None) or fw.find_port()
    baud = int(next((a.split("=", 1)[1] for a in args if a.startswith("--baud=")), 460800))
    link = fw.Link(port, baud, raw=True)                  # real servo IDs here
    if not fw.wait_ready(link):
        sys.exit("[ERROR] no feedback within 6 s (DC power on? lab sketch at 460800?)")
    rd = Reader(link)
    rd.start()
    time.sleep(0.5)

    m = fw.load_map() or list(range(1, N + 1))           # map[joint] = servo ID
    role_of = {sid: j for j, sid in enumerate(m)}         # servo ID -> joint index
    inv0 = fw.load_invert() or [False] * N
    inv_of = {sid: inv0[j] for j, sid in enumerate(m)}    # servo ID -> inverted (follows the servo)
    start = {}
    msg = ["WIGGLE a servo to see which joint it is, then set its role. SAVE when done."]
    busy = [False]

    def wiggle(sid):
        if busy[0]:
            return
        with rd.lock:
            f = rd.latest
        if f is None or any(x is None for x in f):
            msg[0] = "wiggle refused: a servo reads ERR (a command would send it to 0 rad)"
            return
        q0 = [x["pos"] for x in f]
        k = sid - 1
        if abs(math.degrees(q0[k])) > fw.LIMIT_DEG[k] - 6:
            msg[0] = f"wiggle refused: ID {sid} is at {math.degrees(q0[k]):+.0f} deg, too close to its limit"
            return

        def run():
            busy[0] = True
            msg[0] = f"ID {sid} moves +-5 deg, the others hold ..."
            for off in (+5.0, -5.0, 0.0):
                q = list(q0)
                q[k] = q0[k] + math.radians(off)
                link.send(q)
                time.sleep(0.5)
            msg[0] = f"ID {sid} done - which joint moved? click its role to set it"
            busy[0] = False
        threading.Thread(target=run, daemon=True).start()

    def save():
        joints = sorted(role_of.values())
        if joints != list(range(N)):
            dup = [ROLES[j] for j in set(joints) if joints.count(j) > 1]
            msg[0] = f"NOT saved: every role exactly once (twice: {', '.join(dup)})"
            return
        mp = [0] * N
        for sid, j in role_of.items():
            mp[j] = sid
        invj = [bool(inv_of[mp[j]]) for j in range(N)]
        try:
            keep = {k: v for k, v in json.load(open(fw.MAP_JSON)).items() if k == "enc_shift"}
        except (OSError, ValueError):
            keep = {}
        json.dump({**keep, "map": mp, "invert": invj, "roles": {f"joint {j + 1} ({ROLES[j]})": f"servo ID {mp[j]}" for j in range(N)},
                   "saved": time.strftime("%Y-%m-%d %H:%M")}, open(fw.MAP_JSON, "w"), indent=1)
        msg[0] = f"saved: joint 1..6 = servo ID {mp}, inverted joints {[j + 1 for j in range(N) if invj[j]]}"
        print("[MAP]", msg[0])

    def on_mouse(ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        if y >= TOP + N * ROW_H + 10 and y <= TOP + N * ROW_H + 50:
            if 20 <= x <= 200:
                save()
            elif 220 <= x <= 400:
                for i in range(1, N + 1):
                    role_of[i] = i - 1
                    inv_of[i] = False
                msg[0] = "roles reset to the ID order (not saved yet)"
            return
        r = (y - TOP) // ROW_H
        if 0 <= r < N:
            sid = r + 1
            if 560 <= x <= 680:
                wiggle(sid)
            elif 700 <= x <= 880:
                role_of[sid] = (role_of[sid] + 1) % N
            elif 900 <= x <= 1030:
                inv_of[sid] = not inv_of[sid]
                msg[0] = f"ID {sid} {'INVERTED' if inv_of[sid] else 'normal'} (not saved yet)"

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        with rd.lock:
            f, t = rd.latest, rd.t
        img = np.full((TOP + N * ROW_H + 100, W, 3), 245, np.uint8)
        cv2.putText(img, "ID   angle     load     moved", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
        stale = time.monotonic() - t > 0.5
        joints = list(role_of.values())
        for r in range(N):
            sid, y = r + 1, TOP + r * ROW_H
            x_ = f[r] if f else None
            moved = 0.0
            if x_ is not None:
                d = math.degrees(x_["pos"])
                start.setdefault(sid, d)
                moved = d - start[sid]
            live = x_ is not None and abs(x_.get("vel", 0.0)) > 0.05
            bg = (180, 235, 180) if live else (255, 255, 255)
            cv2.rectangle(img, (10, y), (W - 10, y + ROW_H - 8), bg, -1)
            cv2.rectangle(img, (10, y), (W - 10, y + ROW_H - 8), (200, 200, 200), 1)
            txt = (f"{sid}   {math.degrees(x_['pos']):+7.1f}   {x_['load']:+5.2f} Nm   {moved:+6.1f}"
                   if x_ is not None else f"{sid}   ERR (no answer)")
            cv2.putText(img, txt, (20, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
            cv2.rectangle(img, (560, y + 12), (680, y + 52), (90, 140, 230), -1)
            cv2.putText(img, "WIGGLE", (575, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            j = role_of[sid]
            dup = joints.count(j) > 1
            cv2.rectangle(img, (700, y + 12), (880, y + 52), (60, 60, 200) if dup else (70, 160, 90), -1)
            cv2.putText(img, ROLES[j], (712, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.rectangle(img, (900, y + 12), (1030, y + 52), (30, 120, 230) if inv_of[sid] else (150, 150, 150), -1)
            cv2.putText(img, "INVERTED" if inv_of[sid] else "normal", (910, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        yb = TOP + N * ROW_H + 10
        cv2.rectangle(img, (20, yb), (200, yb + 40), (40, 120, 40), -1)
        cv2.putText(img, "SAVE", (80, yb + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(img, (220, yb), (400, yb + 40), (120, 120, 120), -1)
        cv2.putText(img, "RESET", (275, yb + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        note = "NO FEEDBACK" if stale else msg[0]
        cv2.putText(img, note[:95], (20, yb + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 200) if stale or note.startswith(("NOT", "wiggle refused")) else (40, 40, 40), 1)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(50) & 0xFF
        if k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
