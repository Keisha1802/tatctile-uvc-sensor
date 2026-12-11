#!/usr/bin/env python3
"""
servo_gui.py  —  light manual control of the 6 servos, SLOW, through the lab's ESP32 sketch
===========================================================================================
Same link as servo_fw.py (460800 baud, one line 'q1,..,q6' in rad -> all six servos).
The sketch itself moves fast (speed 3400), so this program ramps: every 50 ms it sends the
commanded angles moved at most SPEED deg/s toward the slider targets.

  ./run.sh --script=servo_gui.py            (sg dialout -c "..." if not in the dialout group)

Window: one slider per servo (target, deg), 'speed deg/s', 'load stop x0.1Nm'.
Keys (click the window first):
  SPACE  start / stop sending. Start = targets and commands set to the CURRENT angles, so
         nothing moves until you drag a slider. Stop = nothing more is sent (servos hold).
  h      hold here: targets = current angles (stops any motion)
  0      targets = 0 deg for all (slow move to the calibrated zero pose)
  r      RESET: stop sending, reboot the ESP32 (EN pulse through the USB adapter), wait for
         its feedback, targets = current angles. The servos keep holding their position.
  q/ESC  quit (stops sending first)
  MAX ENCODER / POSES (written to host/servo_grasp.json at once, what servo_grasp.py uses):
  m      MAX CLOSED here: the current angle of every joint = the furthest it may close ("limit")
  n      MAX OPEN here:   the current angle of every joint = the furthest it may open ("limit_open")
  g      GRIP TYPE to edit: normal -> parallel -> 2f_parallel -> push (shown at the top right)
  o / c  OPEN pose / CLOSED pose of that grip type = here (normal: servo_grasp.json,
         others: servo_grasp_<type>.json, the files servo_grasp.py's GRIP buttons load)
  a / z  go to that grip type's saved OPEN / CLOSED pose (slow, at the speed slider; SPACE first)
  u      max limits ON / OFF. Default OFF: sliders and typed targets go over the whole range
  t      TYPE A TARGET (deg), Enter = go, ESC = cancel, Backspace = delete:
           "3 45"            -> joint 3 to +45 deg
           "10 20 30 0 0 0"  -> all six joints
  The limits are drawn as red marks on each bar; with limits ON the sliders stay inside them (1 deg margin).
Safety: sending stops by itself when a servo reads ERR or the feedback stops (0.5 s), when
|load| stays above the load limit for 0.3 s (e.g. a gripper squeezing the tactile sensor;
ignored for 1 s after start, when torque switches on; slider 0 = off), or when a servo
lags its command by > 25 deg (blocked). Targets are clamped to the sketch limits minus 2 deg.
"""
import math
import sys
import threading
import time

import cv2
import numpy as np

import servo_fw as fw

N = fw.N
LIM = list(fw.LIMIT_DEG)                      # full range (only the ESP32 sketch clamps)
TICK = 0.05                                    # 20 Hz command rate
WIN = "Servo control (SPACE send on/off, h hold, 0 zero pose, r reset ESP32, q quit)"
OFF = 130                                      # trackbar value = deg + OFF


class Reader(threading.Thread):
    def __init__(self, link):
        super().__init__(daemon=True)
        self.link, self.latest, self.t, self.n_err = link, None, 0.0, 0
        self.lock = threading.Lock()

    def run(self):
        for ln in self.link.lines(1e9):
            f = fw.parse(ln)
            if f is None:
                continue
            with self.lock:
                self.latest, self.t = f, time.monotonic()
                if any(x is None for x in f):
                    self.n_err += 1

    def get(self):
        with self.lock:
            return self.latest, self.t


def reset_esp(link):
    """Reboot the ESP32 the way the flasher does: RTS pulls EN low through the board's
    auto-reset transistors (DTR kept high so it boots normally, not into download mode)."""
    s = link.s
    try:
        s.dtr = False
        s.rts = True
        time.sleep(0.15)
        s.rts = False
        return True
    except Exception as e:                       # adapter without modem lines
        print(f"[RESET] could not pulse RTS ({e}): press the EN/RST button on the board")
        return False


GRIPS = ["normal", "parallel", "2f_parallel", "push"]
POSES = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),
                                   "servo_grasp.json")


def load_poses():
    try:
        import json
        return json.load(open(POSES))
    except (OSError, ValueError):
        return {}


def grip_file(grip):
    import os
    return POSES if grip == "normal" else os.path.join(os.path.dirname(POSES), f"servo_grasp_{grip}.json")


def load_grip(grip):
    try:
        import json
        return json.load(open(grip_file(grip)))
    except (OSError, ValueError):
        return {}


def save_pose_key(key, vals, grip="normal"):
    """one key ('limit', 'limit_open', 'open', 'closed') of a grip type's pose file = vals (deg), atomic write.
    A new grip-type file gets the hand's limits copied from servo_grasp.json (as servo_grasp.py does)."""
    import json
    import os
    path = grip_file(grip)
    p = load_grip(grip)
    if grip != "normal" and not p:
        b = load_poses()
        p = {k: b[k] for k in ("limit", "limit_open") if k in b}
    p[key] = [round(float(v), 2) for v in vals]
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(p, fh, indent=1)
    os.replace(tmp, path)
    return path


def lim_range(state, i):
    """(lo, hi) a slider may go to: the sketch clamp, inside the max closed / max open (1 deg margin)"""
    lo, hi = -LIM[i], LIM[i]
    if state.get("use_lim", True):
        a, b = state["lim_c"][i], state["lim_o"][i]
        if a is not None and b is not None:
            lo, hi = max(lo, min(a, b) + 1.0), min(hi, max(a, b) - 1.0)
        elif a is not None:
            lo, hi = (max(lo, a + 1.0), hi) if a < 0 else (lo, min(hi, a - 1.0))
    return lo, hi


def draw(state):
    W, H = 760, 74 + 46 * N + 22
    img = np.full((H, W, 3), (34, 28, 26), np.uint8)
    on = state["sending"]
    cv2.putText(img, "SENDING" if on else "NOT SENDING (SPACE to start)", (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 200, 90) if on else (80, 160, 240), 2, cv2.LINE_AA)
    cv2.putText(img, f"speed {state['speed']:.0f} deg/s   load stop "
                + (f"{state['load_lim']:.1f} Nm" if state['load_lim'] > 0 else "OFF"),
                (430, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, f"GRIP TYPE: {state.get('grip', 'normal')}  (g = next)", (430, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 220, 240), 1, cv2.LINE_AA)
    if state["msg"]:
        cv2.putText(img, state["msg"], (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 190, 240), 1, cv2.LINE_AA)
    f = state["fb"]
    for i in range(N):
        y = 74 + 46 * i
        act = None if f is None or f[i] is None else math.degrees(f[i]["pos"])
        load = None if f is None or f[i] is None else f[i]["load"]
        cv2.putText(img, f"ID {i + 1}", (14, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        # angle bar: -limit .. +limit
        x0, x1, yb = 80, 520, y + 22
        cv2.line(img, (x0, yb), (x1, yb), (80, 80, 80), 2)
        sx = lambda d: int(x0 + (d + fw.LIMIT_DEG[i]) / (2 * fw.LIMIT_DEG[i]) * (x1 - x0))
        cv2.line(img, (sx(0), yb - 8), (sx(0), yb + 8), (120, 120, 120), 1)
        cv2.circle(img, (sx(state["target"][i]), yb), 7, (60, 160, 240), 2)          # target
        if on:
            cv2.circle(img, (sx(state["cmd"][i]), yb), 4, (230, 160, 60), -1)        # command
        for lv, lab in ((state["lim_c"][i], "C"), (state["lim_o"][i], "O")):      # max closed / max open
            if lv is not None:
                xx = sx(max(-fw.LIMIT_DEG[i], min(fw.LIMIT_DEG[i], lv)))
                cv2.line(img, (xx, yb - 12), (xx, yb + 12), (60, 60, 230), 2)
                cv2.putText(img, lab, (xx - 4, yb - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 230), 1, cv2.LINE_AA)
        if act is not None:
            cv2.circle(img, (sx(max(-fw.LIMIT_DEG[i], min(fw.LIMIT_DEG[i], act))), yb), 5, (120, 220, 120), -1)
        txt = (f"act {act:+6.1f}  tgt {state['target'][i]:+6.1f}" if act is not None else "ERR")
        cv2.putText(img, txt, (535, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        if load is not None:
            frac = min(1.0, abs(load) / (state["load_lim"] if state["load_lim"] > 0 else 4.8))
            col = (90, 200, 90) if frac < 0.6 else (60, 190, 240) if frac < 0.9 else (60, 60, 230)
            cv2.rectangle(img, (535, y + 26), (535 + int(150 * frac), y + 34), col, -1)
            cv2.putText(img, f"{load:+.2f}Nm", (690, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "green = actual  orange = target  red C/O = max closed/open"
                + ("" if state.get("use_lim", True) else "  (LIMITS IGNORED: u)")
                + "   m max-closed  n max-open  o/c pose", (14, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    return img


def main():
    args = sys.argv[1:]
    port, baud = None, 460800
    for a in args:
        if a.startswith("--port="):
            port = a.split("=", 1)[1]
        elif a.startswith("--baud="):
            baud = int(a.split("=", 1)[1])
    port = port or fw.find_port()
    print(f"[INFO] {port} @ {baud}")
    link = fw.Link(port, baud, clamp=False)   # no limits while setting servos
    if not fw.wait_ready(link):
        sys.exit("[ERROR] no feedback within 6 s (DC power on? sketch at 460800?)")
    rd = Reader(link); rd.start()
    time.sleep(0.3)

    f, _ = rd.get()
    cur = [math.degrees(x["pos"]) if x else 0.0 for x in (f or [None] * N)]
    P0 = load_poses()
    st = dict(sending=False, speed=10.0, load_lim=3.0, msg="", fb=f, t_start=0.0, heavy_n=0, use_lim=False, typing=None, grip="normal",
              lim_c=list(P0.get("limit") or [None] * N), lim_o=list(P0.get("limit_open") or [None] * N),
              target=[max(-LIM[i], min(LIM[i], cur[i])) for i in range(N)], cmd=list(cur))

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for i in range(N):
        cv2.createTrackbar(f"ID{i + 1} deg+{OFF}", WIN, int(round(st["target"][i])) + OFF, 2 * OFF, lambda _: None)
    cv2.createTrackbar("speed deg/s", WIN, 10, 60, lambda _: None)
    cv2.createTrackbar("load stop x0.1Nm", WIN, 30, 48, lambda _: None)   # 0 = off

    def set_targets(vals):
        for i in range(N):
            lo, hi = lim_range(st, i)
            v = max(lo, min(hi, vals[i])) if lo <= hi else vals[i]
            st["target"][i] = v
            cv2.setTrackbarPos(f"ID{i + 1} deg+{OFF}", WIN, int(round(v)) + OFF)

    def stop(why):
        if st["sending"]:
            print(f"[STOP] {why}")
        st["sending"], st["msg"] = False, why

    t_next = time.monotonic()
    while True:
        f, t_fb = rd.get()
        st["fb"] = f
        now = time.monotonic()
        for i in range(N):
            lo, hi = lim_range(st, i)
            v = cv2.getTrackbarPos(f"ID{i + 1} deg+{OFF}", WIN) - OFF
            st["target"][i] = max(lo, min(hi, v)) if lo <= hi else max(-LIM[i], min(LIM[i], v))
        st["speed"] = max(1, cv2.getTrackbarPos("speed deg/s", WIN))
        st["load_lim"] = cv2.getTrackbarPos("load stop x0.1Nm", WIN) / 10.0      # 0 = off

        if st["sending"]:
            if f is None or now - t_fb > 0.5:
                stop("feedback stopped -> not sending")
            elif any(x is None for x in f):
                stop("a servo reads ERR -> not sending (a command would send it to 0 rad)")
            else:
                act = [math.degrees(x["pos"]) for x in f]
                heavy = [i + 1 for i in range(N) if st["load_lim"] > 0
                         and abs(f[i]["load"]) > st["load_lim"]]
                if now - st["t_start"] < 1.0:          # torque switching on: load spikes
                    heavy = []
                st["heavy_n"] = st["heavy_n"] + 1 if heavy else 0
                heavy = heavy if st["heavy_n"] >= 6 else []      # ~0.3 s above the limit
                lag = [i + 1 for i in range(N) if abs(act[i] - st["cmd"][i]) > 25]
                if heavy:
                    set_targets(act); stop(f"load > {st['load_lim']:.1f} Nm on ID {heavy}: held where it is")
                elif lag:
                    set_targets(act); stop(f"ID {lag} not following (> 25 deg behind): held")
                elif now >= t_next:
                    step = st["speed"] * TICK
                    for i in range(N):
                        d = st["target"][i] - st["cmd"][i]
                        st["cmd"][i] += max(-step, min(step, d))
                    link.send([math.radians(c) for c in st["cmd"]])
                    t_next = now + TICK

        if st["typing"] is not None:
            st["msg"] = f"TARGET (deg): {st['typing']}_    ('3 45' = joint 3, or 6 numbers; Enter / ESC)"
        cv2.imshow(WIN, draw(st))
        k = cv2.waitKey(20) & 0xFF
        if st["typing"] is not None:              # typed-target mode swallows every key
            if k in (13, 10):
                txt, st["typing"] = st["typing"], None
                try:
                    v = [float(x) for x in txt.replace(",", " ").split()]
                except ValueError:
                    v = []
                if len(v) == 2 and float(v[0]).is_integer() and 1 <= int(v[0]) <= N:
                    tg = list(st["target"]); tg[int(v[0]) - 1] = v[1]
                elif len(v) == N:
                    tg = v
                else:
                    tg = None
                if tg is None:
                    st["msg"] = f"not understood: '{txt}' (type '3 45' or six numbers)"
                else:
                    set_targets(tg)
                    st["msg"] = ("target: " + " ".join(f"ID{i + 1} {a:+.0f}" for i, a in enumerate(st["target"]))
                                 + ("" if st["sending"] else "   (press SPACE to send)"))
                    print("[TARGET] " + st["msg"])
            elif k == 27:
                st["typing"], st["msg"] = None, "target typing cancelled"
            elif k in (8, 127):
                st["typing"] = st["typing"][:-1]
            elif k != 255 and chr(k) in "0123456789-+. ,":
                st["typing"] += chr(k)
            continue
        if 65 <= k <= 90:                       # CAPS LOCK: H = h, Q = q, ...
            k += 32
        if k in (ord("q"), 27):
            stop("quit"); break
        if k == ord(" "):
            if st["sending"]:
                stop("stopped by user (servos hold the last command)")
            elif f is None or any(x is None for x in f):
                st["msg"] = "cannot start: a servo reads ERR or no feedback"
            else:
                act = [math.degrees(x["pos"]) for x in f]
                out = [i + 1 for i in range(N) if abs(act[i]) > LIM[i]]
                st["cmd"] = list(act); set_targets(act)
                st["sending"], st["msg"] = True, "sending: drag a slider or t = type a target; SPACE = stop"
                if out:     # no refusal: the ESP32 sketch itself clamps that joint to its +-limit
                    st["msg"] = f"sending. NOTE ID {out} is past the ESP32 sketch clamp: it is pulled back to it"
                st["t_start"], st["heavy_n"] = time.monotonic(), 0
                print("[START] sending (targets = current angles)" + (f"  ID {out} past the sketch clamp" if out else ""))
        elif k == ord("h") and f is not None and all(x is not None for x in f):
            set_targets([math.degrees(x["pos"]) for x in f]); st["msg"] = "hold: targets = current angles"
        elif k == ord("r"):
            stop("reset: rebooting the ESP32 ...")
            cv2.imshow(WIN, draw(st)); cv2.waitKey(1)
            reset_esp(link)
            t_w = time.monotonic()
            while time.monotonic() - t_w < 6.0:          # wait for fresh feedback after boot
                f2, t2 = rd.get()
                if f2 is not None and t2 > t_w + 0.3:
                    break
                time.sleep(0.05)
            f2, t2 = rd.get()
            if f2 is not None and t2 > t_w + 0.3 and all(x is not None for x in f2):
                set_targets([math.degrees(x["pos"]) for x in f2])
                st["cmd"] = [math.degrees(x["pos"]) for x in f2]
                st["msg"] = "reset done: targets = current angles (SPACE to send)"
            else:
                st["msg"] = "reset: no (complete) feedback yet - check DC power / ERR servos"
            print("[RESET] " + st["msg"])
        elif k in (ord("m"), ord("n"), ord("o"), ord("c")):
            if f is None or any(x is None for x in f):
                st["msg"] = "not saved: a servo reads ERR / no feedback"
            else:
                act = [math.degrees(x["pos"]) for x in f]
                key = {ord("m"): "limit", ord("n"): "limit_open", ord("o"): "open", ord("c"): "closed"}[k]
                gr = st["grip"] if key in ("open", "closed") else "normal"
                path = save_pose_key(key, act, gr)
                if key == "limit":
                    st["lim_c"] = [round(a, 2) for a in act]
                elif key == "limit_open":
                    st["lim_o"] = [round(a, 2) for a in act]
                lab = {"limit": "MAX CLOSED", "limit_open": "MAX OPEN", "open": "OPEN pose", "closed": "CLOSED pose"}[key]
                if key in ("open", "closed"):
                    lab = f"{st['grip']} {lab}"
                st["msg"] = f"{lab} saved: " + " ".join(f"ID{i + 1} {a:+.1f}" for i, a in enumerate(act))
                print(f"[SAVE] {st['msg']} -> {path}")
        elif k == ord("g"):
            st["grip"] = GRIPS[(GRIPS.index(st["grip"]) + 1) % len(GRIPS)]
            P_ = load_grip(st["grip"])
            have = [x for x in ("open", "closed") if P_.get(x)]
            st["msg"] = (f"editing grip type {st['grip']} (saved: {', '.join(have) or 'nothing yet'})"
                         "  a/z = go to open/closed, o/c = save here")
        elif k in (ord("a"), ord("z")):
            which = "open" if k == ord("a") else "closed"
            P_ = load_grip(st["grip"]).get(which)
            if not P_:
                st["msg"] = f"{st['grip']}: no {which} pose saved yet"
            else:
                set_targets([float(v) for v in P_])
                st["msg"] = (f"-> {st['grip']} {which} pose" + ("" if st["sending"] else "   (press SPACE to send)"))
        elif k == ord("t"):
            st["typing"] = ""
        elif k == ord("u"):
            st["use_lim"] = not st["use_lim"]
            st["msg"] = ("limits ON: sliders stay inside max closed / max open" if st["use_lim"]
                         else "limits IGNORED: drive past the old max to find a new one, then m / n")
        elif k == ord("0"):
            set_targets([0.0] * N); st["msg"] = f"moving to the zero pose at {st['speed']:.0f} deg/s"
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
