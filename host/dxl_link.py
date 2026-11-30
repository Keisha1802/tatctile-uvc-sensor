#!/usr/bin/env python3
"""
dxl_link.py  —  the Dynamixel gripper (U2D2) behind the same interface as the ESP32 servo link
===============================================================================================
servo_grasp.py (tactile PID grasp, slip, tilt, base alignment ...) talks to its servos through
servo_fw.Link: lines()  ->  'pos,load,vel' x 6 (rad from the zero, N*m, rad/s), send(q) <- 6 target
angles in rad. DxlLink gives exactly that for the Dynamixel gripper, so the whole tactile controller
runs on it unchanged:   ./run.sh --script=servo_grasp.py --dxl --sensor=triple

Joint order (the controller's ID1-3 = fingers, ID4-6 = base / rotation, pairs ID4->ID1 ...):
    controller ID1 ID2 ID3 = Dynamixel FLEX 4 5 6      (XC330, mode 5 current-based position)
    controller ID4 ID5 ID6 = Dynamixel ROT  1 2 3      (XC430, mode 4 extended position + PWM cap)
Zero (0 rad) = the calibration of dynamixel_u2d2/calib.json: finger OPEN / rotation STRAIGHT.
Fingers CLOSE toward NEGATIVE angles (the tactile hand's convention: limit closed is negative).

Settings come from the gripper GUI's JSON files (dynamixel_u2d2/calib.json, poses.json):
flex open / close limits, rotation straight, grip current ('Grip current' slider), saved grips.
sync_poses() writes them into host/dxl/servo_grasp*.json (the controller's pose sets) at every start.

Load: flex = Present Current x NM_PER_MA (XC330-T288 ~ 0.92 N*m stall at ~0.8 A, approximate);
      rotation = Present Load (0.1 %) x ROT_STALL_NM. Both are estimates (--dxl-nm-per-ma=, --dxl-rot-nm=).
"""
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DXL_DIR = os.path.join(os.path.dirname(HERE), "dynamixel_u2d2")
CALIB_JSON = os.path.join(DXL_DIR, "calib.json")
POSES_JSON = os.path.join(DXL_DIR, "poses.json")
OUT_DIR = os.path.join(HERE, "dxl")              # the controller's pose sets for this hand

try:
    from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler
except ImportError:                              # the gripper's own venv has it
    import glob
    for sp in glob.glob(os.path.join(DXL_DIR, "dxl-env", "lib", "python3*", "site-packages")):
        sys.path.append(sp)
    try:
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler
    except ImportError:
        sys.exit("[ERROR] dynamixel_sdk missing:  .venv/bin/pip install dynamixel-sdk")

sys.path.insert(0, DXL_DIR)
import dxl_protocol as PROTO                     # the SAME servo protocol as the gripper GUI (one file, both use it)

FLEX, ROT = PROTO.FLEX_IDS, PROTO.ROT_IDS
ORDER = FLEX + ROT                               # controller index i -> Dynamixel ID
TPR = 4096                                       # ticks per turn
ADDR_MODE, ADDR_PWM_LIMIT, ADDR_CUR_LIMIT, ADDR_TORQUE = (PROTO.ADDR_OPERATING_MODE, PROTO.ADDR_PWM_LIMIT,
                                                    PROTO.ADDR_CURRENT_LIMIT, PROTO.ADDR_TORQUE_ENABLE)
ADDR_GOAL_PWM, ADDR_GOAL_CUR, ADDR_ACC, ADDR_VEL, ADDR_GOAL_POS = (PROTO.ADDR_GOAL_PWM, PROTO.ADDR_GOAL_CURRENT,
                                                                   PROTO.ADDR_PROFILE_ACCELERATION,
                                                                   PROTO.ADDR_PROFILE_VELOCITY, PROTO.ADDR_GOAL_POSITION)
ADDR_DRIVE_MODE = PROTO.ADDR_DRIVE_MODE
ADDR_FB, LEN_FB = 126, 10                        # 126 current|load (2), 128 velocity (4), 132 position (4)
NM_PER_MA = 0.92 / 800.0
ROT_STALL_NM = 1.9


def s16(v):
    return v - 65536 if v > 32767 else v


def s32(v):
    return v - 4294967296 if v > 2147483647 else v


def load_calib():
    flex = {4: (574, 1283), 5: (1575, 2302), 6: (1841, 2437)}
    rot = {1: 2048, 2: 2048, 3: 2048}
    gui = {}
    try:
        d = json.load(open(CALIB_JSON))
        for k, v in (d.get("flex_limits") or {}).items():
            if int(k) in flex:
                flex[int(k)] = (int(v[0]), int(v[1]))
        for k, v in (d.get("rot_home") or {}).items():
            if int(k) in rot:
                rot[int(k)] = int(v)
        gui = d.get("gui") or {}
    except (OSError, ValueError, TypeError, IndexError):
        print(f"[DXL] no usable {CALIB_JSON}: built-in calibration")
    return flex, rot, gui


def tick_to_ctrl(dxl_id, ticks_rel, flex):
    """ticks from the zero -> controller angle (rad); fingers close negative"""
    if dxl_id in flex:
        o, c = flex[dxl_id]
        sg = 1 if c >= o else -1
        return -sg * ticks_rel * 2 * math.pi / TPR
    return ticks_rel * 2 * math.pi / TPR


def ctrl_to_tick(dxl_id, rad, flex):
    if dxl_id in flex:
        o, c = flex[dxl_id]
        sg = 1 if c >= o else -1
        return -sg * rad * TPR / (2 * math.pi)
    return rad * TPR / (2 * math.pi)


# ---------------------------------------------------------------- pose sets for servo_grasp.py
# the gripper GUI's built-in grips (rotation in ticks for a straight finger at 2048; flex: 'o' open, 'c' close)
BUILTIN = {
    "HOME OPEN": ({1: 2048, 2: 2048, 3: 2048}, "ooo"), "HOME CLOSE": ({1: 2048, 2: 2048, 3: 2048}, "ccc"),
    "3F PARALLEL OPEN": ({1: 2754, 2: 1400, 3: 2048}, "ooo"), "3F PARALLEL CLOSE": ({1: 2754, 2: 1400, 3: 2048}, "ccc"),
    "2F PARALLEL OPEN": ({1: 1700, 2: 2400, 3: 2048}, "ooo"), "2F PARALLEL CLOSE": ({1: 1700, 2: 2400, 3: 2048}, "cco"),
    "PUSH": ({1: 2754, 2: 1400, 3: 2048}, "ooc"),
}
# grip types of the controller = EVERY grip of the gripper GUI (30 Nov). The controller closes the same three fingers
# in every grip type (ID1-3 open / closed of the circular grip); a grip type only sets the ROTATIONS (the pads):
#   normal = HOME (circular), parallel = 3F PARALLEL, 2f_parallel = 2F PARALLEL, push = PUSH
SETS = {"normal": ("HOME OPEN", "HOME CLOSE"), "parallel": ("3F PARALLEL OPEN", "3F PARALLEL CLOSE"),
        "2f_parallel": ("2F PARALLEL OPEN", "2F PARALLEL CLOSE"), "push": ("PUSH", "PUSH")}


def grip_rel(name, flex, saved):
    """{dxl id: ticks from the zero} of one GUI grip: saved in poses.json, else the built-in one"""
    q = saved.get(name)
    if isinstance(q, dict):
        try:
            return {i: int(q[str(i)]) for i in ORDER}
        except (KeyError, TypeError, ValueError):
            pass
    rv, fl = BUILTIN[name]
    out = {i: rv[i] - 2048 for i in ROT}
    out.update({f: 0 if ch == "o" else flex[f][1] - flex[f][0] for f, ch in zip(FLEX, fl)})
    return out


def sync_poses():
    """dynamixel_u2d2 calib.json + poses.json -> host/dxl/servo_grasp.json (circular = HOME OPEN / CLOSE),
    servo_grasp_parallel.json (3F), servo_grasp_2f_parallel.json (2F), servo_grasp_push.json (PUSH). Only open / closed / limit /
    limit_open are written; everything the controller learned in these files (align ...) is kept."""
    flex, rot, _ = load_calib()
    try:
        saved = json.load(open(POSES_JSON))
    except (OSError, ValueError):
        saved = {}
    os.makedirs(OUT_DIR, exist_ok=True)
    deg = lambda i, t: round(math.degrees(tick_to_ctrl(i, t, flex)), 2)
    lim_c = [deg(f, flex[f][1] - flex[f][0]) for f in FLEX]
    out = {}
    home_o, home_c = grip_rel("HOME OPEN", flex, saved), grip_rel("HOME CLOSE", flex, saved)
    # EACH GRIP CLOSES ITS FINGERS AS FAR AS ITS OWN SAVED CLOSE POSE (30 Nov: in the GUI the 3F PARALLEL CLOSE
    # pose put the pads on the object at ID5 -78.8 / ID6 -70.9, but the controller closed every grip only to the
    # circular grip's angles / the calibrated CLOSE (-72.5 / -66.7) and stopped short of it). A finger that the
    # grip keeps open (2F: finger 3) closes like the circular grip. Max closed per finger = the furthest of
    # the calibrated CLOSE and every saved close pose.
    sets_rel = {}
    for nm, (a, b) in SETS.items():
        o, c = grip_rel(a, flex, saved), grip_rel(b, flex, saved)
        parked = []
        if nm != "normal":                              # open: the circular grip's fingers; pads: this grip's
            # a finger this grip keeps OPEN in its close pose (2F: finger 3) is PARKED: it stays open
            parked = [k + 1 for k, f in enumerate(FLEX) if abs(c[f] - o[f]) <= 60]
            if nm == "2f_parallel" and 3 not in parked:  # 2-finger parallel: finger 3 always stays open
                parked.append(3)
            c = {**{f: (c[f] if abs(c[f] - home_o[f]) > 60 else home_c[f]) for f in FLEX}, **{r: o[r] for r in ROT}}
            o = {**{f: home_o[f] for f in FLEX}, **{r: o[r] for r in ROT}}
        sx = PROTO.CLOSE_EXTRA_TICKS                     # forced extra closing, in the finger's closing direction
        c = {**c, **{f: c[f] + sx * (1 if flex[f][1] >= flex[f][0] else -1) for f in FLEX}}
        sets_rel[nm] = (a, b, o, c, parked)
    far = {f: max([flex[f][1] - flex[f][0]] + [sr[3][f] for sr in sets_rel.values() if FLEX.index(f) + 1 not in sr[4]],
                  key=lambda t: t * (1 if flex[f][1] >= flex[f][0] else -1)) for f in FLEX}
    lim_c = [round(deg(f, far[f]) - 2.0, 2) for f in FLEX]   # 2 deg beyond: the controller keeps 1 deg inside it
    for nm, (a, b, o, c, parked) in sets_rel.items():
        path = os.path.join(OUT_DIR, "servo_grasp.json" if nm == "normal" else f"servo_grasp_{nm}.json")
        try:
            p = json.load(open(path))
        except (OSError, ValueError):
            p = {}
        p["open"] = [deg(i, o[i]) for i in ORDER]
        p["closed"] = [deg(i, c[i]) for i in ORDER]
        p["limit"] = lim_c + p["closed"][3:]            # fingers: calibrated CLOSE; rotation: as the grip
        # max open 1.5 deg beyond the open pose (the controller stays 1 deg inside it): with max open = the open
        # pose the grip-type change waited forever for 'fingers fully open' (target 1 deg short of it)
        p["limit_open"] = [round(max(v, 0.0) + 1.5, 2) for v in p["open"][:3]] + p["open"][3:]
        p["parked"] = parked                            # controller finger ids that stay open in this grip
        p["_source"] = f"dynamixel_u2d2 calib.json + poses.json ('{a}' / '{b}'), {time.strftime('%Y-%m-%d %H:%M')}"
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(p, fh, indent=1)
        os.replace(tmp, path)
        out[nm] = p
        src = "poses.json" if a in saved or b in saved else "built-in"
        print(f"[DXL] grip '{nm}' ({src}): open " + " ".join(f"{v:+.1f}" for v in p["open"])
              + " | closed " + " ".join(f"{v:+.1f}" for v in p["closed"]) + f"  -> {os.path.relpath(path, HERE)}")
    return os.path.join(OUT_DIR, "servo_grasp.json")


# ---------------------------------------------------------------- the link
class DxlLink:
    def __init__(self, port=None, baud=PROTO.BAUDRATE, args=()):
        def opt(name, default, cast=float):
            for a in args:
                if a.startswith(f"--{name}="):
                    return cast(a.split("=", 1)[1])
            return default
        self.port_name = port or PROTO.DEVICENAME
        self.baud = baud
        self.nm_per_ma = opt("dxl-nm-per-ma", NM_PER_MA)
        self.rot_nm = opt("dxl-rot-nm", ROT_STALL_NM)
        self.flex, rot_home, gui = load_calib()
        self.cur = int(opt("dxl-current", PROTO.GRASP_CURRENT_FLEX, int))
        self.p_gain = int(opt("dxl-p-gain", PROTO.FLEX_P_GAIN, int))
        self.i_gain = int(opt("dxl-i-gain", PROTO.FLEX_I_GAIN, int))
        self.zero = {f: self.flex[f][0] for f in FLEX}
        self.zero.update({r: rot_home[r] for r in ROT})
        self.t_temp = {}
        self.reboot_t, self.last, self.t_errnote = {}, {}, {}
        self.turn = {}                                   # encoder frame: whole turns found at the first read
        self.lock = threading.Lock()
        self.dead_until = 0.0
        self.n_lost = 0
        self.pk = PacketHandler(2.0)
        for k in range(10):                              # the U2D2 may be re-connecting on USB right now
            try:
                self._open()
                break
            except OSError:
                if k == 9:
                    raise
                print(f"[DXL] {self.port_name} not ready - retry {k + 1}/9 in 1 s", flush=True)
                time.sleep(1.0)
        self._setup()

    # ---- port
    def _open(self):
        self.port = PortHandler(self.port_name)
        try:
            ok = self.port.openPort() and self.port.setBaudRate(self.baud)
        except Exception as e:
            ok = False
            print(f"[DXL] {self.port_name}: {e}")
        if not ok:
            raise OSError(f"cannot open {self.port_name} (gripper GUI still open? U2D2 plugged in?)")
        self.sr = GroupSyncRead(self.port, self.pk, ADDR_FB, LEN_FB)
        for i in ORDER:
            self.sr.addParam(i)

    def _lost(self, e):
        self.n_lost += 1
        print(f"[DXL] U2D2 lost ({e}) - reopening {self.port_name} (check: sudo dmesg | tail)", flush=True)
        try:
            self.port.closePort()
        except Exception:
            pass
        self.dead_until = time.monotonic() + 1.0

    def _revive(self):
        if self.dead_until == 0.0:
            return True
        if time.monotonic() < self.dead_until:
            return False
        try:
            self._open()
            self.dead_until = 0.0
            print("[DXL] U2D2 back", flush=True)
            return True
        except OSError:
            self.dead_until = time.monotonic() + 1.0
            return False

    # ---- servo setup: no torque drop when the mode is already right (never release the fingers)
    def _w(self, fn, i, addr, v):
        res, err = fn(self.port, i, addr, v)
        return res == COMM_SUCCESS and not err

    def _setup(self):
        with self.lock:
            for i in ORDER:
                self._setup_one(i)
            self.port.is_using = False

    def _setup_one(self, i):
        """mode, caps, gains, profile of one servo; then torque on holding where it is (lock held by the caller)"""
        if True:
            if True:
                want = 5 if i in FLEX else 4
                mode, res, _ = self.pk.read1ByteTxRx(self.port, i, ADDR_MODE)
                pos, res2, _ = self.pk.read4ByteTxRx(self.port, i, 132)
                if res != COMM_SUCCESS or res2 != COMM_SUCCESS:
                    print(f"[DXL] ID {i}: no answer")
                    return False
                dm, res3, _ = self.pk.read1ByteTxRx(self.port, i, ADDR_DRIVE_MODE)
                need_dm = res3 == COMM_SUCCESS and bool(dm & 0x04)   # velocity-based profile, like the GUI
                sd, res4, _ = self.pk.read1ByteTxRx(self.port, i, PROTO.ADDR_SHUTDOWN)
                need_sd = i in FLEX and res4 == COMM_SUCCESS and bool(sd & PROTO.FLEX_SHUTDOWN_CLEAR)
                if mode != want or need_dm or need_sd:       # one servo at a time: the others keep holding
                    self._w(self.pk.write1ByteTxRx, i, ADDR_TORQUE, 0)
                    if mode != want and not self._w(self.pk.write1ByteTxRx, i, ADDR_MODE, want) and want == 5:
                        want = 4
                        self._w(self.pk.write1ByteTxRx, i, ADDR_MODE, 4)
                    if need_dm and self._w(self.pk.write1ByteTxRx, i, ADDR_DRIVE_MODE, dm & ~0x04):
                        print(f"[DXL] ID {i}: profile back to velocity-based (same as the gripper GUI)")
                    if need_sd and self._w(self.pk.write1ByteTxRx, i, PROTO.ADDR_SHUTDOWN,
                                           sd & ~PROTO.FLEX_SHUTDOWN_CLEAR):
                        print(f"[DXL] ID {i}: overload no longer switches the torque off (Shutdown {sd} -> "
                              f"{sd & ~PROTO.FLEX_SHUTDOWN_CLEAR}; overheat still does, stored in the servo)")
                if i in FLEX:                                # finger stiffness (RAM: set at every start)
                    gs = []
                    for nm_, ad_, v_ in (("P", PROTO.ADDR_POS_P_GAIN, self.p_gain), ("I", PROTO.ADDR_POS_I_GAIN, self.i_gain),
                                         ("D", PROTO.ADDR_POS_D_GAIN, PROTO.FLEX_D_GAIN)):
                        old_, r_, _ = self.pk.read2ByteTxRx(self.port, i, ad_)
                        if v_ is not None and r_ == COMM_SUCCESS and old_ != v_:
                            self._w(self.pk.write2ByteTxRx, i, ad_, int(v_))
                            gs.append(f"{nm_} {old_}->{int(v_)}")
                        elif r_ == COMM_SUCCESS:
                            gs.append(f"{nm_} {old_}")
                    if not getattr(self, "_gains_shown", set()) >= {i}:
                        print(f"[DXL] ID {i}: position gains " + ", ".join(gs))
                        self._gains_shown = getattr(self, "_gains_shown", set()) | {i}
                if want == 5:
                    lim, r_, _ = self.pk.read2ByteTxRx(self.port, i, ADDR_CUR_LIMIT)
                    gc = min(self.cur, lim) if r_ == COMM_SUCCESS and lim > 0 else self.cur
                    self._w(self.pk.write2ByteTxRx, i, ADDR_GOAL_CUR, gc)
                    cap = f"current {gc} (~{gc * self.nm_per_ma:.2f} N*m max)"
                else:
                    lim, r_, _ = self.pk.read2ByteTxRx(self.port, i, ADDR_PWM_LIMIT)
                    pw = min(PROTO.GOAL_PWM_ROT, lim) if r_ == COMM_SUCCESS and lim > 0 else PROTO.GOAL_PWM_ROT
                    self._w(self.pk.write2ByteTxRx, i, ADDR_GOAL_PWM, pw)
                    cap = f"PWM {pw}"
                self._w(self.pk.write4ByteTxRx, i, ADDR_ACC, PROTO.PROFILE_ACCELERATION)
                self._w(self.pk.write4ByteTxRx, i, ADDR_VEL, PROTO.PROFILE_VELOCITY)
                self._w(self.pk.write4ByteTxRx, i, ADDR_GOAL_POS, pos & 0xFFFFFFFF)   # hold where it is
                self._w(self.pk.write1ByteTxRx, i, ADDR_TORQUE, 1)
                print(f"[DXL] ID {i} ({'flex' if i in FLEX else 'rot'}): mode {want}, cap {cap}, holds at {s32(pos)}")
                return True

    def check_hw(self):
        """OVERLOAD / hardware error (addr 70): the servo switched its torque OFF - the finger went limp and the
        object dropped (30 Nov, ID 6 under a long squeeze). Reboot it, set it up again, hold where it is."""
        with self.lock:
            if self.dead_until:
                return
            try:
                vmin = None                                  # supply voltage: dips when the fingers squeeze hard
                for i in FLEX:
                    vv, r_, _ = self.pk.read2ByteTxRx(self.port, i, 144)
                    if r_ == COMM_SUCCESS:
                        vmin = vv / 10.0 if vmin is None else min(vmin, vv / 10.0)
                if vmin is not None:
                    self.vmin = min(getattr(self, "vmin", 99.0), vmin)
                    if vmin < PROTO.VOLT_WARN and time.monotonic() - getattr(self, "t_volt", 0.0) > 5:
                        self.t_volt = time.monotonic()
                        print(f"[DXL] !! servo supply {vmin:.1f} V while squeezing (normal ~12.2 V): the power "
                              f"supply is too weak for this grip -> servos / U2D2 may reset", flush=True)
                for i in FLEX:                               # temperature of the fingers (they squeeze for long)
                    tc, res, _ = self.pk.read1ByteTxRx(self.port, i, PROTO.ADDR_PRESENT_TEMPERATURE)
                    if res == COMM_SUCCESS and tc >= PROTO.TEMP_WARN and time.monotonic() - self.t_temp.get(i, 0) > 10:
                        self.t_temp[i] = time.monotonic()
                        print(f"[DXL] !! ID {i}: {tc} deg C - hot from squeezing; open the hand for a while "
                              f"(it switches off by itself at its temperature limit)", flush=True)
                for i in ORDER:
                    err, res, _ = self.pk.read1ByteTxRx(self.port, i, 70)
                    if res == COMM_SUCCESS and not err and i not in self.reboot_t:
                        # TORQUE OFF WITHOUT AN ERROR = the servo restarted (supply dip while all fingers squeeze:
                        # 30 Nov 14:36, feedback stopped and then a finger went limp) -> set it up again at once
                        tq, r_, _ = self.pk.read1ByteTxRx(self.port, i, ADDR_TORQUE)
                        if r_ == COMM_SUCCESS and tq == 0:
                            vv, _, _ = self.pk.read2ByteTxRx(self.port, i, 144)
                            print(f"[DXL] !! ID {i}: torque OFF without an error -> it restarted (supply dip? now "
                                  f"{vv / 10:.1f} V) -> torque on again", flush=True)
                            self.turn.pop(i, None)
                            self._setup_one(i)
                            self.n_restart = getattr(self, "n_restart", 0) + 1
                        continue
                    if res != COMM_SUCCESS:
                        continue
                    why = ", ".join(n for b, n in ((0, "voltage"), (2, "overheat"), (3, "encoder"), (4, "shock"),
                                                   (5, "OVERLOAD")) if err >> b & 1) or str(err)
                    if i in self.reboot_t:
                        continue
                    tq, r_, _ = self.pk.read1ByteTxRx(self.port, i, ADDR_TORQUE)
                    if r_ == COMM_SUCCESS and tq == 1:
                        # the error flag is set but the torque is still ON (overload is no longer a shutdown
                        # reason on the fingers): NEVER reboot then - the reboot itself dropped the finger and
                        # the bus (30 Nov 14:41). Report it once in a while only.
                        if time.monotonic() - self.t_errnote.get(i, 0.0) > 10:
                            self.t_errnote[i] = time.monotonic()
                            tc, _, _ = self.pk.read1ByteTxRx(self.port, i, PROTO.ADDR_PRESENT_TEMPERATURE)
                            print(f"[DXL] ID {i}: error flag {err} ({why}, {tc} deg C) but torque still on -> "
                                  f"kept holding (no reboot)", flush=True)
                        continue
                    tc, _, _ = self.pk.read1ByteTxRx(self.port, i, PROTO.ADDR_PRESENT_TEMPERATURE)
                    print(f"[DXL] !! ID {i}: hardware error {err} ({why}, {tc} deg C) -> torque was off; rebooting it",
                          flush=True)
                    self.pk.reboot(self.port, i)
                    self.reboot_t[i] = time.monotonic()      # NO waiting here: the bus keeps reading the others
                    self.turn.pop(i, None)                   # reboot restarts the multi-turn count
                    self.n_hw = getattr(self, "n_hw", 0) + 1
                for i, t_ in list(self.reboot_t.items()):    # rebooted servos: set up again once they are back
                    if time.monotonic() - t_ < 0.6:
                        continue
                    if self._setup_one(i):
                        del self.reboot_t[i]
                    elif time.monotonic() - t_ > 5.0:
                        print(f"[DXL] !! ID {i}: does not come back after the reboot - check its cable / power",
                              flush=True)
                        del self.reboot_t[i]
            except Exception as e:
                self._lost(e)
            finally:
                self.port.is_using = False

    # ---- the servo_fw.Link interface
    def read_fb(self):
        """-> list of 6 dicts (controller order) or None per servo; None when the bus is down"""
        with self.lock:
            if not self._revive():
                return self._bridge()
            try:
                res = self.sr.txRxPacket()
            except Exception as e:
                self._lost(e)
                return self._bridge()
            finally:
                self.port.is_using = False
            out = []
            now = time.monotonic()
            for i in ORDER:
                if i in self.reboot_t or not self.sr.isAvailable(i, ADDR_FB, LEN_FB):
                    # a servo rebooting (~0.6 s) or one missed answer: its last reading for up to 2 s, so the
                    # controller does not stop the whole grasp ('feedback stopped', 30 Nov 14:30)
                    lv = self.last.get(i)
                    out.append(lv[1] if lv and now - lv[0] < 2.0 else None)
                    continue
                raw = s16(self.sr.getData(i, 126, 2))
                vel = s32(self.sr.getData(i, 128, 4))
                pos = s32(self.sr.getData(i, 132, 4))
                if i not in self.turn:                       # whole turns between the reading and the zero
                    self.turn[i] = round((pos - self.zero[i]) / TPR)
                    if self.turn[i]:
                        print(f"[DXL] ID {i}: encoder frame {self.turn[i]:+d} turn(s) from the calibration")
                rel = pos - self.zero[i] - TPR * self.turn[i]
                load = raw * self.nm_per_ma if i in FLEX else raw * 0.001 * self.rot_nm
                sgn = tick_to_ctrl(i, 1, self.flex) / (2 * math.pi / TPR)
                out.append(dict(pos=tick_to_ctrl(i, rel, self.flex), load=load * sgn,
                                vel=vel * 0.229 * 2 * math.pi / 60.0 * sgn))
                self.last[i] = (now, out[-1])
            return out if res == COMM_SUCCESS or any(x is not None for x in out) else None

    def _bridge(self):
        """U2D2 re-connecting: the servos HOLD their last goal by themselves, so up to 1.5 s the last readings
        are reported (the controller kept stopping the grasp on every short USB drop, 30 Nov 14:36);
        longer -> None -> the controller's own 'feedback stopped' safety stop"""
        now = time.monotonic()
        out = [self.last.get(i) for i in ORDER]
        if all(lv is not None and now - lv[0] < 1.5 for lv in out):
            return [lv[1] for lv in out]
        return None

    def lines(self, secs):
        """ESP32-style feedback lines, ~every 20-40 ms (57600 baud)"""
        t_end = time.monotonic() + secs
        t_hw = time.monotonic()
        while time.monotonic() < t_end:
            t0 = time.monotonic()
            if t0 - t_hw > 1.0:                              # hardware error check once a second
                t_hw = t0
                self.check_hw()
            f = self.read_fb()
            if f is not None:
                yield ",".join("ERR,ERR" if x is None else f"{x['pos']:.4f},{x['load']:.3f},{x['vel']:.3f}" for x in f)
            time.sleep(max(0.004, 0.02 - (time.monotonic() - t0)))   # a gap for send(): commands go out at once

    def latest(self, secs=0.5):
        import servo_fw as fw
        last = None
        for ln in self.lines(secs):
            f = fw.parse(ln)
            if f is not None:
                last = f
        return last

    def send(self, q):
        """6 target angles (rad, controller order) -> goal positions of all six servos at once"""
        with self.lock:
            if self.dead_until:
                return
            sw = GroupSyncWrite(self.port, self.pk, ADDR_GOAL_POS, 4)
            for i, rad in zip(ORDER, q):
                t = int(round(self.zero[i] + TPR * self.turn.get(i, 0) + ctrl_to_tick(i, rad, self.flex)))
                sw.addParam(i, list((t & 0xFFFFFFFF).to_bytes(4, "little")))
            try:
                sw.txPacket()
            except Exception as e:
                self._lost(e)
            finally:
                self.port.is_using = False


if __name__ == "__main__":
    if sys.argv[1:2] == ["sync"]:
        sync_poses()
    else:                                                # quick check: live feedback in controller units
        sync_poses()
        ln = DxlLink(args=sys.argv[1:])
        for _ in range(50):
            f = ln.read_fb()
            print("  ".join("ERR" if x is None else f"ID{k + 1} {math.degrees(x['pos']):+6.1f}d {x['load']:+.2f}Nm"
                            for k, x in enumerate(f or [])) or "no feedback", flush=True)
            time.sleep(0.1)
