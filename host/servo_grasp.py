#!/usr/bin/env python3
"""
servo_grasp.py  —  automatic grasp: every finger closes until ITS sensor touches, then holds a depth
====================================================================================================
No manual sliders. Each moving joint (the IDs that differ between the two TAUGHT poses, e.g.
ID 1-3) is one finger with its own tactile sensor and its own controller:

  CLOSE     the finger closes at --speed deg/s until its sensor reports contact
  SQUEEZE   its position is adjusted so that its depth_max_mm -> --depth-ref
            (too shallow -> close a bit, too deep -> open a bit). All fingers use the same
            reference, so the object ends up pressed evenly and centred by itself: a finger
            that touched first does not push harder while the others are still closing.
  MISS      closed pose reached without contact (nothing under that finger)
  slip on any sensor -> reference +20 % for all fingers (at most once per 1.5 s)

The commands are still angles (the lab ESP32 sketch only takes angles); the sensors decide them.

1) Teach the two poses once (servos hold where servo_gui.py left them):
     ./run.sh --script=servo_gui.py          drag to the OPEN pose, q
     ./run.sh --script=servo_grasp.py teach open
     ./run.sh --script=servo_gui.py          drag to the fully CLOSED pose (empty hand), q
     ./run.sh --script=servo_grasp.py teach closed          -> host/servo_grasp.json
   Mechanical max range per finger (no finger is ever commanded past it, 1 deg margin; also caps --advance):
     ./run.sh --script=servo_grasp.py limit closed -94.5 -78.5 -87.7      (ID1 ID2 ID3, measured with servo_gui)
     ./run.sh --script=servo_grasp.py limit open   -2.9 1.7 0.6
     or move there with servo_gui and:  teach limit  /  teach limit_open

   ONE terminal for everything (starts the sensors itself, stops them on q):
     ./run.sh --script=servo_grasp.py --sensor=triple
     ./run.sh --script=servo_grasp.py --sensor=triple --depth-ref=0.2 -- --usb=camera1 --usb2=camera2 --usb3=camera3 gpu
     (options after a lone -- go to the sensor program; sensor lines are prefixed [SENSOR])

2) Or the sensors separately, with UDP output (another terminal; no ROS needed):
     ./run.sh triple --usb=camera1 --usb2=camera2 --usb3=camera3 --udp

3) Grasp (window keys:  g grasp   a active   o open   h hold   t tare   q quit):
     g / a first TARE the sensors (their reading now = zero), so press them with nothing touching.
     a = ACTIVE: the fingers stay where they are; push a sensor and that finger gives way /
         follows so that its depth stays at --depth-ref (active compliance, per finger).
     ./run.sh --script=servo_grasp.py --depth-ref=0.2
     ./run.sh --script=servo_grasp.py --map=1:camera2,2:camera1,3:camera3   # which sensor is on which finger
     ./run.sh --script=servo_grasp.py --together          # old behaviour: all fingers as one (any contact)
     ./run.sh --script=servo_grasp.py --no-tactile        # fallback: contact = servo load (per finger)

Options:
  --map=ID:CAM,...   finger (servo ID) -> sensor. Default: the n-th moving ID -> the n-th camera
                     name in sorted order (ID1->camera1, ID2->camera2, ID3->camera3). Check it by
                     pressing one sensor by hand: the window shows which finger lights up.
  --depth-ref=MM     contact depth every finger holds (default 0.30 mm, above the tare value)
  --contact-depth=MM contact only when the depth is this much above the tare value (default 0.10)
  --contact-area=F   ... AND this fraction of the image more than at tare (default 0.02 = 2 %)
  --contact-frames=N ... for N sensor frames in a row (default 3). Filters phantom touches.
  --min-fps=F        warn when a sensor runs slower than this (default 10)
  --depth-max=MM     a finger deeper than this opens a bit (default 0.8 mm)
  --speed=DEG/S      closing speed per finger (default 8)
  BASE (default on; --no-base = off): the joints that are not fingers (or --base-ids=4,5,6) realign
                     the hand. Once >= 2 fingers hold steadily, each base joint is probed +--base-probe=1.5
                     deg and back to measure how it shifts the depth between the fingers; then the base
                     moves (<= --base-speed=1 deg/s, <= --base-max=6 deg from its pose) so the fingers
                     press evenly, while the fingers only keep the grip. Base load > --base-load=0.6 Nm
                     -> base goes back to its pose. 'o' also brings the base back.
                     OPTICAL FLOW: the base also drives each finger's gel shear (mean flow in the
                     contact, px) to zero = the object no longer pushes the fingers sideways.
                     --base-shear-w=0.01 mm per px (weight vs depth), --shear-dead=0.4 px,
                     --no-base-shear = depth only.
                     BASE TACTILE SERVO (default): continuous, linear in the tactile signals. After a
                     probe (+-1.5 deg per base joint) it knows d(tactile)/d(base); then every 50 ms the
                     base moves with a PID on dq = -(J'J+lam)^-1 J' e (--base-kp=1.5 --base-ki=0.5 --base-kd=0.15) with e = contact centre of touching fingers
                     (-> middle of the gel, --base-centre-w=0.05), their shear (-> 0), their depth
                     differences (-> equal) and, for fingers not touching yet, depth - ref (-> they
                     pull the object to them). J is refined online from every base move (Broyden).
                     --base-sweep = old trial-and-error search instead.
                     (old) SEARCH: when fewer than --need fingers (default: all) touch with their sensor and
                     the others are done closing, the base sweeps each joint both ways in
                     --search-step=1 deg steps (--search-speed=2 deg/s, --search-settle=0.6 s) up to
                     --base-max; more fingers touching -> kept at once; otherwise the position where
                     the sensors saw the most depth (getting closer) is kept if it clearly helped.
  --kp=20 --ki=3 --kd=0.3
                     PID per finger on ITS depth: closing speed [deg/s] = kp*e + ki*int(e) - kd*d(depth)/dt,
                     e = depth_ref - depth [mm]; output limited to --vmax (default 6 deg/s), anti-windup,
                     depth = median of the last 3 frames
  (default) COORDINATED grip once >= 2 fingers touch: the PID acts on the MEAN depth of the
                     touching fingers (same speed for all), plus a zero-sum balance term
                     --kbal=6 deg/s per mm (deeper finger opens a bit, shallower closes a bit).
                     A single touching finger holds still until another one touches.
  --independent      one PID per finger instead (opposing fingers can fight through the object)
  --slip-boost       raise the reference on a slip that lasts --slip-hold=0.6 s (off by default:
                     the slip detector still flickers); at most 2x the start reference
  --search=DEG/S     closing speed of the other fingers once one finger touches (default 3)
  --advance=10       deg: a finger whose sensor has felt nothing at its closed pose moves on FORWARD
                     this far (--advance-speed=3 deg/s) while its load < --advance-load=0.5 Nm
                     it PAUSES at that load and goes on once the load is --advance-hyst=0.12 lower
  CENTRE (default; --no-centre = off): ADAPTIVE - works with the fingers that touch (>= 2), and its
                     gain adapts x0.5..x3 to how far the object really moves per commanded degree.
                     Once the fingers touch, a zero-sum PID on the finger ANGLES
                     (--centre-kp=0.8 --centre-ki=0.15 --centre-kd=0.05, <= --centre-vmax=3 deg/s) moves the
                     object to the middle of the hand until ID1-3 have (almost) the same degree: starts at a
                     spread > 3x --centre-dead=1 deg, stops < 1.5x. A finger never closes deeper than
                     --depth-max or opens when about to lose contact; if the object does not move (fixed /
                     on the table) the depth balance takes over again. In contact, fingers may use --advance.
  --refine=hold      REFINE WHILE HOLDING (default --refine=grasp = everything during GRASP as before):
                     GRASP only secures the object - all pads touch, then a light common squeeze to
                     --refine-secure=0.6 x the reference, no balance and no centring (nothing pushes the object
                     while it is not held by all pads) -> HOLD. HOLD then refines in small reversible steps:
                       1 even: the finger that presses most opens a little (<= --refine-open=5 deg, one finger at
                         a time, the others hold) until the depths agree within --refine-tol=0.03 mm; if a holder
                         slips or loses contact the step is undone and that finger keeps its pose
                       2 ramp: all fingers together up to the full reference at --refine-ramp=0.12 mm/s
                     ID4-6 centre the contact on the pads the whole time. Terminal: [REFINE] lines
  LOAD-LIMITED FINGER (on by default, --no-loadlimit = off): a finger whose servo load stays >= --loadlimit=0.8 x
                     --grip-load for --loadlimit-wait=1 s while its gel stays shallow touches the object OFF its
                     pad (side / link / pad edge). It stops closing there ([LOAD-LIMIT]), the other pads carry
                     the grip, and it does not block HOLD. GUI / twin: OFF-PAD or LOAD-LIMIT on that finger
  DIGITAL TWIN (twin_view.py): --twin=side (default: next to the panel) | window | off. On top a 3-D view of the
                     hand with every gel's measured depth map ON its pad (keys [ ] rotate, - = tilt, v = 3-D hand
                     -> POINT CLOUD (all gels as 3-D surface points + the fitted object) -> 2-D; b = fitted object
                     on / off (it is drawn only in HOLD or when confident, smoothed);
                     --twin-yaw=-62 --twin-pitch=22 --twin-top=3d|cloud|2d); per finger its depth map and the gel in 3-D.
                     The gel maps come from the sensor (tactile_ros --udp-grid=24, on by default; an older sensor
                     version -> a bump estimated from contact centre / area / depth, marked 'est.').
                     --twin-pad=swap,flipx,flipy: how the sensor image lies on the pad. --twin-width=640,
                     --twin-hz=15 (GUI redraw; the UDP stream is every loop). The complete hand state
                     (6 joints, per finger flexion / rotation / contact / depth / contact centre / area / shear /
                     twist / slip / load, wrist, refine) is one dict per loop: drawn as top view + one card per
                     finger, and sent as JSON with --twin-udp=HOST:PORT (schema in twin_view.py).
                     3-D MOUSE on the twin hand: left drag rotate, right drag / Ctrl+drag pan, wheel zoom
                     (towards the cursor), Shift+wheel tilt, double-click reset; keys [ ] - = v still work.
  OBJECT SHAPE + SIZE (object_shape.py): from touch alone, like grasping with the eyes closed. The finger angles
                     put every touching pad (contact point + normal) into one 3-D hand frame -> a sphere / cylinder
                     fit gives the centre and radius; each gel's depth map gives the patch shape (line = cylinder,
                     round = sphere, flat = box) and the local curvature radius (best for small objects: pens).
                     Both are fused and smoothed during the grasp -> "CYLINDER diam 10 mm (pen / marker)" in the
                     twin (drawn at its size and axis) and as [OBJECT] in the terminal at HOLD.
                     --hand-mm=PALM_R,FINGER_L (default 40,40: palm centre -> flexion axis, flexion axis -> pad
                     centre)  --pad-mm=W,H (gel 20,15). CALIBRATE: --known-mm=D, grasp a cylinder of diameter D,
                     key y in HOLD (repeat with a 2nd diameter) -> host/object_shape_calib.json.
  REAL HAND (hand_model.py, from DG6_V6.step): the twin and the shape estimate use the real finger linkage -
                     servo crank -> driver -> rocker -> adaptive / proximal link + parallel link (parallelogram: the
                     fingertip only TRANSLATES, pad always vertical facing the axis, rising while it closes), the
                     rotation joint about its bearing at 35 mm, the 25 x 32 mm gel. --cad-servo=ID1,ID2,ID3 = servo
                     readings when the fingers stand as in the CAD file (servo -> crank 1:1). Default: from the
                     taught MAX CLOSED limit = the 3 pads touching (crank +49 deg from the CAD pose); without a
                     limit the OPEN pose. --no-cad = the old schematic hand.
  CAMERA ON PAD (cam_orient.py, Bayesian): how each camera image lies on its pad (turned 90 deg? mirrored?) is
                     INFERRED from the grasps: 4 hypotheses per camera, the likelihood = how well ONE object axis
                     explains every whole contact patch (its direction must lie in the pad plane with the axis,
                     the axis tangent to the pad, the surface normals from the depth gradients perpendicular to it);
                     the posterior accumulates over grasps of elongated objects (pens, bars) - [ORIENT] lines.
                     Decided cameras get their gel maps turned into the pad frame for the twin, tilt and shape.
                     Saved in grasp_logs/cam_orient.json; --orient-reset starts over. (The 90 deg question is
                     answered by any pen in the circular grip; a mirror only by lines that run obliquely.)
                     twin_viewer.py shows / records / replays it anywhere, also from a grasp CSV log.
                     --twin-layout=90,210,330 (angle of ID1,2,3 around the palm), --twin-rot-sign=-1,-1,-1 --twin-rot-scale=1,1,1 (hand deg per servo deg)
  --mounted          the object is FIXED (wall / table mount): touching fingers wait at a light touch
                     (--mounted-touch=0.10 mm) until all pads touch, then squeeze together to the target
                     depth at any angle; no angle centring (only the depths are evened out); the squeeze
                     stops at --mounted-load=0.45 Nm; HOLD when every depth is within --mounted-tol=0.05 mm
                     of the target (or even at the load cap) for 1 s. Works with --ctrl=pid or modal
  WRIST TORSION (wrist_torsion.py; --no-wrist = off): feel the wrist turning against the held object - the
                     torque the grip transmits, its direction and rotational slip (NOT the wrist angle: a turn
                     the object follows freely loads no gel). Calibrate once per object (saved in
                     host/wrist_cal.json, per --object): grasp (HOLD), press w ->
                       1 keep still 4 s (frame noise + the gel's own wander -> the thresholds)
                       2 the hand squeezes +40 % and relaxes, 3 s (learned and removed)
                       3 TURN the wrist / object ~5 deg one way, back, the other way, back (w = done; + = first way)
                       4 optional: pull / push / lift WITHOUT turning (w = done / skip): never read as torsion
                     The first HOLD of every grasp sets the zero (z = zero now). Shown in the GUI, the status
                     line (WRIST +0.85px CW) and the CSV (wrist_*). The grip grows with the torsion
                     (--wrist-grip-k=0.25 per px above --wrist-dead=0.2 px; --no-wrist-grip = off) and by
                     +35 % on ROT-SLIP. --wrist-names=CW,CCW names the directions, --wrist-nmm-per-px=G gives N*mm
                     (fit G once against a force/torque sensor), --wrist-udp=HOST:PORT sends the state as JSON
                     every loop (for the arm), --wrist-cmd=PORT accepts {"cmd": "zero"|"cal"|"done"|"cancel"}
                     --wrist-drift=2 s: the zero follows the gel's own wander while no torsion is felt (0 = off);
                     at the onset of a torsion it goes back 0.6 s; while a torsion is held the zero leaks with
                     --wrist-hold=120 s (a held torsion fades ~15 % in 20 s; 0 = frozen)
  --ctrl=pid|modal   squeeze controller of the touching fingers (default pid = mean-depth PID + depth
                     balance + angle CENTRE above, which switch over by hysteresis).
                     modal: two modes that never fight -
                       grip (common mode): the mean-depth PID, same speed for all touching fingers,
                         tapered to 0 as the highest load goes from --load-ff=0.75 x --grip-load to it
                       position (differential mode): ONE zero-sum PID (--md-kp=1.0 --md-ki=0.18
                         --md-kd=0.05, <= --md-vmax=3 deg/s, --md-dead=0.5) on the blended error
                         (mean angle - own) + --md-wd=10 deg/mm x (mean depth - own)
                         + --md-wl=20 deg/Nm x (mean - own) of the load ABOVE --load-ff x --grip-load (a finger
                         near the guard gives way to the others); the angle weight fades to 0.2 when
                         the spread stops shrinking for 2 s (object fixed) and comes back on progress.
                       Saturation scales only the differential part. Terminal: [MODAL] lines.
  OPTIMAL GRIP (--optimal [--object=name]): once all fingers hold steadily, the grip (depth-ref) goes down
                     by --opt-step=6 % every --opt-dt=1 s until the FIRST slip sign (tactile slip lasting
                     0.2 s, ML slip / contact-loss prediction with --ml, or a lost contact). Optimal grip =
                     the depth the fingers had then x --opt-margin=1.3. The grip settles there and then
                     everything STOPS adjusting: mode HOLD (fingers, base, centring, ML all still; the hard
                     load stop stays on). --opt-keep = keep adapting instead (slip while holding -> +1 step).
                     While searching / settling the base and the centring hold still. Saved per object in grasp_logs/optimal_grip.json;
                     the next grasp of that object starts there and refines it. Status line 'OPT ...'.
  LOAD GRIP (default; --no-load-grip = off): the squeeze follows the WEIGHT / load on the object, no ML needed.
                     The load is felt as a STEP (load_estimator.py): a coherent shear step on >= 2 pads beyond the
                     gel's own learned noise (it wanders ~1 px over 10 s), latched and held while the object hangs,
                     released when the shear steps back. Shear the GRIP makes itself (more depth) is compensated
                     per pad, shear of the hand moving is ignored. Grip = --lg-sf=1.25 x rho x (load - 0.3 px);
                     rho (grip per px of load, start --lg-rho=0.15) is LEARNED from slips: a slip under load raises
                     the grip at once (+--tg-slip, again every 0.5 s while it keeps slipping) and raises rho, saved
                     per --object in grasp_logs/load_grip.json with the last load -> the next grasp of that object
                     grips for it before the lift (--no-lg-anticipate = off). Slipping with the grip at its limit
                     > 2 s -> "TOO HEAVY / SLIPPERY". Shown as LOAD x px = y g -> grip +z %, key n = zero now.
                     Grams (optional): grasp the unloaded object (HOLD), run with --weigh=200, lift / hang a known
                     200 g, press m once the load is latched; repeat (grasp_logs/weight_cal.json). CSV: load_px,
                     load_g, grip_floor. Not for a MOUNTED object: the mount carries its weight.
  TACTILE GRIP (default; --no-tactile-grip = off): the grip force follows what each gel FEELS:
                     shear growing beyond its value when the grasp settled (tangential load, e.g. lifting
                     or pulling) -> grip +--tg-shear-k=15 % per px above --tg-shear-dead=0.8 px; a finger
                     slipping -> +--tg-slip=25 % at once; <= --tg-max=1.6 x the base ref; back down slowly
                     when the load is gone. Contact near the pad EDGE is reported; the base weighs contact
                     centre (--base-centre-w=0.15) and shear (--base-shear-w=0.01), not only depth. Shear the hand makes
                     itself (closing, base moving) is ignored; a steady load slowly becomes normal (--tg-tau=10 s).
  INDUSTRIAL MOTION: every joint moves with a trapezoidal velocity profile (--accel=200 deg/s^2). Free
                     motion at --fast=45 deg/s: opening, and closing up to the PRE-GRASP angle = the median of
                     the last pad contacts of this --object (grasp_logs/contact_angles.json) - --pregrasp-margin
                     =8 deg, or --pregrasp-unknown=25 deg before the closed pose if nothing is learned yet;
                     from there --speed until the gel feels the object, then --pre-speed. SMOOTH: each finger
                     has its own velocity ramp (no stop-and-go); a finger lagging behind its command (> 4 deg)
                     is slowed smoothly instead of being stopped.
  ONE-FINGER RE-GRASP (default; --no-regrasp = off): never opens the whole hand. The worst finger opens
                     --regrasp-open=8 deg ALONE (the other two keep holding), its rotation joint (--rot-map=
                     1:4,2:5,3:6) turns --regrasp-rot=3 deg (+, -, +2x ...), the finger closes again. Triggers:
                     a finger presses OFF its gel pad, a contact at the very pad edge (|centre| > --regrasp-edge
                     =0.8), finger angles > --regrasp-spread=10 deg apart (the farthest finger) - each for
                     --regrasp-wait=2 s - or no HOLD --regrasp-after=10 s after the first contact. Better pose
                     (spread / contacts / edge) -> kept, else the rotation goes back. <= --regrasp-max=2 tries
                     per finger, --regrasp-total=4 per grasp. Notes [REGRASP].
                     SYNCED WITH THE BASE: the turn direction comes from that finger's OWN tactile sensing
                     and the base probe (contact at the edge -> toward the pad centre, off the pad -> toward
                     more depth); the rotation turns while the finger opens; pad-edge / timeout re-grasps
                     wait while the base servo still improves the contact; 2 s settle between tries.
                     SAFE (no drop): the two holders first grip +--regrasp-grip=25 % (--regrasp-prep=0.6 s),
                     never yield and are not centred while a finger is away (firm = touching with >= 70 % of
                     their depth before); the finger opens only until its gel AND link are free (load
                     < 0.2 Nm) + 2 deg (<= --regrasp-open=8). Only a finger whose two others touch. DROP GUARD: a holder loses contact,
                     its depth halves, it slips or its shear moves > --regrasp-drop-shear=2.5 px -> the finger
                     goes straight back at --fast, rotation back, no more re-grasps this grasp, and that
                     finger never re-grasps this --object again (grasp_logs/regrasp_unsafe.json; delete
                     the file to reset). --regrasp-ids=1,2 = only these fingers may re-grasp.
  BASE PER FINGER (default; --base-coupled = old MIMO): rotation joint rot_map[k] (ID4->ID1, ID5->ID2,
                     ID6->ID3) is driven ONLY by finger k's tactile error (its contact centre, shear, depth);
                     the probe / Broyden keep just these pairs.
  PRE-TOUCH: a closing finger whose gel shows >= --pre-depth=0.03 mm (2 frames, not yet a contact) slows to
                     --pre-speed=2 deg/s, so it does not hit the object at full speed (no load spike / false
                     off-pad warning). A contact is released only after 3 frames below half the contact depth.
  BASE vs ID4-6: a base step never spreads ID4-6 beyond --stop-spread-rot (only that part of the step is
                     removed). If the centring cannot make ID1-3 more symmetric, the depths are balanced
                     and ID4-6 are within their limit -> 'most symmetric grasp reachable' -> HOLD.
  LOAD-LIMITED GRIP: a touching finger hitting the load guard twice within 4 s while grasping -> the grip
                     (depth-ref) is set to the depth the fingers reach (>= 0.6 x the start ref): no push /
                     guard / push cycle. In HOLD a finger that hit the guard is held where it is.
  SENSING HOLD (default; --hold-frozen = old frozen HOLD): HOLD stops the SEARCH (angles, base, centring)
                     but keeps SENSING: the tactile grip may tighten the held fingers (shear / slip / edge
                     contact, <= --hold-speed=4 deg/s, load guard on) and relax them back to the held pose;
                     a held finger without contact for --hold-lost=0.5 s -> GRASP again (it closes again,
                     the others keep the grip). Edge contact adds --tg-edge-grip=10 % grip; all fingers on the
                     same pad edge -> a hint to place the object / hand differently.
  SENSOR REBASE (default; --no-rebase = off): when all fingers are back at the open pose the gels touch
                     nothing, so whatever they still show is the slowly recovering imprint of the last grasp
                     -> the sensor baseline is reset (UDP 'reset' to 127.0.0.1:9871 = key r in the sensor
                     window), and once more 3 s later. While grasping / holding the sensor is told to keep
                     its reference ('aref hold': no automatic re-reference, which took lightly held objects
                     into the reference); 'aref release' (previous state) once the fingers are open.
  SYMMETRIC STOP (default; --no-stop = off): all fingers touch AND ID1-3 within --stop-spread=3 deg of
                     each other AND ID4-6 within --stop-spread-rot=6 deg of each other -> STOP searching,
                     HOLD. No time limit. Status line 'SPREAD ID1-3 x/3 ID4-6 y/6'.
  LIVE ML (--ml=ml_data/models, models of grasp_train.py --save, run by --ml-python=~/mlenv/bin/python):
                     predicts every 0.1 s from the last 0.5 s (same features as grasp_to_ml.py):
                     contact soon (closing finger)  -> closes x--ml-slow=0.35 slower (gentle touch)
                     slip / contact loss soon       -> depth-ref x--ml-boost=1.15 (<= --ml-boost-max=1.5 x start)
                     overload soon (> --ml-thr-overload=0.7) -> depth-ref x0.9 (>= 0.7 x start)
                     3 s without a prediction -> back to the start ref. --ml-thr=0.5. --ml-show = no action.
                     Status line 'ML contact.. lose.. slip.. over..'; CSV columns ml_p_* and ml_action.
  YIELD (default; --no-yield = off): while a finger still seeks the object, the touching fingers keep
                     only a light depth (--yield-depth=0.6 x ref) on their own sensor, never push alone,
                     open when their load > --yield-load=0.35 Nm, and when the seeker is paused by its
                     load they push less than it so the object moves onto its pad (--excursion caps it)
  --overclose=DEG    a finger may close this far PAST the taught closed pose (default 0 = never:
                     the taught closed pose is the mechanical end; going past it can break a link)
  --together         one controller for all fingers (contact = any sensor, depth = deepest)
  --sensor=MODE      start the sensor program too (triple | dual | usb), same terminal; it ends
                     with this program. Its own options go after a lone "--".
  --udp=PORT         listen port (default 9870)
  --log-hz=H         terminal status lines per second (default 5): mode, then per finger
                     phase, act/sent/tgt deg, load L, depth d (* = contact), camera@fps;
                     phase / mode / message changes are printed immediately
  --load-stop=NM     HARD safety: any |load| > this for 0.15 s -> all fingers open --release-deg=5 and
                     sending stops (default 1.2 Nm, 0 = off)
  --grip-load=NM     a finger above this load never closes further and backs off at --backoff=4 deg/s
                     (default 0.8 Nm; normal sponge grasps were 0.2-0.6 Nm). Works without the sensors.
  --no-tactile       contact from each finger's servo load instead of the sensors
  --contact-load=NM  load that counts as contact with --no-tactile (default 0.6)
  --no-log           do not write host/grasp_logs/grasp_<time>.csv (default: log every loop pass)
  --object=NAME      object name written in every row and in episodes.csv (for ML datasets)
  ONE WINDOW (default with --sensor=triple / dual): the sensor runs without its own windows and its camera
                     panel (speckle | flow | depth) is shown on the right of this window; sensor keys work here:
                     r baseline reset, d ROI, a arrows, x detail, f depth refine, s snapshot. --two-windows = old way
  --ros              ROS 2 topics of the whole hand (hand_ros.py): /dg6/joint_states, /dg6/state (JSON),
                     /dg6/object (JSON), /dg6/finger<N>/contact|depth_mm|load_nm|depth_grid  (--ros-ns, --ros-hz=20).
                     Source ROS 2 first. Per-camera sensor topics too: add 'ros' after the '--' 
  TOUCH MEMORY (object_library.py): key l = which object is in the hand (off / ball / cylinder / box / valve;
                     --teach=a,b,c for other names). Every grasp that reaches HOLD is remembered under it
                     (grasp_logs/object_library.json); every grasp is compared with what was taught -> in HOLD
                     'NAME (felt like it)'. Teach several objects in ONE run: l, grasp, release, ... l, next object
  GRIP TYPES in the GUI: a button row 'GRIP normal | parallel1 | ...' = every pose set found (servo_grasp.json
                     + servo_grasp_<name>.json with open + closed). Click one (or key p = next) while the hand
                     is open: its poses load and the hand moves to its open pose (rotations included); then g.
                     The learned pre-grasp angles are kept per object AND grip type.
  PARALLEL ALIGNMENT (grip types whose pads turn, default; --no-par-align = off): the two fingers whose
                     ID4-6 turned > 20 deg face the same way = the PAIR, the third = the LONE finger. The pair
                     is kept at the same closing angle (one flat face; optional per-finger offsets in the pose
                     file: "align": [0, 3, 0] = ID2 closes 3 deg further) AND the lone finger is centred to it
                     with the same angle centring / "most symmetric reachable" stop as the circular grip
                     (ID1-3 close along the circular poses in every grip type), the lone finger presses --par-ratio=1.6
                     x the depth of each pair finger (it carries the force of two; gel depth ~ force^2/3), the
                     mean depth stays the grip reference (targets 0.83 / 1.33 x ref).
  --poses=NAME       start with grip type NAME (a second pose set host/servo_grasp_NAME.json (own open / closed poses, e.g. a
                     PARALLEL grip; the mechanical limits are copied from servo_grasp.json). Works with
                     teach / limit / pose too:  servo_grasp.py teach open --poses=parallel, or type it in:
                     servo_grasp.py pose open -1.7 0 -0.6 58.4 -60.5 -0.9 --poses=parallel1  (ID1..ID6 deg). With a pose set (or
                     taught ID4-6 more than 10 deg apart, or --rel-spread) the symmetric stop does not ask
                     ID1-3 to end at equal angles, and ID4-6 spread is measured from the taught open pose.
  --deadband=0.02    mm: grip (mean depth) error below this -> no squeeze correction
  --deadband-bal=0.008  mm: finger-to-finger depth difference below this -> counted as balanced
  --kbal-i=4         deg/s per mm*s: slow integral on the balance, removes the last small offsets
  --excursion=4      deg: after contact the PID may move a finger at most this far from the touch point
  --stale=1.0        s: a finger stops when its sensor sends no new frame for this long
  (default) FRAME-DROP COMPENSATION: between / without camera frames the depth of a touching
                     finger is predicted from its own motion: d = last depth + k * (closing since that
                     frame); k [mm/deg] is learned online (--stiff0=0.02 first guess). The terminal marks
                     predicted values with ~. --no-predict = use the last frame as is
Keys for datasets:  1 = success, 0 = fail, 2 = slip/drop  (labels the current episode = last g / a)
  --port=/dev/ttyUSB0 --baud=460800

Safety (same as servo_gui.py): stops sending on ERR / lost feedback (0.5 s), sustained load
above --load-stop, a joint lagging its command by > 25 deg. A finger whose sensor stops
sending (0.5 s) holds where it is. Commands are clamped 2 deg inside the sketch limits.
"""
import collections
import glob
import json
import math
import os
import socket
import sys
import threading
import time

import cv2
import numpy as np

import servo_fw as fw
from servo_gui import Reader
from wrist_torsion import WristTorsion
import twin_view
from load_estimator import LoadEstimator, LoadGrip
from object_tilt import ObjectTilt
from contact_model import SurfaceClasses
from object_library import TouchLibrary
from object_shape import ObjectShape, Geom as ShapeGeom
from hand_model import HandModel, PALM_Z, PAD_W as CAD_PAD_W, PAD_H as CAD_PAD_H
from cam_orient import CamOrientBayes, to_pad as cam_to_pad

N = fw.N
LIM = np.array([l - 2 for l in fw.LIMIT_DEG], float)
TICK = 0.05
POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "servo_grasp.json")
WIN = "Grasp (g grasp, a active, o open, h hold, t tare, q quit)"


def opt(args, name, default, cast=float):
    for a in args:
        if a.startswith(f"--{name}="):
            return cast(a.split("=", 1)[1])
    return default


class Tactile(threading.Thread):
    """Latest JSON message per camera from the sensors (run_sensor_* --udp)."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.2)
        self.lock, self.last, self.events = threading.Lock(), {}, []
        self.srcs, self.warned = {}, {}

    def run(self):
        while True:
            try:
                m = json.loads(self.sock.recvfrom(65536)[0])
            except (socket.timeout, ValueError):
                continue
            m["rx"] = time.monotonic()
            # TWO SENSOR PROGRAMS sending the same camera (an old run still alive): their depths
            # alternate -> contact flickers. Only the NEWEST sender of each camera is used.
            src = m.get("src")
            if src is not None:
                seen = self.srcs.setdefault(m["cam"], {})
                if src not in seen:
                    seen[src] = m["rx"]
                    if len(seen) > 1 and not self.warned.get(m["cam"]):
                        self.warned[m["cam"]] = True
                        print(f"[WARN] {m['cam']}: data from TWO sensor programs (pid {sorted(seen)}) - an old run "
                              f"is still alive; using the newest. Stop the old one: pkill -f run_sensor_fast.py", flush=True)
                if src != max(seen, key=seen.get):
                    continue
            with self.lock:
                self.last[m["cam"]] = m
                self.events += [(m["cam"], e) for e in m.get("events", [])]

    def snapshot(self, max_age=0.5):
        """-> {cam: (contact, depth_mm)} for cameras heard within max_age, and new events."""
        now = time.monotonic()
        with self.lock:
            cur = {c: dict(contact=m.get("contact", 0) > 0.5, depth=float(m.get("depth_max_mm", 0.0)),
                           area=float(m.get("area_frac", 0.0)), fps=float(m.get("fps", 0.0)), rx=m["rx"], msg=m)
                   for c, m in self.last.items() if now - m["rx"] < max_age}
            ev, self.events = self.events, []
        return cur, ev

    def names(self):
        with self.lock:
            return sorted(self.last)


def load_poses():
    try:
        with open(POSES) as f:
            p = json.load(f)
        return p.get("open"), p.get("closed")
    except (OSError, ValueError):
        return None, None


def set_limit(which, vals):
    """servo_grasp.py limit closed|open v1 v2 v3 [v4 v5 v6]: store measured max angles (deg) by hand."""
    key = {"closed": "limit", "open": "limit_open"}[which]
    p = json.load(open(POSES)) if os.path.exists(POSES) else {}
    base = list(p.get(key) or p.get("closed" if which == "closed" else "open") or [0.0] * N)
    for i, v in enumerate(vals[:N]):
        base[i] = round(float(v), 2)
    p[key] = base
    tmp = POSES + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(p, fh, indent=1)
    os.replace(tmp, POSES)
    print(f"[LIMIT] {which} = " + "  ".join(f"ID{i + 1} {d:+.1f}" for i, d in enumerate(base)) + f"  -> {POSES}")


def teach(which, rd):
    f, _ = rd.get()
    if f is None or any(x is None for x in f):
        sys.exit("[TEACH] no complete feedback (ERR servo / no DC power?)")
    pose = [round(math.degrees(x["pos"]), 2) for x in f]
    out = [i + 1 for i in range(N) if abs(pose[i]) > fw.LIMIT_DEG[i]]
    if out:
        print(f"[TEACH] NOTE ID {out} is past the ESP32 sketch clamp (saved anyway)")
    p = {}
    if os.path.exists(POSES):
        try:
            p = json.load(open(POSES))
        except ValueError:
            pass
    p[which] = pose
    tmp = POSES + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(p, fh, indent=1)
    os.replace(tmp, POSES)
    print(f"[TEACH] {which} = " + "  ".join(f"ID{i + 1} {d:+.1f}" for i, d in enumerate(pose)))
    print(f"[TEACH] saved {POSES}")


PH_COL = {"open": (150, 150, 150), "close": (240, 180, 60), "squeeze": (90, 200, 90),
          "miss": (60, 190, 240), "hold": (200, 200, 200), "nodata": (60, 60, 230), "offpad": (60, 190, 240)}



_CUDA_OK = None


def gpu_resize(img, wh):
    """cv2.resize on the GPU (OpenCV CUDA) when this OpenCV has it, else on the CPU"""
    global _CUDA_OK
    if _CUDA_OK is None:
        try:
            _CUDA_OK = cv2.cuda.getCudaEnabledDeviceCount() > 0
        except (AttributeError, cv2.error):
            _CUDA_OK = False
        print(f"[GUI] image scaling on the {'GPU (OpenCV CUDA)' if _CUDA_OK else 'CPU (this OpenCV has no CUDA)'}",
              flush=True)
    if _CUDA_OK:
        try:
            g = cv2.cuda_GpuMat()
            g.upload(img)
            return cv2.cuda.resize(g, wh, interpolation=cv2.INTER_AREA if wh[0] < img.shape[1]
                                   else cv2.INTER_LINEAR).download()
        except cv2.error:
            _CUDA_OK = False
    return cv2.resize(img, wh, interpolation=cv2.INTER_AREA if wh[0] < img.shape[1] else cv2.INTER_LINEAR)

def draw(st, fingers):
    HB = 40                                                               # grip-type button row
    W, H = 900, (100 + HB + 78 * len(fingers) + 4 + 100 if st.get("gui_h") == 0       # compact: no empty band
                 else max(130 + HB + 78 * len(fingers) + 66 + 56, int(st.get("gui_h") or 0)))
    img = np.full((H, W, 3), (34, 28, 26), np.uint8)
    cv2.rectangle(img, (0, 0), (W, 78 + HB), (46, 40, 37), -1)            # header band

    def put(s, x, y, c=(220, 220, 220), sc=0.55, th=1):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)

    mcol = {"IDLE": (160, 160, 160), "GRASP": (90, 200, 90), "ACTIVE": (230, 120, 220), "OPEN": (240, 160, 80),
            "HOLD": (200, 200, 200), "STOPPED": (60, 60, 230)}[st["mode"]]
    put(st["mode"], 14, 36, mcol, 1.0, 2)
    put(f"ref {st['depth_ref']:.2f} mm   max {st['depth_max']:.2f} mm   max |load| {st['load']:.2f} Nm"
        + (f" (stop {st['load_stop']:.1f})" if st["load_stop"] > 0 else ""), 300, 34, (200, 200, 200), 0.5)
    put(st["msg"], 14, 66, (60, 190, 240))
    Li = st.get("loadinfo") or {}
    if Li.get("zeroed"):
        if Li.get("loaded"):
            lt = (f"LOAD {Li['px']:.2f} px" + (f" = {Li['g']:.0f} g" if Li.get("g") is not None else "")
                  + f"  -> grip +{100 * Li.get('need', 0.0):.0f} %")
        else:
            lt = "LOAD none" + ("  (step...)" if Li.get("building") else "")
        if Li.get("floor", 0.0) > 0.02:
            lt += f"  slip floor +{100 * Li['floor']:.0f} %"
        put(lt, W - 16 - int(8.2 * len(lt)), 18, (60, 190, 240) if Li.get("loaded") else (170, 170, 170), 0.45)
    # GRIP TYPE buttons (pose sets): click one (or key p) while the hand is open
    btns, bx = [], 14
    cv2.putText(img, "GRIP", (bx, 78 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    bx += 56
    open_ok = st["mode"] in ("IDLE", "OPEN", "STOPPED")
    for nm in st.get("psets") or [st.get("pset", "normal")]:
        lab = "circular" if nm == "normal" else nm
        tw = max(110, cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] + 24)
        on = nm == st.get("pset", "normal")
        busy = on and st.get("gs") is not None
        cv2.rectangle(img, (bx, 80), (bx + tw, 112), (40, 140, 200) if busy else ((60, 150, 60) if on else (70, 62, 58)), -1)
        cv2.rectangle(img, (bx, 80), (bx + tw, 112), (120, 220, 120) if on else (110, 100, 95), 2 if on else 1)
        cv2.putText(img, lab, (bx + 12, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255) if on else ((210, 210, 210) if open_ok else (120, 120, 120)), 2 if on else 1, cv2.LINE_AA)
        btns.append((bx, 80, bx + tw, 112, nm))
        bx += tw + 8
    cv2.putText(img, ("turning ..." if st.get("gs") is not None else "click / p (hand open)") if open_ok
                else "open the hand (o) to change", (bx + 6, 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1, cv2.LINE_AA)
    PR = st.get("par")
    if PR:
        cv2.putText(img, f"pair ID{PR['pair'][0]}+ID{PR['pair'][1]} aligned, lone ID{PR['lone']} x{PR['ratio']:.1f} depth",
                    (bx + 6, 88 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 200, 240), 1, cv2.LINE_AA)
    st["grip_btns"] = btns
    dmax = max(st["depth_max"], 1e-6)
    for k, fg in enumerate(fingers):
        y = 100 + HB + 78 * k
        cv2.rectangle(img, (0, y - 6), (4, y + 58), twin_view.FCOL[k % 3], -1)
        put(f"ID {fg['id']}", 14, y + 14, twin_view.FCOL[k % 3], 0.6, 2)
        if fg.get("twin_state"):
            put(fg["twin_state"].upper(), 110, y + 36, (60, 190, 240), 0.4)
        slow = fg["fresh"] and 0 < fg["fps"] < st["min_fps"]
        put((fg["cam"] or "-") + (f" {fg['fps']:.0f}fps" if fg["fresh"] else ""), 14, y + 36,
            (60, 60, 230) if slow else (170, 170, 170), 0.45)
        ph = fg["phase"]
        put(ph.upper(), 110, y + 14, PH_COL.get(ph, (200, 200, 200)), 0.5)
        # live servo position on the open -> closed line: green = actual, blue = sent, orange = target
        x0, x1, yb = 210, 560, y + 7
        o, c = fg["open_deg"], fg["closed_deg"]
        sx = lambda d: int(x0 + np.clip((d - o) / (c - o), -0.05, 1.3) / 1.3 * (x1 - x0))
        cv2.line(img, (x0, yb), (x1, yb), (80, 80, 80), 2)
        xc = sx(c)
        for xx in (x0, xc):
            cv2.line(img, (xx, yb - 7), (xx, yb + 7), (120, 120, 120), 1)
        put("open", x0 - 2, yb - 11, (120, 120, 120), 0.35)
        put("closed", xc - 20, yb - 11, (120, 120, 120), 0.35)
        put(f"PID v {fg['pid_v']:+.1f} deg/s", x0 + 260, y + 52, (230, 120, 220), 0.45)
        if fg["tgt_deg"] is not None:
            cv2.circle(img, (sx(fg["tgt_deg"]), yb), 8, (60, 160, 240), 2)
        if fg["cmd_deg"] is not None:
            cv2.circle(img, (sx(fg["cmd_deg"]), yb), 4, (230, 160, 60), -1)
        if fg["act"] is not None:
            cv2.circle(img, (sx(fg["act"]), yb), 6, (120, 220, 120), -1)
            lc = (90, 200, 90) if abs(fg["load"]) < 1.0 else (60, 190, 240) if abs(fg["load"]) < 2.0 else (60, 60, 230)
            txt = f"act {fg['act']:+6.1f}"
            if fg["cmd_deg"] is not None:
                txt += f"  sent {fg['cmd_deg']:+6.1f}  tgt {fg['tgt_deg']:+6.1f} deg"
            put(txt, x0, y + 32, (220, 220, 220), 0.45)
            put(f"load {fg['load']:+.2f} Nm", x0, y + 52, lc, 0.45)
            put(f"closed {100 * fg['u_act']:.0f} %", x0 + 150, y + 52, (170, 170, 170), 0.45)
        else:
            put("ERR / no feedback", x0, y + 32, (60, 60, 230), 0.45)
        # depth vs reference
        x0, x1 = 590, W - 20
        cv2.rectangle(img, (x0, y), (x1, y + 14), (70, 70, 70), 1)
        cv2.rectangle(img, (x0, y), (x0 + int((x1 - x0) * min(1, fg["depth"] / dmax)), y + 14),
                      (90, 200, 90) if fg["contact"] else (120, 120, 120), -1)
        xr = x0 + int((x1 - x0) * min(1, st["depth_ref"] / dmax))
        cv2.line(img, (xr, y - 4), (xr, y + 18), (60, 190, 240), 2)
        put(f"depth {fg['depth']:.2f} mm" + ("  CONTACT" if fg["contact"] else ""), x0, y + 34,
            (90, 200, 90) if fg["contact"] else (170, 170, 170), 0.45)
    # ---- history: gel depth and servo load of the last 30 s
    yw = H - 96
    y_top = 100 + HB + 78 * len(fingers) + 4
    Hh = list(st.get("hist") or [])
    if yw - 14 - y_top >= 80 and len(Hh) >= 2:
        t1 = Hh[-1][0]
        span_t = 30.0
        pw = (W - 28 - 16) // 2

        def plot(x0, title, idx, vmax, marks):
            y0, y1 = y_top + 16, yw - 16
            cv2.rectangle(img, (x0, y0), (x0 + pw, y1), (46, 40, 37), -1)
            put(title, x0 + 6, y0 - 4, (150, 150, 150), 0.4)
            for val, col, lab in marks:
                yy_ = int(y1 - (y1 - y0) * min(1.0, val / vmax))
                cv2.line(img, (x0, yy_), (x0 + pw, yy_), col, 1)
                put(lab, x0 + pw - 6 - 7 * len(lab), yy_ - 3, col, 0.35)
            for k in range(len(fingers)):
                pts = [(int(x0 + pw * (1.0 - (t1 - h[0]) / span_t)),
                        int(y1 - (y1 - y0) * float(np.clip(abs(h[idx][k]) / vmax, 0.0, 1.0))))
                       for h in Hh if t1 - h[0] <= span_t]
                if len(pts) >= 2:
                    cv2.polylines(img, [np.array(pts, np.int32)], False, twin_view.FCOL[k % 3], 1, cv2.LINE_AA)
            put("-30 s", x0 + 4, y1 + 12, (110, 110, 110), 0.35)
            put("now", x0 + pw - 26, y1 + 12, (110, 110, 110), 0.35)
        plot(14, "gel depth (mm)", 1, max(st["depth_max"], 1e-6),
             [(st["depth_ref"], (60, 190, 240), f"ref {st['depth_ref']:.2f}")])
        gl_ = st.get("grip_load") or 0.6
        plot(14 + pw + 16, "servo load (Nm)", 2, max(1.0, 1.25 * gl_), [(gl_, (70, 70, 235), f"guard {gl_:.2f}")])
    # WRIST torsion panel
    Wd = st.get("wrist") or {}
    if Wd:
        if Wd.get("cal_phase"):
            put(Wd["cal_msg"], 14, yw + 12, (60, 190, 240), 0.5)
            ph_t = {"rest": 4.0, "squeeze": 3.0, "turn": 12.0, "other": 10.0}.get(Wd["cal_phase"], 1.0)
            fr = min(1.0, Wd.get("cal_t", 0.0) / ph_t)
            cv2.rectangle(img, (14, yw + 20), (14 + int(560 * fr), yw + 26), (60, 190, 240), -1)
        elif not Wd.get("cal"):
            put("WRIST  not calibrated: grasp (HOLD), then w", 14, yw + 12, (150, 150, 150), 0.45)
        else:
            x0, x1 = 120, 560
            xm = (x0 + x1) // 2
            put("WRIST", 14, yw + 12, (235, 235, 235), 0.55)
            cv2.rectangle(img, (x0, yw), (x1, yw + 14), (70, 70, 70), 1)
            cv2.line(img, (xm, yw - 3), (xm, yw + 17), (150, 150, 150), 1)
            if Wd.get("valid"):
                full = max(2.0, abs(Wd["tau_px"]) * 1.2)
                xv = int(xm + np.clip(Wd["tau_px"] / full, -1, 1) * (xm - x0))
                col = ((60, 60, 230) if Wd["rot_slip"] else (60, 190, 240) if Wd["active"] and not Wd["pure"]
                       else (90, 200, 90) if Wd["active"] else (150, 150, 150))
                cv2.rectangle(img, (min(xm, xv), yw + 2), (max(xm, xv), yw + 12), col, -1)
                txt = (f"torsion {Wd['tau_px']:+.2f} px" + (f" = {Wd['tau_nmm']:+.0f} Nmm" if Wd["tau_nmm"] else "")
                       + (f"  {Wd['dir_name']}" if Wd["dir_name"] else "  (none)")
                       + f"  rate {Wd['rate']:+.2f} px/s"
                       + (f"  coh {Wd['coh']:.2f}" if Wd["coh"] is not None else "")
                       + ("  MIXED LOAD" if Wd["active"] and not Wd["pure"] else ""))
                if Wd["rot_slip"]:
                    put("ROT-SLIP", 14, yw + 30, (60, 60, 230), 0.5, 2)
                    txt = "OBJECT TURNS IN THE HAND  " + txt
                put(txt, 580 if not Wd["rot_slip"] else 120, yw + 12 if not Wd["rot_slip"] else yw + 30, col, 0.42)
            else:
                put(Wd.get("why") or "-", 580, yw + 12, (150, 150, 150), 0.42)
    # every servo, live
    yy = H - 40
    put("all:", 14, yy, (150, 150, 150), 0.45)
    for i, (a, l) in enumerate(st["servo"]):
        put(f"ID{i + 1} " + (f"{a:+6.1f}" if a is not None else "  ERR"), 60 + 138 * i, yy,
            (220, 220, 220) if a is not None else (60, 60, 230), 0.45)
    put("g grasp  a active  o open  h hold  p grip type  t tare  w wrist-cal  z wrist-zero  1/0/2 label  q quit"
        "   twin: mouse / [ ] - = rotate  v 2D/3D", 14, H - 14, (150, 150, 150), 0.4)
    return img


class GraspLog:
    """CSV for analysis / machine learning, one row per control-loop pass (~40 Hz):
    host/grasp_logs/grasp_YYYYmmdd_HHMMSS.csv  +  host/grasp_logs/episodes.csv (one row per grasp)

    Row = time, episode, label, object, mode, every servo (actual / load / sent), and per finger:
    controller state (phase, target, closed fraction, contact angle, PID e/P/I/D/v, at_limit)
    + the COMPLETE tactile feature vector of its sensor (s_contact, s_area_frac, s_cx, s_cy,
    s_depth_max_mm, s_volume, s_force, s_shear_x, s_shear_y, s_twist, s_slip_score, s_slip,
    s_E, s_dE, s_fps) with its age and a new_frame flag (1 = this row carries a new camera frame;
    use only those rows if you want one sample per sensor frame).
    Episode = one press of g / a (until the next one or quit); label it with keys 1 (success) /
    0 (fail) / 2 (slip/drop) while it runs or right after."""

    def __init__(self, fingers, obj=""):
        import csv
        from tactile_ros import LABELS
        self.labels, self.obj = LABELS, obj
        self.dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, time.strftime("grasp_%Y%m%d_%H%M%S.csv"))
        self.fh = open(self.path, "w", newline="")
        self.w = csv.writer(self.fh)
        cols = ["t_s", "unix_time", "episode", "label", "object", "mode", "sending", "depth_ref_mm", "max_load_Nm"]
        for i in range(1, N + 1):
            cols += [f"id{i}_act_deg", f"id{i}_load_Nm", f"id{i}_sent_deg"]
        for fg in fingers:
            p = f"f{fg['id']}_"
            cols += [p + c for c in ("cam", "phase", "target_deg", "closed_frac", "contact_deg",
                                     "depth_mm", "depth_filt_mm", "tare_depth_mm", "contact",
                                     "pid_e_mm", "pid_p", "pid_i", "pid_d", "pid_v_degps", "at_limit",
                                     "fresh", "new_frame", "sensor_age_s", "bal_degps", "grip_mean_depth_mm", "depth_hat_mm", "stiff_mm_per_deg", "predicted")]
            cols += [p + "s_" + k for k in LABELS]
        cols += ["ml_p_contact", "ml_p_lose", "ml_p_slip", "ml_p_overload", "ml_action"]
        self.wcols = ["valid", "active", "tau_px", "tau_nmm", "tau_z", "snr", "rate", "coh", "rot_slip", "n_cams",
                      "cal_phase"]
        cols += ["wrist_" + c for c in self.wcols]
        cols += ["load_px", "load_g", "grip_floor", "obj_tilt_deg", "obj_tilt_spread"]
        cols += ["obj_shape", "obj_d_mm", "obj_conf", "obj_p_class", "obj_kinds", "obj_r_fingers_mm", "obj_r_gels_mm", "obj_cues"]
        cols += ["message", "events"]
        self.cols = cols
        self.ml = {}                       # set by the live ML: probabilities + action of this row
        self.w.writerow(cols)
        self.t0, self.n, self.t_flush, self.last_msg = time.monotonic(), 0, 0.0, None
        self.ep = None                     # current episode dict
        self.n_ep = 0
        self.ep_path = os.path.join(self.dir, "episodes.csv")
        if not os.path.exists(self.ep_path):
            with open(self.ep_path, "w", newline="") as fh:
                csv.writer(fh).writerow(["file", "episode", "mode", "object", "label", "t_start_s", "t_end_s",
                                         "duration_s", "depth_ref_mm", "rows", "fingers_in_contact",
                                         "max_load_Nm", "events"])

    def start_episode(self, now, st):
        self.end_episode(now)
        self.n_ep += 1
        self.ep = dict(id=self.n_ep, mode=st["mode"], t0=now - self.t0, label="", rows=0, max_load=0.0,
                       contact=set(), events=0, ref=st["depth_ref"])

    def set_label(self, lab):
        if self.ep is not None:
            self.ep["label"] = lab

    def end_episode(self, now):
        import csv
        e, self.ep = self.ep, None
        if e is None:
            return
        t1 = now - self.t0
        with open(self.ep_path, "a", newline="") as fh:
            csv.writer(fh).writerow([os.path.basename(self.path), e["id"], e["mode"], self.obj, e["label"],
                                     f"{e['t0']:.3f}", f"{t1:.3f}", f"{t1 - e['t0']:.3f}", f"{e['ref']:.3f}",
                                     e["rows"], " ".join(str(i) for i in sorted(e["contact"])),
                                     f"{e['max_load']:.3f}", e["events"]])

    def row(self, now, st, fingers, cmd, sending, notes):
        ep = self.ep
        r = [f"{now - self.t0:.3f}", f"{time.time():.3f}", ep["id"] if ep else 0, ep["label"] if ep else "",
             self.obj, st["mode"], int(sending), f"{st['depth_ref']:.3f}", f"{st['load']:.3f}"]
        for i, (a, l) in enumerate(st["servo"]):
            r += ["" if a is None else f"{a:.2f}", f"{l:.3f}", "" if cmd is None else f"{cmd[i]:.2f}"]
        for fg in fingers:
            raw = fg.get("raw")
            new = raw is not None and raw["rx"] != fg["last_rx"]
            fg["last_rx"] = raw["rx"] if raw is not None else fg["last_rx"]
            r += [fg["cam"] or "", fg["phase"], "" if fg["tgt_deg"] is None else f"{fg['tgt_deg']:.2f}",
                  f"{fg['u_act']:.3f}", "" if fg["contact_deg"] is None else f"{fg['contact_deg']:.2f}",
                  f"{fg['depth']:.4f}", f"{fg['d_filt']:.4f}", f"{fg['d0']:.4f}", int(fg["contact"]),
                  f"{fg['pid_e']:.4f}", f"{fg['pid_p']:.3f}", f"{fg['pid_i']:.4f}", f"{fg['pid_dterm']:.3f}",
                  f"{fg['pid_v']:.3f}", int(fg["at_limit"]), int(fg["fresh"]), int(new),
                  "" if raw is None else f"{now - raw['rx']:.3f}", f"{fg.get('bal', 0.0):.3f}",
                  f"{fg.get('grip_mean', 0.0):.4f}", f"{fg['d_hat']:.4f}", f"{fg['k_est']:.4f}", int(fg["predicted"])]
            m = raw["msg"] if raw is not None else {}
            r += ["" if k not in m else f"{float(m[k]):.5g}" for k in self.labels]
            if ep is not None and fg["contact"]:
                ep["contact"].add(fg["id"])
        P = self.ml.get("p", {})
        r += ["" if k not in P else f"{P[k]:.3f}" for k in
              ("y_contact_soon", "y_lose_contact_soon", "y_slip_soon", "y_overload_soon")]
        r += [self.ml.get("action", "")]
        Wd = st.get("wrist") or {}
        for c in self.wcols:
            v_ = Wd.get(c, "")
            r.append(f"{v_:.4f}" if isinstance(v_, float) else int(v_) if isinstance(v_, bool) else
                     "" if v_ is None else v_)
        Li = st.get("loadinfo") or {}
        r += [f"{Li.get('px', 0.0):.3f}", "" if Li.get("g") is None else f"{Li['g']:.1f}", f"{Li.get('floor', 0.0):.3f}"]
        Ti = st.get("tiltinfo") or {}
        r += ["" if Ti.get("deg") is None else f"{Ti['deg']:.2f}", f"{Ti.get('spread', 0.0):.2f}" if Ti.get("valid") else ""]
        Sh = st.get("shapeinfo") or {}
        r += [Sh.get("shape", "") if Sh.get("valid") else "", Sh.get("d_mm", ""), Sh.get("conf", ""),
              " ".join(f"{k}:{v}" for k, v in (Sh.get("p_class") or {}).items()), " ".join(Sh.get("kinds") or []),
              "" if Sh.get("r_prop") is None else f"{Sh['r_prop']:.2f}", "" if Sh.get("r_gel") is None else f"{Sh['r_gel']:.2f}",
              "; ".join(f"{k_} {v_}" for k_, v_ in (Sh.get("cues") or {}).items())]
        msg = st["msg"] if st["msg"] != self.last_msg else ""
        self.last_msg = st["msg"]
        r += [msg, " | ".join(notes)]
        self.w.writerow(r)
        self.last_row = dict(zip(self.cols, r))
        self.n += 1
        if ep is not None:
            ep["rows"] += 1
            ep["max_load"] = max(ep["max_load"], st["load"])
            ep["events"] += len(notes)
        if now - self.t_flush > 1.0:
            self.fh.flush()
            self.t_flush = now

    def close(self):
        self.end_episode(time.monotonic())
        self.fh.close()


class MLProc:
    """grasp_ml_live.py in the ML Python (own numpy / scikit-learn), fed with the log rows."""

    def __init__(self, py, models):
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        import shutil
        py = py if os.path.exists(py) else (shutil.which(py) or py)
        if not os.path.exists(py):
            raise RuntimeError(f"ML python {py} not found (python3 -m venv ~/mlenv; ~/mlenv/bin/pip install "
                               f"numpy pandas scikit-learn joblib) or set --ml-python=")
        self.p = subprocess.Popen([py, "-u", os.path.join(here, "grasp_ml_live.py"), f"--models={models}"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.p_latest, self.t_latest, self.ready, self.err = {}, 0.0, None, None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "ready" in m:
                self.ready = m["ready"]
            elif "error" in m:
                self.err = m["error"]
            elif "p" in m:
                self.p_latest, self.t_latest = m["p"], time.monotonic()

    def send(self, t, row):
        if self.p.poll() is not None:
            return
        try:
            self.p.stdin.write(json.dumps(dict(t=t, row=row)) + "\n")
        except (BrokenPipeError, OSError):
            pass

    def latest(self, max_age=0.5):
        return self.p_latest if time.monotonic() - self.t_latest <= max_age else {}

    def stop(self):
        try:
            self.p.stdin.close()
            self.p.terminate()
        except Exception:
            pass


class SensorProc:
    """Starts the tactile sensor program as a child process (same terminal): its output is
    printed with a [SENSOR] prefix, and it is stopped when this program ends."""

    def __init__(self, sensor_args, port):
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, "-u", os.path.join(here, "run_sensor_fast.py")] + sensor_args + [f"--udp=127.0.0.1:{port}"]
        self.kill_old()
        print("[SENSOR] starting: " + " ".join(cmd[2:]))
        self.p = subprocess.Popen(cmd, cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._pump, daemon=True).start()

    @staticmethod
    def kill_old():
        """An old sensor program still running (a previous run not closed, another terminal) keeps
        the cameras / the command port and sends its own data -> stop it (with its camera workers)."""
        import signal
        import subprocess
        try:
            out = subprocess.run(["pgrep", "-f", "run_sensor_fast.py"], capture_output=True, text=True).stdout
            old = [int(x) for x in out.split() if int(x) != os.getpid()]
        except Exception:
            return
        if not old:
            return
        print(f"[SENSOR] an OLD sensor program is still running (pid {old}) -> stopping it first")
        for sig, wait in ((signal.SIGTERM, 2.5), (signal.SIGKILL, 1.0)):
            for pid in old:
                try:
                    pg = os.getpgid(pid)
                    if pg != os.getpgrp():
                        os.killpg(pg, sig)              # with its per-camera worker processes
                    else:
                        os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
            time.sleep(wait)
            old = [p for p in old if os.path.exists(f"/proc/{p}")]
            if not old:
                break

    def _pump(self):
        for ln in self.p.stdout:
            if not getattr(self, "stopping", False):            # no traceback spam while stopping
                print("[SENSOR] " + ln.rstrip(), flush=True)

    def alive(self):
        return self.p.poll() is None

    def stop(self):
        import signal
        if not self.alive():
            return
        self.stopping = True
        for sig, wait in ((signal.SIGTERM, 4.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(self.p.pid, sig)          # the whole group: per-camera worker processes too
            except ProcessLookupError:
                return
            try:
                self.p.wait(wait)
                break
            except Exception:
                continue
        print(f"[SENSOR] stopped (exit {self.p.returncode})")


def main():
    global POSES
    args = sys.argv[1:]
    BASE_POSES = POSES                                   # the normal pose set (grip type 'normal')
    pset = opt([a for a in args if a != "--"], "poses", "", str)
    if pset:                                             # a second pose set, e.g. PARALLEL gripping:
        base = POSES                                     # host/servo_grasp_<name>.json, own open / closed poses
        POSES = os.path.join(os.path.dirname(base), f"servo_grasp_{pset}.json")
        if not os.path.exists(POSES) and os.path.exists(base):
            try:                                         # the mechanical limits are the same hand: copy them
                b_ = json.load(open(base))
                json.dump({k: b_[k] for k in ("limit", "limit_open") if k in b_}, open(POSES, "w"), indent=1)
            except (OSError, ValueError):
                pass
        print(f"[POSES] pose set '{pset}': {POSES}")
    if args and args[0] == "pose":                       # type a pose in (no serial port needed)
        if len(args) < 2 + N or args[1] not in ("open", "closed"):
            sys.exit("usage: servo_grasp.py pose open|closed DEG_ID1 .. DEG_ID6 [--poses=NAME]")
        vals = [round(float(v), 2) for v in args[2:2 + N]]
        out = [i + 1 for i in range(N) if abs(vals[i]) > fw.LIMIT_DEG[i]]
        if out:
            print(f"[POSE] NOTE ID {out} is past the ESP32 sketch clamp +-{fw.LIMIT_DEG} (saved anyway)")
        p = json.load(open(POSES)) if os.path.exists(POSES) else {}
        p[args[1]] = vals
        for k_, lab in (("limit", "max closed"), ("limit_open", "max open")):
            lim_ = p.get(k_)
            if lim_:
                bad = [f"ID{i + 1} {vals[i]:+.1f} (max {lim_[i]:+.1f})" for i in range(min(N, len(lim_)))
                       if i < N // 2 and ((k_ == "limit" and vals[i] < lim_[i]) or (k_ == "limit_open" and vals[i] > lim_[i]))]
                if bad:
                    print(f"[POSE] WARNING past the {lab} limit, will be clamped: " + ", ".join(bad))
        tmp = POSES + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(p, fh, indent=1)
        os.replace(tmp, POSES)
        print(f"[POSE] {args[1]} = " + "  ".join(f"ID{i + 1} {d:+.1f}" for i, d in enumerate(vals)) + f"  -> {POSES}")
        return
    if args and args[0] == "limit":                      # no serial port needed
        if len(args) < 3 or args[1] not in ("closed", "open"):
            sys.exit("usage: servo_grasp.py limit closed|open DEG_ID1 DEG_ID2 DEG_ID3 ...")
        set_limit(args[1], args[2:])
        return
    # everything after a lone "--" goes to the sensor program
    sensor_args = []
    if "--" in args:
        i = args.index("--")
        args, sensor_args = args[:i], args[i + 1:]
    sensor_mode = opt(args, "sensor", None, str)       # triple | dual | usb | none
    notes = []

    t_prog = time.monotonic()

    def note(msg):
        """print (with the time since start) + keep for the 'events' column of the log."""
        print(f"[{time.monotonic() - t_prog:7.2f}s] {msg}")
        notes.append(msg)
    port = opt(args, "port", None, str) or fw.find_port()
    baud = opt(args, "baud", 460800, int)
    link = fw.Link(port, baud)
    note(f"[INFO] {port} @ {baud}")
    if not fw.wait_ready(link):
        sys.exit("[ERROR] no feedback within 6 s (DC power on? sketch at 460800?)")
    rd = Reader(link); rd.start()
    time.sleep(0.3)

    if args and args[0] == "teach":
        if len(args) < 2 or args[1] not in ("open", "closed", "limit", "limit_open"):
            sys.exit("usage: servo_grasp.py teach open|closed|limit|limit_open")
        teach(args[1], rd)
        return

    P_open, P_closed = load_poses()
    if P_open is None or P_closed is None:
        sys.exit(f"[ERROR] teach both poses first (missing in {POSES}):\n"
                 f"  ./run.sh --script=servo_grasp.py teach open\n  ./run.sh --script=servo_grasp.py teach closed")
    P_open, P_closed = np.array(P_open, float), np.array(P_closed, float)
    if POSES != BASE_POSES:                              # every grip type closes ID1-3 like the CIRCULAR
        try:                                             # (normal) grip: only ID4-6 come from the pose set
            b_ = json.load(open(BASE_POSES))
            P_open[:N // 2] = np.array(b_["open"], float)[:N // 2]
            P_closed[:N // 2] = np.array(b_["closed"], float)[:N // 2]
            print("[POSES] ID1-3 open / closed taken from the circular grip (servo_grasp.json)")
        except (OSError, ValueError, KeyError):
            print("[POSES] no circular grip poses in servo_grasp.json: ID1-3 from the pose set itself")
    try:
        P_limit = json.load(open(POSES)).get("limit")
    except (OSError, ValueError):
        P_limit = None
    P_limit = np.array(P_limit, float) if P_limit else None
    lim_margin = opt(args, "limit-margin", 1.0)
    span = P_closed - P_open
    moving = [j for j in range(N) if abs(span[j]) > 2.0]
    # GRIP TYPES (pose sets): normal = servo_grasp.json, every servo_grasp_<name>.json with open + closed
    # poses (e.g. parallel1..3). Chosen in the GUI (buttons / key p) while the hand is open.
    PSET = [opt(args, "poses", "", str) or "normal"]
    base_json = BASE_POSES

    sets_path = {}

    def pose_sets():
        out = {}
        for path in [base_json] + sorted(glob.glob(os.path.join(os.path.dirname(base_json), "servo_grasp_*.json"))):
            try:
                p_ = json.load(open(path))
            except (OSError, ValueError):
                continue
            if p_.get("open") and p_.get("closed"):
                nm = "normal" if path == base_json else os.path.basename(path)[len("servo_grasp_"):-5]
                out[nm] = (path, np.array(p_["open"], float), np.array(p_["closed"], float))
                sets_path[nm] = path
        # ID1-3 close along the CIRCULAR grip's (tuned) open / closed poses in every grip type, as before;
        # only a finger that a grip type PARKS (its open == closed, e.g. PUSH ID1 / ID3, 2F ID2) keeps its own
        # angle and stays there
        if "normal" in out:
            _, Pn_o, Pn_c = out["normal"]
            for nm, (path, Po_, Pc_) in out.items():
                if nm == "normal":
                    continue
                for j_ in range(N // 2):
                    if abs(Pc_[j_] - Po_[j_]) > 2.0:     # a closing finger: the circular grip's poses
                        Po_[j_], Pc_[j_] = Pn_o[j_], Pn_c[j_]
        return out
    if not moving:
        sys.exit("[ERROR] open and closed poses are (almost) the same; teach them again")

    no_tact = "--no-tactile" in args
    together = "--together" in args
    speed, squeeze = opt(args, "speed", 14.0), opt(args, "squeeze", 5.0)
    contact_load = opt(args, "contact-load", 0.6)
    c_depth = opt(args, "contact-depth", 0.10)          # mm above the tare value
    c_area = opt(args, "contact-area", 0.02)            # fraction of the image above the tare value
    c_frames = int(opt(args, "contact-frames", 3))      # consecutive sensor messages
    # INDUSTRIAL MOTION: fast to a pre-grasp angle just before the object (learned per --object from the
    # last contacts, else --pregrasp-margin before the taught closed pose), then the normal approach
    # speed until the gel feels it; trapezoidal velocity (--accel) instead of a hard step
    fast = opt(args, "fast", 70.0)                      # deg/s: free motion (approach to pre-grasp, open)
    fast_ramp = opt(args, "fast-ramp", 30.0)            # deg before the pre-grasp angle where the approach slows
    fast_min = opt(args, "fast-min", 30.0)              # deg/s at the end of the fast approach
    ahead = opt(args, "ahead", 3.0)                     # deg: near the object a closing finger's target stays at
                                                         # most this far ahead of where the servo IS (speed cap)
    lag_slow = opt(args, "lag-slow", 4.0)               # deg: a servo lagging more than this slows the target
    fast_load = opt(args, "fast-load", 0.45)            # Nm: a finger in its fast approach that loads up (and
                                                         # rising) met the object EARLY -> slow at once
    accel = opt(args, "accel", 400.0)                   # deg/s^2: acceleration / braking of every joint
    pg_margin = opt(args, "pregrasp-margin", 8.0)       # deg before the learned contact angle
    pg_unknown = opt(args, "pregrasp-unknown", 25.0)    # deg before the closed pose if nothing is learned
    pre_depth = opt(args, "pre-depth", 0.03)            # mm: the gel starts to feel the object ...
    pre_speed = opt(args, "pre-speed", 4.0)             # ... -> that finger closes at this speed (deg/s)
    min_fps = opt(args, "min-fps", 10.0)
    kp, ki, kd = opt(args, "kp", 20.0), opt(args, "ki", 3.0), opt(args, "kd", 0.3)
    v_max = opt(args, "vmax", 6.0)                       # deg/s, PID output limit
    dead = opt(args, "deadband", 0.02)                   # mm: grip error below this -> no grip motion
    dead_bal = opt(args, "deadband-bal", 0.02)           # mm: finger-to-finger difference below this -> balanced (above the gel noise)
    kbi = opt(args, "kbal-i", 6.0)                       # deg/s per (mm*s): slow integral that removes what is left
    # CENTRE PID: once ALL fingers touch, a zero-sum PID on the finger ANGLES (ID1-3) moves the held
    # object to the middle of the hand until the finger degrees are (almost) equal: the finger that is
    # closed further opens, the others close by the same amount -> the grip itself does not change
    # MOUNTED OBJECT (--mounted): the object cannot move (fixed to a wall / table), so the fingers adapt
    # to it instead of centring it: touching fingers wait at a light touch until all pads touch, then all
    # squeeze together to the target depth at WHATEVER angle; the differential part only evens the depths;
    # the squeeze tapers to 0 at --mounted-load; HOLD = all pads touch and every depth within
    # --mounted-tol of the target (or even depths when the load cap stops the squeeze), for 1 s
    mounted = "--mounted" in args
    mt_touch = opt(args, "mounted-touch", 0.10)          # mm: light touch while the others still seek
    mt_tol = opt(args, "mounted-tol", 0.05)              # mm: depth band around the target for HOLD
    mt_load = opt(args, "mounted-load", 0.45)            # Nm: the common squeeze stops at this load
    use_ctr = "--no-centre" not in args and not mounted
    # LOAD-LIMITED FINGER (default on, --no-loadlimit = off): a finger that presses hard (servo load >=
    # --loadlimit x --grip-load for --loadlimit-wait s) while its gel stays shallow touches the object
    # OFF its pad (side / link / pad edge). Closing further only pushes the object away, so it stops
    # closing there; the grip is carried by the other pads and it does not block HOLD.
    ll_on = "--no-loadlimit" not in args
    ll_frac = opt(args, "loadlimit", 0.8)
    ll_wait = opt(args, "loadlimit-wait", 1.0)
    # REFINE IN HOLD (--refine=hold; default --refine=grasp = everything during GRASP as before):
    #   GRASP only SECURES the object: all pads touch, light common squeeze to --refine-secure x the
    #     reference (no balance, no centring: nothing pushes the object while it is not held) -> HOLD
    #   HOLD then refines with the object held by all pads, in small reversible steps:
    #     1 even   one finger at a time may open (<= --refine-open deg) while the others hold; if a
    #              holder slips or loses contact the step is undone and that finger is left alone
    #     2 ramp   all fingers together up to the full reference (--refine-ramp mm/s, load-limited)
    #   the rotation joints ID4-6 centre the contact on the pads the whole time (they move the finger)
    refine = opt(args, "refine", "grasp", str)
    rf_hold = refine == "hold"
    rf_secure = opt(args, "refine-secure", 0.6)
    rf_open = opt(args, "refine-open", 5.0)
    rf_tol = opt(args, "refine-tol", 0.03)
    rf_ramp = opt(args, "refine-ramp", 0.12)
    ctr_kp = opt(args, "centre-kp", 0.8)                 # deg/s per deg of angle difference
    ctr_ki = opt(args, "centre-ki", 0.15)                # deg/s per deg*s
    ctr_kd = opt(args, "centre-kd", 0.05)                # s
    ctr_dead = opt(args, "centre-dead", 1.0)             # deg: angles closer than this to the mean -> centred
    ctr_vmax = opt(args, "centre-vmax", 3.0)             # deg/s: centring speed per finger
    # MODAL CONTROL (--ctrl=modal): the squeeze is split into two modes that never fight -
    #   grip (common mode): the mean-depth PID above, the SAME speed for every touching finger,
    #       slowed down as the highest finger load approaches --grip-load (load feed-forward)
    #   position (differential mode): ONE zero-sum PID on a blended error per finger
    #       e = (mean angle - own angle) + md_wd*(mean depth - own depth) + md_wl*(mean load - own load)
    #       -> moves the object to the middle and evens the pressure / load, total grip unchanged
    #   saturation scales the differential part only, so the common grip is never distorted
    ctrl_mode = opt(args, "ctrl", "pid", str)
    modal = ctrl_mode == "modal"
    md_kp = opt(args, "md-kp", 1.0)                      # deg/s per deg-equivalent of error
    md_ki = opt(args, "md-ki", 0.18)
    md_kd = opt(args, "md-kd", 0.05)
    md_vmax = opt(args, "md-vmax", 3.0)                  # deg/s: differential speed per finger
    md_dead = opt(args, "md-dead", 0.5)                  # deg-eq: smaller error -> centred
    md_wd = opt(args, "md-wd", 10.0)                     # deg per mm of depth difference
    md_wl = opt(args, "md-wl", 20.0)                     # deg per Nm of load ABOVE --load-ff x --grip-load
    load_ff = opt(args, "load-ff", 0.75)                 # x grip-load: common squeeze tapers to 0 from here
    excursion = opt(args, "excursion", 10.0)             # deg: PID may move a finger this far from where it touched
                                                         # (the force is limited by --grip-load / --load-stop)
    grip_load = opt(args, "grip-load", 0.8)              # Nm: a finger above this never closes further, it backs off
    backoff = opt(args, "backoff", 4.0)                  # deg/s: back-off speed of a finger above --grip-load
    release_deg = opt(args, "release-deg", 5.0)          # deg: all fingers open this much on a hard load stop
    # BASE (the joints that are not fingers, e.g. ID4-6) realigns the hand so the fingers press evenly
    use_base = "--no-base" not in args
    base_probe_max = opt(args, "base-probe-max", 1.6)    # deg: largest probe (grown when a probe shows nothing)
    base_probe = opt(args, "base-probe", 0.8)            # deg: probe step per base joint (identification);
                                                         # halved automatically if a probe disturbs the grasp
    base_max = opt(args, "base-max", 6.0)                # deg: base never moves further than this from its pose
    base_speed = opt(args, "base-speed", 5.0)            # deg/s (servo)
    gs_speed = opt(args, "grip-turn-speed", 24.0)        # deg/s: rotation joints when the grip type changes
    par_ratio = opt(args, "par-ratio", 1.6)              # PARALLEL grip: lone finger depth / pair finger depth
    use_par = "--no-par-align" not in args
    gs_load = opt(args, "grip-turn-load", 0.45)          # Nm: a turning rotation joint stops above this (collision)
    base_gain = opt(args, "base-kp", opt(args, "base-gain", 1.5))   # PID on the base: P (1/s) ...
    base_ki = opt(args, "base-ki", 0.5)                  # ... I (1/s^2): pushes on until the tactile error is 0
    base_kd = opt(args, "base-kd", 0.15)                 # ... D (-): damps the push (filtered)
    probe_speed = opt(args, "probe-speed", 6.0)          # deg/s while probing
    probe_wait = opt(args, "probe-wait", 0.45)           # s at each probe position (sensor + filter lag ~0.3 s)
    start_wait = opt(args, "base-start", 0.6)            # s the fingers must stand still before the base starts
    base_patience = opt(args, "base-patience", 8.0)      # s without progress (new finger / rising depth) -> base stops
    base_load = opt(args, "base-load", 0.6)              # Nm: base joint above this -> base backs off to its pose
    base_min_eff = opt(args, "base-min-eff", 0.008)      # mm/deg: weaker base joints are not used
    need = None                                          # set below: fingers that must touch (default: all)
    search_step = opt(args, "search-step", 1.0)          # deg per base search step
    search_speed = opt(args, "search-speed", 4.0)        # deg/s of the base while searching
    search_settle = opt(args, "search-settle", 0.6)      # s to wait after each step
    # optical flow in the base alignment: tangential gel shear (px, from the flow inside the contact)
    # means the object pushes the finger sideways -> the base also drives the shear to zero
    shear_w = 0.0 if "--no-base-shear" in args else opt(args, "base-shear-w", 0.01)   # mm-equivalent per px
    shear_dead = opt(args, "shear-dead", 0.4)            # px: shear below this counts as zero
    cen_w = 0.0 if "--no-base-centre" in args else opt(args, "base-centre-w", 0.15)  # mm-eq per unit of cx/cy
    sweep_mode = "--base-sweep" in args                  # old trial-and-error search instead of the servo
    stale = opt(args, "stale", 1.0)                      # s: frames missing longer than this -> that finger stops
    gap_hold = opt(args, "gap-hold", 3.0)                # s: a finger IN CONTACT keeps its contact and
                                                         # phase through a camera gap this long (it holds
                                                         # still); only longer gaps reset it
    k0 = opt(args, "stiff0", 0.02)                       # mm per deg: first guess of how fast depth grows when closing
    no_predict = "--no-predict" in args
    obj_name = opt(args, "object", "", str)
    slip_boost = "--slip-boost" in args
    slip_hold = opt(args, "slip-hold", 0.6)
    independent = "--independent" in args               # old: one PID per finger (fingers can fight)
    # depth filter for the CONTROL: median of the last N sensor frames. At 30 fps N = 5 (~170 ms) keeps the
    # same smoothing the 15 fps sensors had with N = 3; fewer frames let the gel noise shake the fingers
    d_med = int(opt(args, "depth-median", 5))
    kb = opt(args, "kbal", 10.0)                          # deg/s per mm: balance between the fingers
    search = opt(args, "search", 6.0)                    # deg/s, closing speed after the first contact
    over = opt(args, "overclose", 0.0)                   # deg a finger may close past the taught closed pose (0 = never)
    advance = opt(args, "advance", 10.0)                 # deg a finger may go on PAST the closed pose while its
                                                         # sensor still feels nothing (forward, toward the object)
    adv_speed = opt(args, "advance-speed", 6.0)          # deg/s while advancing
    adv_load = opt(args, "advance-load", 0.5)            # Nm: an advancing finger pauses at this load ...
    adv_hyst = opt(args, "advance-hyst", 0.12)           # ... and goes on once it is this much lower again
    yield_on = "--no-yield" not in args                  # touching fingers give way while another one still seeks
    yield_frac = opt(args, "yield-depth", 0.6)           # x depth-ref: depth a touching finger keeps while yielding
    sync_wait = opt(args, "sync-wait", 8.0)              # s: GRIP TOGETHER - the touching fingers stay light
                                                         # while a finger still has no pad contact, at most
                                                         # this long after the first contact
    yield_load = opt(args, "yield-load", 0.35)           # Nm: a yielding finger opens if its load is above this
    # ---- live ML (models from grasp_train.py --save, run in the ML Python as a child process) ----
    ml_dir = opt(args, "ml", None, str)
    ml_py = os.path.expanduser(opt(args, "ml-python", "~/mlenv/bin/python", str))
    ml_act = "--ml-show" not in args                     # --ml-show: only show / log the predictions
    ml_thr = opt(args, "ml-thr", 0.5)                    # probability that triggers an action
    ml_thr_over = opt(args, "ml-thr-overload", 0.7)
    ml_slow = opt(args, "ml-slow", 0.35)                 # closing speed factor when contact is predicted
    ml_boost = opt(args, "ml-boost", 1.15)               # depth-ref factor per predicted slip / contact loss
    ml_boost_max = opt(args, "ml-boost-max", 1.5)        # x the start depth-ref at most
    ml = None
    # ---- OPTIMAL GRIP search (--optimal): once all fingers hold the object, lower the grip step by step
    # until the first sign of slip (tactile slip lasting --opt-slip-hold s, ML slip / contact-loss
    # prediction, or a lost contact); optimal grip = that depth x --opt-margin, held from then on and
    # remembered per --object in grasp_logs/optimal_grip.json (next grasp of that object starts there)
    use_opt = "--optimal" in args
    opt_step = opt(args, "opt-step", 0.06)               # fraction of the start depth-ref per step
    opt_dt = opt(args, "opt-dt", 1.0)                    # s between steps (time for the grip PID to settle)
    opt_min = opt(args, "opt-min", 0.08)                 # mm: never lower than this
    opt_margin = opt(args, "opt-margin", 1.3)            # safety factor on the slip onset
    opt_settle = opt(args, "opt-settle", 1.5)            # s of stable 3/3 contact before the search starts
    opt_slip_hold = opt(args, "opt-slip-hold", 0.2)      # s a tactile slip must last to count
    opt_keep = "--opt-keep" in args
    # SYMMETRIC STOP: all fingers touch AND the finger joints ID1-3 are (almost) the same angle AND the
    # rotation joints ID4-6 are (almost) the same angle -> the grasp is done: HOLD, no more searching
    # TACTILE GRIP (default; --no-tactile-grip = off): the grip force follows what the gel FEELS, not a
    # fixed depth: tangential load (shear grows vs. the shear when the grasp settled) -> grip harder
    # (friction cone); slip -> grip harder at once; contact at the pad EDGE -> reported, and the base
    # weighs the contact centre; nothing felt for a while -> back to the base ref
    use_tg = "--no-tactile-grip" not in args
    tg_k = opt(args, "tg-shear-k", 0.15)                 # grip + 15 % per px of extra shear ...
    tg_dead = opt(args, "tg-shear-dead", 0.8)            # ... beyond this many px (noise)
    tg_slip = opt(args, "tg-slip", 0.25)                 # grip + 25 % while a finger slips
    tg_max = opt(args, "tg-max", 1.6)                    # x the base ref at most (load guard still on top)
    tg_up = opt(args, "tg-up", 0.4)                      # mm/s grip up (fast: slip is fast)
    tg_down = opt(args, "tg-down", 0.06)                 # mm/s grip down (slow)
    tg_edge = opt(args, "tg-edge", 0.6)                  # |contact centre| (-1..1) = near the pad edge
    # LOAD GRIP (default; --no-load-grip = old behaviour): the squeeze follows the WEIGHT / load on the object
    #   - feed-forward: shear beyond the settled grasp -> more grip at once (as before), but the shear
    #     reference now follows a steady load only slowly (--tg-tau=60 s instead of 10 s)
    #   - slip memory: when a pad slips the grip goes to (what it was + --tg-slip) and STAYS there as a floor
    #     while the load is on - no more "grip decays, slips, grips, decays" with a heavy object. The floor is
    #     released when the load is gone (shear back under --lg-release=0.5 x its value at the slip for 2 s,
    #     or 30 s without a slip when the slip came without a load change) and at OPEN
    #   - the load itself is shown: shear summed over the pads (px), in grams once calibrated
    #     (--weigh=GRAMS + key m, see the help), zero = the first HOLD of the grasp or key n
    use_lg = "--no-load-grip" not in args
    if mounted and (use_tg or use_lg) and not ("--load-grip" in args or "--tactile-grip" in args):
        # a MOUNTED object carries no weight on the gels: the shear they feel is the hand pressing on a fixed
        # object (log 17 Nov 17:15: shear 6-8 px read as a load -> grip +106 %, every finger held at
        # 0.44-0.52 Nm for 70 s). Load / tactile grip are off; --load-grip / --tactile-grip force them on.
        use_tg = use_lg = False
    lg_release = opt(args, "lg-release", 0.5)
    weigh_g = opt(args, "weigh", 0.0)
    WCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "weight_cal.json")
    try:
        with open(WCAL) as f_:
            wcal = json.load(f_)
    except (OSError, ValueError):
        wcal = dict(points=[], g_per_px=None)
    tg_tau = opt(args, "tg-tau", 60.0 if use_lg else 10.0)
    # WEIGHT-PROPORTIONAL GRIP (load_estimator.py): the load is measured as a STEP of the shear of all pads
    # (lift / hang on) - the gel's own slow wander and the shear the grip itself makes are not a load - and
    # latched while it is on; the grip asks for --lg-sf x rho x load, rho = grip per px of load (~1/friction),
    # learned from slips under load and saved per --object in grasp_logs/load_grip.json
    lg_sf = opt(args, "lg-sf", 1.25)                     # safety factor on the grip the load needs
    lg_rho0 = opt(args, "lg-rho", 0.15)                  # prior grip fraction per px of load
    lg_anti = "--no-lg-anticipate" not in args           # an object that was heavy last time: its grip is
                                                         # raised from the first HOLD on (before the lift)
    LGP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "load_grip.json")
    if wcal.get("points") and wcal.get("signal") != "step":
        note("[LOAD] the saved weight calibration was made with the old load signal -> calibrate again (key m); "
             "the old points are kept as points_old")
        wcal = dict(points=[], g_per_px=None, signal="step", points_old=wcal.get("points"))
    tg_edge_need = opt(args, "tg-edge-grip", 0.10)       # + grip for a contact at the pad edge                    # s: the shear reference follows slow / steady shear
    # ONE-FINGER RE-GRASP (default; --no-regrasp = off): the worst finger opens ALONE (the other two keep
    # the object), its rotation servo turns, it closes again. Triggers (while >= 2 fingers hold):
    #   a finger pressing OFF its gel pad / a contact at the very pad EDGE / finger angles far apart, each
    #   for --regrasp-wait s, or no optimal (HOLD) position --regrasp-after s after the first contact
    # REGRASP MODE: 'off' (default), 'loosen' = the finger NEVER leaves the object: it only relaxes to a
    # light touch (--regrasp-loosen x ref) while its rotation turns, then squeezes again;
    # 'open' = the old one-finger opening (can drop objects held mainly by that finger); 'off'
    rg_mode = "off" if "--no-regrasp" in args else opt(args, "regrasp", "off", str)   # default OFF
                                                         # (13 Nov: the hand grips better without it)
    use_rg = rg_mode in ("loosen", "open")
    rg_loosen = opt(args, "regrasp-loosen", 0.4)          # x depth_ref: light touch while it adjusts
    rg_open = opt(args, "regrasp-open", 8.0)             # deg the finger opens at most (stops 2 deg after
                                                         # its gel AND its link are free of the object)
    rg_ids = {int(x) for x in opt(args, "regrasp-ids", "", str).split(",") if x}   # only these may re-grasp
                                                         # (e.g. 1,2 when ID3 alone holds the other side)
    rg_grip = opt(args, "regrasp-grip", 0.25 if rg_mode == "open" else 0.0)   # holders' grip boost
                                                         # (open mode; squeezing harder can push round
                                                         # objects out, so not in loosen mode)
    rg_prep = opt(args, "regrasp-prep", 0.6 if rg_mode == "open" else 0.3)             # s the holders tighten before the finger opens
    rg_drop_sh = opt(args, "regrasp-drop-shear", 2.5)    # px shear change on a holder = the object starts to go
    rg_rot = opt(args, "regrasp-rot", 3.0)               # deg rotation per try (+1x, -1x, +2x ...)
    rg_max = int(opt(args, "regrasp-max", 2))            # tries per finger and grasp
    rg_total = int(opt(args, "regrasp-total", 4))        # tries per grasp
    rg_wait = opt(args, "regrasp-wait", 2.0)             # s a fault must last
    rg_after = opt(args, "regrasp-after", 10.0)          # s after the first contact without HOLD
    rg_spread = opt(args, "regrasp-spread", 10.0)        # deg: finger angles this far apart = extreme
    rg_edge = opt(args, "regrasp-edge", 0.8)             # |contact centre| (-1..1) = at the pad edge
    rg_rot_v = opt(args, "regrasp-rot-speed", 12.0)       # deg/s of the re-grasp rotation
    rot_map = {}                                         # finger ID -> its rotation servo ID
    for kv in opt(args, "rot-map", "1:4,2:5,3:6", str).split(","):
        if ":" in kv:
            a_, b_ = kv.split(":")
            rot_map[int(a_)] = int(b_)
    # BASE PER FINGER (default): rotation joint rot_map[k] serves finger k ONLY - the base servo and the
    # re-grasp use the same pairing; --base-coupled = old MIMO (every base joint on every finger)
    base_coupled = "--base-coupled" in args
    hold_sense = "--hold-frozen" not in args             # HOLD keeps sensing (tactile grip, slip, contact)
    hold_v = opt(args, "hold-speed", 4.0)                # deg/s a holding finger may tighten
    hold_lost = opt(args, "hold-lost", 0.5)              # s without contact on a held finger -> grasp again
    steady_on = "--no-stop" not in args
    stop_spread = opt(args, "stop-spread", 3.0)          # deg: ID1-3 this close to each other ...
    # a pose set whose taught poses are NOT symmetric (e.g. --poses=parallel: the rotations turned so the
    # pads face each other) -> the spreads are measured from the taught poses (flexion from the closed pose,
    # rotation from the open pose; flexion angles need not be equal), not as absolute angles
    REL = [False]                                        # REL[0]: spreads relative (changes with the pose set)

    def rel_for(name, P_o):
        return "--rel-spread" in args or name != "normal" or float(np.ptp(P_o[N // 2:])) > 10.0
    REL[0] = rel_for(PSET[0], P_open)
    stop_spread_rot = opt(args, "stop-spread-rot", 6.0)  # deg: ... and ID4-6 this close -> STOP (HOLD)                      # keep adapting after the optimum (default: HOLD there)
    opt_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "optimal_grip.json")
    st = dict(slip_since={}, c_i=0.0, c_d=0.0, c_prev=None, c_t=None, c_v=0.0, c_e=0.0, mode="IDLE", msg="g = grasp", load=0.0, depth_ref=opt(args, "depth-ref", 0.30),
              depth_max=opt(args, "depth-max", 0.80), load_stop=opt(args, "load-stop", 1.2), t_slip=0.0,
              min_fps=opt(args, "min-fps", 10.0), servo=[(None, 0.0)] * N)
    ref0 = st["depth_ref"]
    if ml_dir:
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            cands = [os.path.expanduser(ml_dir)]
            if not os.path.isabs(cands[0]):                 # run.sh starts us inside host/: accept a path
                cands += [os.path.join(here, cands[0]),     # relative to host/ or to the repo root
                          os.path.join(os.path.dirname(here), cands[0]),
                          os.path.join(here, cands[0].split("host/", 1)[-1])]
            hit = [c for c in cands if glob.glob(os.path.join(c, "*.joblib"))]
            if not hit:
                sys.exit(f"[ML] no models (*.joblib) in any of: {', '.join(os.path.abspath(c) for c in cands)}\n"
                         f"     make them: cd host && ~/mlenv/bin/python grasp_train.py --data=ml_data --save")
            ml = MLProc(ml_py, os.path.abspath(hit[0]))
            note(f"[ML] models from {os.path.abspath(hit[0])}")
        except RuntimeError as e:
            sys.exit(f"[ML] {e}")
    tact = None if no_tact else Tactile(opt(args, "udp", 9870, int))
    sensor = None
    emb_sock, emb_img = None, [None]

    def _screen():
        v_ = opt(args, "screen", "", str)
        if v_:
            w_, h_ = v_.lower().split("x")
            return int(w_), int(h_)
        try:
            import subprocess
            out_ = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=2).stdout
            for ln_ in out_.splitlines():
                if "*" in ln_:
                    w_, h_ = ln_.split()[0].split("x")
                    return int(w_), int(h_.split("_")[0])
        except (OSError, ValueError, IndexError, Exception):   # noqa: BLE001
            pass
        return 1920, 1080
    screen_wh = _screen()
    # ONE-SCREEN LAYOUT (default with the embedded camera panel + side twin; --classic-layout = old)
    # the picture is composed at the WINDOW's own size (no scaling of a 1920x1080 image in every imshow)
    _def_cv = (f"{screen_wh[0]}x{screen_wh[1]}" if "--fullscreen" in args
               else f"{max(800, screen_wh[0] - 20)}x{max(600, screen_wh[1] - 90)}")
    cv_ = str(opt(args, "canvas", _def_cv, str)).lower().split("x")
    canvas_wh = (int(cv_[0]), int(cv_[1]))
    ctrl_w = opt(args, "panel-w", 600, int)              # px: the control panel, scaled down from 900
    cam_w = opt(args, "cam-w", 640, int)                 # px: the camera panel column
    emb_w = opt(args, "embed-w", 1400, int)
    gui_hz = opt(args, "gui-hz", 15.0, float)            # screen refresh (the control loop is not slowed by it)
    sub_hz = opt(args, "servo-hz", 0.0, float)           # servo commands between the 20 Hz control ticks (0 = off)
    loop_hz = opt(args, "loop-hz", 60.0, float)          # main loop pace (waitKey only for the time left)
    twin_proc = [None]
    emb_flag, emb_stop = [False], [False]               # px: width of the camera panel in the one window
    if tact:
        tact.start()
        if sensor_mode and sensor_mode != "none":
            # ONE WINDOW (default; --two-windows = the sensor's own window as before): the sensor runs without
            # windows and sends its camera panel here as a JPEG; it is shown on the right of this window
            if "--two-windows" not in args and sensor_mode in ("triple", "dual"):
                emb_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    emb_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
                except OSError:
                    pass
                emb_sock.bind(("127.0.0.1", 0))
                emb_sock.settimeout(0.5)

                def _emb_rx():
                    """CAMERA PANEL RECEIVER (own thread): drains the socket at once, so no chunk of a big frame
                    is lost while the main loop is busy (a lost chunk = a frame never complete = frozen panel,
                    seen after contact when the colourful flow / depth tiles make the JPEG bigger)"""
                    asm = {}
                    while not emb_stop[0]:
                        try:
                            d, _ = emb_sock.recvfrom(65535)
                        except socket.timeout:
                            continue
                        except OSError:
                            return
                        if d[:3] == b"EMB" and len(d) > 7:
                            fid, i, n = int.from_bytes(d[3:5], "big"), d[5], d[6]
                            if asm.get("id") != fid:
                                asm = {"id": fid}
                            asm[i] = d[7:]
                            if not all(j in asm for j in range(n)):
                                continue
                            buf = b"".join(asm[j] for j in range(n))
                            asm = {}
                        else:
                            buf = d
                        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                        if im is not None:
                            emb_img[0] = im
                            emb_flag[0] = True
                threading.Thread(target=_emb_rx, daemon=True).start()
                sensor_args = sensor_args + [f"--embed={emb_sock.getsockname()[1]}", f"--embed-w={emb_w}"]
            sensor = SensorProc([sensor_mode] + sensor_args, tact.sock.getsockname()[1])
    if sensor:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.moveWindow(WIN, 0 if emb_sock is not None else 980, 40)
        note(f"[INFO] listening for tactile data on UDP {tact.sock.getsockname()[1]} (sensor with --udp)")

    # finger = one moving joint; u = 0 (open) .. 1 (closed) along its own taught range
    user_map = {}
    for item in filter(None, opt(args, "map", "", str).split(",")):
        i, c = item.split(":")
        user_map[int(i)] = c
    fingers = [dict(id=j + 1, j=j, cam=user_map.get(j + 1), u=0.0, u_cmd=0.0, phase="open",
                    contact=False, depth=0.0, d0=0.0, a0=0.0, n_on=0, fps=0.0, raw=None,
                    open_deg=float(P_open[j]), closed_deg=float(P_closed[j]), act=None, load=0.0,
                    u_act=0.0, cmd_deg=None, tgt_deg=None, fresh=False,
                    pid_i=0.0, pid_d=0.0, pid_v=0.0, pid_t=None, pid_prev=None,
                    pid_e=0.0, pid_p=0.0, pid_dterm=0.0, dhist=[], d_filt=0.0, contact_deg=None,
                    d_hat=0.0, k_est=k0, x_frame=None, d_frame=0.0, x_prev=None, d_prev=None, predicted=False,
                    at_limit=False, new_frame=False, last_rx=None) for j in moving]
    def par_setup():
        """PARALLEL grip alignment: the two fingers whose pads were turned (ID4-6 > 20 deg away from the
        circular grip) face the same way -> a PAIR, the third is the LONE finger opposite them.
          pair    : the same closing angle (+ an optional per-finger 'align' offset in the pose file),
                    so the two pads make one flat face
          depth   : the lone finger presses par_ratio x the pair's depth (it carries the force of two;
                    gel depth ~ force^(2/3) -> 2^(2/3) = 1.6), so the object is not pushed into the pair
        None for the circular grip (or --no-par-align)."""
        st["par"] = None
        if not use_par:
            return
        try:
            b_ = json.load(open(BASE_POSES))
            rot0 = np.array(b_["open"], float)[N // 2:]
        except (OSError, ValueError, KeyError):
            rot0 = np.zeros(N - N // 2)
        rot = [k for k in range(N // 2) if abs(P_open[N // 2 + k] - rot0[k]) > 20.0]
        if len(rot) != 2:
            return
        ids = [fg["id"] for fg in fingers]
        pair = [ids[k] for k in rot if k < len(ids)]
        lone = [i for i in ids if i not in pair]
        if len(pair) != 2 or len(lone) != 1:
            return
        try:
            al = (json.load(open(sets_path.get(PSET[0], POSES))).get("align") or [0.0] * N)
        except (OSError, ValueError):
            al = [0.0] * N
        # the MEAN target stays the grip reference (same total squeeze as the circular grip):
        # pair 3/(2+r) x ref, lone 3r/(2+r) x ref  (r 1.6: 0.83 / 1.33)
        r_eff = max(1.0, par_ratio)
        if 3 * r_eff / (2 + r_eff) * st["depth_ref"] > 0.9 * st["depth_max"]:
            k_ = 0.9 * st["depth_max"] / max(st["depth_ref"], 1e-3)     # lone at most 0.9 x depth_max
            r_eff = max(1.0, 2 * k_ / max(3 - k_, 1e-3))
        w_p, w_l = 3.0 / (2 + r_eff), 3.0 * r_eff / (2 + r_eff)
        st["par"] = dict(pair=pair, lone=lone[0], w={i: (w_l if i == lone[0] else w_p) for i in ids},
                         align={i: float(al[i - 1]) if i - 1 < len(al) else 0.0 for i in ids}, ratio=r_eff)
        note(f"[PARALLEL] pair ID{pair[0]} + ID{pair[1]} (same angle"
             + (", align " + " ".join(f"ID{i} {st['par']['align'][i]:+.1f}" for i in pair) if any(
                 st['par']['align'][i] for i in pair) else "")
             + f"), lone ID{lone[0]} presses x{r_eff:.2f} the depth of each pair finger "
             f"(targets {w_p:.2f} / {w_l:.2f} x ref)")

    def finger_ranges(over=over, advance=advance, lim_margin=lim_margin):   # (values bound now: "over" is reused later)
        """per finger: open / closed angle, how far it may close (u_max, u_adv, taught limit)"""
        for fg in fingers:
            j = fg["j"]
            fg["open_deg"], fg["closed_deg"] = float(P_open[j]), float(P_closed[j])
            far = float(np.clip(P_closed[j] + np.sign(span[j]) * over, -LIM[j], LIM[j]))
            fg["u_max"] = max(1.0, (far - P_open[j]) / span[j])     # u > 1 = past the closed pose
            # a finger whose SENSOR has felt nothing yet may advance further (slowly, light load only)
            adv = float(np.clip(P_closed[j] + np.sign(span[j]) * advance, -LIM[j], LIM[j]))
            fg["u_adv"] = max(fg["u_max"], (adv - P_open[j]) / span[j])
            # taught mechanical LIMIT (teach limit): no finger is ever commanded past it (-1 deg margin)
            if P_limit is not None:
                lim_deg = float(P_limit[j]) - np.sign(span[j]) * lim_margin
                u_l = (lim_deg - P_open[j]) / span[j]
                fg["u_max"], fg["u_adv"] = min(fg["u_max"], u_l), min(fg["u_adv"], u_l)
                fg["limit_deg"] = lim_deg
            fg["u_lim"] = fg["u_max"]
            fg["adv_block"], fg["adv_noted"] = False, False
    finger_ranges()
    try:
        P_lopen = json.load(open(POSES)).get("limit_open")
    except (OSError, ValueError):
        P_lopen = None
    for fg in fingers:
        j = fg["j"]
        if P_limit is not None and (P_closed[j] - P_limit[j]) * np.sign(span[j]) > 0:
            note(f"[LIMIT] WARNING ID {fg['id']}: taught closed pose {P_closed[j]:+.1f} is past its max "
                 f"{P_limit[j]:+.1f} -> clamped; teach closed again")
        if P_lopen is not None and (P_open[j] - P_lopen[j]) * np.sign(span[j]) < 0:
            note(f"[LIMIT] WARNING ID {fg['id']}: taught open pose {P_open[j]:+.1f} is past its max open "
                 f"{P_lopen[j]:+.1f}; teach open again")
    if mounted:
        note(f"[MOUNTED] fixed object: touching fingers wait at {mt_touch:.2f} mm until all pads touch, then squeeze "
             f"together to the target at any angle (no angle centring), squeeze stops at {mt_load:.2f} Nm, "
             f"HOLD at target +-{mt_tol:.2f} mm"
             + ("" if (use_tg or use_lg) else "; load / tactile grip OFF (the mount carries the weight)"))
    if modal:
        note(f"[MODAL] grip = mean-depth PID (same speed for all, load feed-forward from "
             f"{load_ff * grip_load:.2f} Nm) | position = one zero-sum PID on angle + {md_wd:g} deg/mm depth "
             f"+ {md_wl:g} deg/Nm load above {load_ff * grip_load:.2f} Nm")
    if P_limit is not None:
        note("[LIMIT] max finger angles (taught, -%.0f deg margin): " % lim_margin
             + "  ".join(f"ID{fg['id']} {fg['limit_deg']:+.1f}" for fg in fingers)
             + "  -> advance up to " + "  ".join(f"ID{fg['id']} {P_open[fg['j']] + fg['u_adv'] * span[fg['j']]:+.1f}"
                                               for fg in fingers))

    def seeking(fg):
        """Still trying to reach the object: closing, advancing, or advancing paused by its load.
        A load-limited finger is NOT seeking: it has reached the object (off its pad) and stays there."""
        if fg.get("loadlim"):
            return False
        return fg["phase"] in ("close", "advance") or (fg["phase"] == "miss" and fg["u"] < fg["u_adv"] - 1e-6)

    def offpad_relax(g, rate, dt):
        """A finger that presses BESIDE its pad (load-limited, no pad contact) backs off slowly until it
        only rests lightly on the object (<= 0.4 x --grip-load), at most 6 deg from where it stopped -
        pressing harder with the side of the finger only loads the servo and pushes the object."""
        if g["act"] is None:
            return
        if g.get("u_ll") is None:
            g["u_ll"] = g["u"]
        if abs(g["load"]) > 0.4 * grip_load and g["u"] > g["u_ll"] - 6.0 * rate:
            g["u"] = max(g["u_ll"] - 6.0 * rate, g["u"] - 2.0 * rate * dt)

    def on_object(g):
        """Pressing on the object: with its pad, or (load-limited) with the finger beside the pad."""
        return (g["phase"] == "squeeze" and g["contact"]) or bool(g.get("loadlim"))

    def pid_reset(fg):
        fg["pid_i"], fg["pid_d"], fg["pid_v"], fg["pid_t"], fg["pid_prev"] = 0.0, 0.0, 0.0, None, None
        fg["pid_e"] = fg["pid_p"] = fg["pid_dterm"] = 0.0
        fg["dhist"], fg["at_limit"], fg["bal_i"] = [], False, 0.0

    def pid_step(fg):
        """PID on this finger's own (median-filtered) depth -> closing speed (deg/s, + = close).
        Runs once per NEW sensor frame; the speed is held until the next one, and drops to 0
        when the sensor goes quiet (--stale). Dead band, small integral, limited excursion."""
        r = fg["raw"]
        if r is None or time.monotonic() - r["rx"] > stale:
            fg["pid_v"] = 0.0
            return 0.0
        if r["rx"] == fg["pid_t"]:
            return fg["pid_v"]
        dt_s = (r["rx"] - fg["pid_t"]) if fg["pid_t"] is not None else 1.0 / 15
        dt_s = min(max(dt_s, 1e-3), 0.5)
        fg["pid_t"] = r["rx"]
        d = fg["d_hat"]                                        # filtered + drop-compensated depth
        ref = st["depth_ref"]
        e = (st["depth_max"] - d) * 3 if d > st["depth_max"] else ref - d      # mm
        if abs(e) < dead:
            e = 0.0
        if fg["pid_prev"] is not None:                        # derivative on the measurement, filtered
            fg["pid_d"] = 0.6 * fg["pid_d"] + 0.4 * (d - fg["pid_prev"]) / dt_s
        fg["pid_prev"] = d
        p_t, d_t = kp * e, -kd * fg["pid_d"]
        v_unsat = p_t + ki * fg["pid_i"] + d_t
        v = float(np.clip(v_unsat, -v_max, v_max))
        # limited excursion from the touch point: the depth does not always follow the finger
        # (object moves / gel creep) -> never wander off; hold at the limit instead
        fg["at_limit"] = False
        if fg["contact_deg"] is not None and fg["act"] is not None:
            moved = (fg["act"] - fg["contact_deg"]) * np.sign(span[fg["j"]])   # + = closed further
            if (moved >= excursion and v > 0) or (moved <= -excursion and v < 0):
                v, fg["at_limit"] = 0.0, True
        if e != 0.0 and v == v_unsat and not fg["at_limit"]:    # anti-windup
            fg["pid_i"] = float(np.clip(fg["pid_i"] + e * dt_s, -0.1, 0.1))
        if abs(v) < 0.2:
            v = 0.0
        fg["pid_e"], fg["pid_p"], fg["pid_dterm"], fg["pid_v"] = e, p_t, d_t, v
        return v


    def coordinate(now):
        """Grip controller for the fingers that touch (not one PID per finger, which made the
        opposing fingers push the object into each other):
          grip    = PID on the MEAN depth of the touching fingers -> same speed for all of them
          balance = kbal * (mean - own depth), sums to zero -> evens the fingers out without
                    changing the total squeeze
        One touching finger alone holds still (pushing alone only moves the object) while the
        others keep closing to it."""
        touch = [fg for fg in fingers if fg["phase"] == "squeeze" and fg["contact"] and fg["raw"] is not None
                 and now - fg["raw"]["rx"] <= stale]
        for fg in fingers:
            fg["bal"], fg["grip_mean"] = 0.0, 0.0
        if len(touch) < 2:
            st["c_v"], st["c_i"], st["c_prev"], st["c_t"], st["c_d"] = 0.0, 0.0, None, None, 0.0
            for fg in fingers:
                fg["ctr"] = 0.0                                  # no stale centring speed on a lone finger
            st["md"], st["md_settled"] = None, False
            return
        free = [fg for fg in touch if not fg.get("loadlim")] or touch     # load-limited pads carry no target
        PW = (st.get("par") or {}).get("w") or {}
        dn = {fg["id"]: fg["d_hat"] / PW.get(fg["id"], 1.0) for fg in free}   # parallel: lone finger / ratio
        dm = float(np.mean(list(dn.values())))
        dmax_ = max(fg["d_hat"] for fg in free)
        if True:                                                 # every tick: d_hat moves with the fingers
            dt_s = TICK
            st["c_t"] = now
            ref = st["depth_ref"] * (rf_secure if rf_hold else 1.0)   # --refine=hold: GRASP only secures
            e = (st["depth_max"] - dmax_) * 3 if dmax_ > st["depth_max"] else ref - dm
            if abs(e) < dead:
                e = 0.0
            if st["c_prev"] is not None:
                st["c_d"] = 0.6 * st["c_d"] + 0.4 * (dm - st["c_prev"]) / dt_s
            st["c_prev"] = dm
            v_unsat = kp * e + ki * st["c_i"] - kd * st["c_d"]
            v = float(np.clip(v_unsat, -v_max, v_max))
            if e != 0.0 and v == v_unsat:
                st["c_i"] = float(np.clip(st["c_i"] + e * dt_s, -0.1, 0.1))
            st["c_v"], st["c_e"] = (v if abs(v) >= 0.05 else 0.0), e
        if modal or mounted or rf_hold:
            Lmax = max(abs(g["load"]) for g in free)             # load feed-forward on the common grip
            Lcap = mt_load if mounted else grip_load
            L0 = load_ff * Lcap
            st["load_capped"] = Lmax >= 0.95 * Lcap
            if Lmax > L0 and st["c_v"] > 0:
                st["c_v"] *= max(0.0, (Lcap - Lmax) / max(1e-3, Lcap - L0))
        if rf_hold or len(free) < 2:
            # securing only (--refine=hold), or just one pad that is not load-limited: common grip, no
            # differential motion at all
            for fg in touch:
                fg["grip_mean"], fg["ctr"], fg["ctr_e"] = dm, 0.0, 0.0
            st["ctr_ok"], st["ctr_act"], st["ctr_stuck"], st["ctr_blk"] = None, False, False, False
            st["md"], st["md_settled"] = None, False
            return
        if modal and not st.get("par"):
            for fg in touch:
                fg["grip_mean"], fg["ctr"] = dm, 0.0
            modal_diff(free)
            return
        for fg in touch:
            fg["grip_mean"] = dm
        for fg in free:
            diff = (dm - dn[fg["id"]]) * PW.get(fg["id"], 1.0)  # > 0: shallower than its target -> close a bit
            if abs(diff) < dead_bal:
                diff = 0.0
            fg["bal_i"] = float(np.clip(fg.get("bal_i", 0.0) + diff * TICK, -0.05, 0.05))
            fg["bal"] = kb * diff + kbi * fg["bal_i"]
        _zero_sum(free)
        centre(free)            # every grip type: the same angle centring (parallel: + the pair's align offsets)

    def now_ctr():
        return time.monotonic()

    def centre(touch):
        """ADAPTIVE zero-sum PID on the angles (closing degrees) of the TOUCHING fingers (>= 2).
        Adaptive: every 0.5 s it compares how much the angle spread really shrank with how much the
        commanded centring motion should have shrunk it, and scales its own gain (x0.5 .. x3):
        the object moves less than commanded (soft gel, friction) -> push harder; it overshoots ->
        softer. The set of fingers it centres adapts to which ones touch."""
        for g in fingers:
            g["ctr"], g["ctr_e"], g["ctr_last"] = 0.0, 0.0, 0.0
        if (st.get("opt") or {}).get("phase") in ("search", "settle") or st.get("rg"):
            return                                       # optimal-grip search / a re-grasp: nothing else moves the object
        key = tuple(sorted(g["id"] for g in touch))
        if (not use_ctr or len(touch) < 2 or any(g["act"] is None for g in touch)
                or any(seeking(g) for g in fingers if g not in touch)    # a finger still on its way: wait
                or B["phase"] == "probe" or key != st.get("ctr_set")):
            for g in fingers:
                g["ctr_i"], g["ctr_prev"], g["ctr_d"] = 0.0, None, 0.0
            st["ctr_ok"] = None
            st["ctr_best"], st["ctr_stuck"], st["ctr_blk"] = None, False, False
            st["ctr_tblk"], st["ctr_tfree"] = None, None
            st["ctr_act"], st["ctr_win"] = False, None
            st["ctr_set"] = key if (use_ctr and len(touch) >= 2) else None
            st.setdefault("ctr_g", 1.0)
            return
        AL = (st.get("par") or {}).get("align") or {}
        c = {g["id"]: g["act"] * np.sign(span[g["j"]]) - AL.get(g["id"], 0.0) for g in touch}   # + = closed further
        cm = float(np.mean(list(c.values())))
        spread = max(c.values()) - min(c.values())
        # hysteresis: centre when the spread is > 3x --centre-dead, stop once < 1.5x; in between the
        # depth balance evens the pressure (both use the same differential finger motion)
        if spread > 3 * ctr_dead:
            st["ctr_act"] = True
        elif spread < 1.5 * ctr_dead:
            st["ctr_act"] = False
        if not st.get("ctr_act"):
            for g in fingers:
                g["ctr_i"], g["ctr_prev"], g["ctr_d"], g["ctr_e"] = 0.0, None, 0.0, 0.0
            st["ctr_best"], st["ctr_tblk"], st["ctr_tfree"], st["ctr_win"] = None, None, None, None
            if st.get("ctr_ok") is False:
                note("[CENTRE] finger angles " + " ".join(f"ID{g['id']} {g['act']:+.1f}" for g in touch)
                     + f" -> centred (spread {spread:.1f} deg)")
            st["ctr_ok"] = True
            return
        # ---- adaptation of the gain from the real effect of the last 0.5 s
        t = now_ctr()
        W = st.get("ctr_win")
        if W is None:
            st["ctr_win"] = dict(t=t, s=spread, cmd=0.0)
        else:
            W["cmd"] += sum(abs(g.get("ctr_last", 0.0)) for g in touch) * TICK
            if t - W["t"] >= 0.5:
                if W["cmd"] > 0.2:                               # commanded >= 0.2 deg of centring motion
                    eff = (W["s"] - spread) / W["cmd"]           # 1 = the spread shrank as commanded
                    g0 = st.get("ctr_g", 1.0)
                    if eff < 0.4:
                        st["ctr_g"] = min(3.0, g0 * 1.2)         # object lags (gel / friction): push harder
                    elif eff > 1.5 or spread > W["s"] + 0.3:
                        st["ctr_g"] = max(0.5, g0 * 0.8)         # overshoot / oscillation: softer
                    if abs(st["ctr_g"] - g0) > 1e-6 and t - st.get("t_ctrg", 0.0) > 3.0:
                        st["t_ctrg"] = t
                        note(f"[CENTRE] adaptive gain x{st['ctr_g']:.2f} (effect {eff:+.2f} of the commanded motion)")
                st["ctr_win"] = dict(t=t, s=spread, cmd=0.0)
        G = st.get("ctr_g", 1.0)
        for g in touch:
            e = cm - c[g["id"]]                                  # > 0: this finger is less closed -> close
            g["ctr_e"] = e
            if abs(e) < ctr_dead:
                e = 0.0
            if g.get("ctr_prev") is not None:
                g["ctr_d"] = 0.7 * g.get("ctr_d", 0.0) + 0.3 * (e - g["ctr_prev"]) / TICK
            g["ctr_prev"] = e
            if not g["at_limit"] and not g.get("guard"):
                g["ctr_i"] = float(np.clip(g.get("ctr_i", 0.0) + e * TICK, -10.0, 10.0))
            g["ctr"] = float(np.clip(G * (ctr_kp * e + ctr_ki * g["ctr_i"] + ctr_kd * g.get("ctr_d", 0.0)),
                                     -ctr_vmax, ctr_vmax))
        m = float(np.mean([g["ctr"] for g in touch]))
        for g in touch:
            g["ctr"] -= m                                        # zero-sum: moves the object, not the grip
        # SAFETY: a finger never closes while pressing deeper than --depth-max, never opens while about
        # to lose its contact. PROGRESS: the object must actually MOVE - if the angle spread does not get
        # smaller for 3 s (object fixed / resting on the table: the centring would only shift the
        # pressure between the fingers) the centring pauses until the contacts change
        lo, hi = max(0.11, 0.3 * st["depth_ref"]), st["depth_max"]
        blocked = [g["id"] for g in touch if (g["ctr"] > 0.05 and g["d_hat"] > hi) or (g["ctr"] < -0.05 and g["d_hat"] < lo)]
        if st.get("ctr_best") is None or spread < st["ctr_best"] - 0.3 or blocked:   # safety hold: not "stuck"
            st["ctr_best"], st["ctr_tbest"] = spread, t
        if blocked:                                              # blocked (also on and off) for > 4 s
            st["ctr_tblk"], st["ctr_tfree"] = st.get("ctr_tblk") or t, None
        elif st.get("ctr_tblk") is not None:
            st["ctr_tfree"] = st.get("ctr_tfree") or t
            if t - st["ctr_tfree"] > 1.5:
                st["ctr_tblk"] = None
        if (spread > 3 * ctr_dead and t - st["ctr_tbest"] > 3.0) or (st.get("ctr_tblk") is not None and t - st["ctr_tblk"] > 4.0):
            blocked = blocked or ["no progress"]
            st["ctr_stuck"] = True
        if blocked and not st.get("ctr_stuck"):
            # ADAPTIVE: only the blocked finger holds; the others go on in their (safe) direction, e.g. the
            # finger opposite closes a bit and pushes the object onto the shallow one, which then can move
            for g in touch:
                if g["id"] in blocked:
                    g["ctr"], g["ctr_i"] = 0.0, 0.95 * g.get("ctr_i", 0.0)
        if st.get("ctr_stuck"):
            for g in fingers:
                g["ctr"], g["ctr_i"] = 0.0, 0.95 * g.get("ctr_i", 0.0)
            if not st.get("ctr_blk") and t - st.get("t_ctrblk", 0.0) > 5.0:
                st["t_ctrblk"] = t
                note(f"[CENTRE] paused ({blocked}): spread {spread:.1f} deg; " + (
                     "the object does not move (fixed / on the table?)" if st.get("ctr_stuck")
                     else "a finger would press too deep / lose its contact") + (" -> depth balance instead" if st.get("ctr_stuck") else " -> that finger holds, the others go on"))
            st["ctr_blk"] = True
        for g in touch:
            g["ctr_last"] = g["ctr"]
        if not st.get("ctr_stuck"):                              # centring (or only paused for safety):
            if not blocked:
                st["ctr_blk"] = False
            for g in touch:
                g["bal"], g["bal_i"] = 0.0, 0.0                  # replaces the depth balance (both are the
                                                                 # same differential motion and would fight)
        if st.get("ctr_ok") is not False:
            note(f"[CENTRE] finger angles " + " ".join(f"ID{g['id']} {g['act']:+.1f}" for g in touch)
                 + f" (spread {spread:.1f} deg) -> moving the object to the middle")
        st["ctr_ok"] = False

    def modal_diff(touch):
        """--ctrl=modal, differential mode: ONE zero-sum PID that moves the object between the
        touching fingers. Error per finger (deg-equivalent, + = this finger should close relative to
        the others): w_a*(mean angle - own) + md_wd*(mean depth - own) + md_wl*(mean load - own).
        The angle weight w_a fades (1 -> 0.2) when the angle spread does not shrink for 3 s (object
        fixed / on the table) and comes back when it does, so depth and load balance take over
        smoothly instead of a hard switch. Saturation scales the whole differential vector, so the
        sum stays zero and the common grip speed is untouched."""
        for g in fingers:
            g["ctr"], g["ctr_e"] = 0.0, 0.0
        if ((st.get("opt") or {}).get("phase") in ("search", "settle") or st.get("rg")
                or B["phase"] == "probe" or any(g["act"] is None for g in touch)
                or any(seeking(g) for g in fingers if g not in touch)):
            st["md"] = None
            st["ctr_ok"], st["ctr_act"], st["ctr_stuck"], st["ctr_blk"] = None, False, False, False
            st["md_settled"] = False
            return
        t = time.monotonic()
        key = tuple(sorted(g["id"] for g in touch))
        M = st.get("md")
        if M is None or M["key"] != key:
            M = st["md"] = dict(key=key, i={}, prev={}, d={}, wa=1.0, best=None, tbest=t, tnote=0.0)
        c = {g["id"]: g["act"] * np.sign(span[g["j"]]) for g in touch}      # + = closed further
        cm = float(np.mean(list(c.values())))
        spread = max(c.values()) - min(c.values())
        if M["best"] is None or spread < M["best"] - 0.3:
            M["best"], M["tbest"] = spread, t
            M["wa"] = min(1.0, M["wa"] + 0.2)                     # progress: angle weight comes back
        elif t - M["tbest"] > 2.0 and spread > 2 * md_dead:
            M["wa"] = max(0.2, M["wa"] * 0.95)                    # no progress: let the balance lead
        dm = float(np.mean([g["d_hat"] for g in touch]))
        L0 = load_ff * (mt_load if mounted else grip_load)         # load term only near the guard
        Lx = {g["id"]: max(0.0, abs(g["load"]) - L0) for g in touch}
        Lm = float(np.mean(list(Lx.values())))
        wd = 0.0 if B["phase"] == "track" else md_wd                # the base does the depth balancing
        lo, hi = max(0.11, 0.3 * st["depth_ref"]), st["depth_max"]
        dv = {}
        for g in touch:
            k = g["id"]
            e = ((0.0 if mounted else M["wa"]) * (cm - c[k]) + wd * (dm - g["d_hat"]) + (0.0 if mounted else md_wl) * (Lm - Lx[k]))
            g["ctr_e"] = e
            if abs(e) < md_dead:
                e = 0.0
            if k in M["prev"]:
                M["d"][k] = 0.7 * M["d"].get(k, 0.0) + 0.3 * (e - M["prev"][k]) / TICK
            M["prev"][k] = e
            if not g["at_limit"] and not g.get("guard"):
                M["i"][k] = float(np.clip(M["i"].get(k, 0.0) + e * TICK, -10.0, 10.0))
            dv[k] = md_kp * e + md_ki * M["i"].get(k, 0.0) + md_kd * M["d"].get(k, 0.0)
        # SAFETY: no closing deeper than --depth-max, no opening below a light touch, not past the
        # excursion -> that finger takes no differential motion, the others share it (still zero-sum)
        free = []
        for g in touch:
            k = g["id"]
            moved = ((g["act"] - g["contact_deg"]) * np.sign(span[g["j"]])
                     if g["contact_deg"] is not None else 0.0)
            v_try = st["c_v"] + dv[k]
            if ((v_try > 0.05 and (g["d_hat"] > hi or moved >= excursion))
                    or (v_try < -0.05 and (g["d_hat"] < lo or moved <= -excursion))):
                dv[k] = 0.0
                M["i"][k] = 0.95 * M["i"].get(k, 0.0)
            else:
                free.append(k)
        if len(free) >= 2:
            m = float(np.mean([dv[k] for k in free]))
            for k in free:
                dv[k] -= m
        else:
            dv = {k: 0.0 for k in dv}
        # one scale for the whole vector: within --md-vmax and within --vmax together with the grip
        s, cv = 1.0, st["c_v"]
        for k, x in dv.items():
            if abs(x) > 1e-6:
                s = min(s, md_vmax / abs(x))
                room = (v_max - abs(cv)) if np.sign(x) == np.sign(cv) else (v_max + abs(cv))
                s = min(s, max(0.0, room) / abs(x))
        for g in touch:
            g["ctr"] = s * dv[g["id"]]
            g["ctr_last"] = g["ctr"]
        # same flags as the PID centring, for the shear reference, the HOLD logic and the status line:
        # moving = still centring; stuck = the angle weight has faded (the object does not move)
        st["ctr_act"] = spread > 2 * md_dead
        st["ctr_stuck"] = M["wa"] <= 0.25
        st["ctr_blk"] = False
        st["ctr_ok"] = not st["ctr_act"]
        # settled: the angle weight has faded and neither mode moves any more for 2 s -> the blended
        # equilibrium is the best pose for this object (lets the HOLD logic stop searching)
        quiet = st["ctr_stuck"] and abs(cv) < 0.3 and all(abs(g["ctr"]) < 0.25 for g in touch)
        M["tq"] = (M.get("tq") or t) if quiet else None
        st["md_settled"] = quiet and t - M["tq"] > 1.5
        if t - M["tnote"] > 2.0 and (spread > 2 * md_dead or any(abs(g["ctr"]) > 0.05 for g in touch)):
            M["tnote"] = t
            note("[MODAL] grip %+.2f deg/s | diff " % cv
                 + " ".join(f"ID{g['id']} {g['ctr']:+.2f}" for g in touch)
                 + f" | spread {spread:.1f} deg, w_angle {M['wa']:.2f}, loads "
                 + " ".join(f"{abs(g['load']):.2f}" for g in touch))

    def _zero_sum(touch):
        """Balance terms of the touching fingers sum to zero (they only even out, never squeeze)."""
        if touch:
            m = float(np.mean([g["bal"] for g in touch]))
            for g in touch:
                g["bal"] -= m

    def ml_step(now):
        """Use the live predictions (only in GRASP; --ml-show = log / show only, no action):
           contact predicted for a closing finger -> close slower (gentle touch)
           slip / contact loss predicted while holding -> depth-ref x --ml-boost (<= --ml-boost-max x start)
           overload predicted -> depth-ref x 0.9 (>= 0.7 x start); 3 s without a prediction -> back to start"""
        if ml.err and not st.get("ml_err_noted"):
            st["ml_err_noted"] = True; note(f"[ML] {ml.err} -> ML off")
        if ml.ready and not st.get("ml_ready_noted"):
            st["ml_ready_noted"] = True
            note(f"[ML] models ready: {', '.join(ml.ready)}" + ("" if ml_act else "  (--ml-show: no action)"))
        P = ml.latest() if st["mode"] == "GRASP" else {}
        st["ml_p"], st["ml_slow"] = P, False
        act = ""
        if P and ml_act:
            touching = any(g["phase"] == "squeeze" and g["contact"] for g in fingers)
            if P.get("y_contact_soon", 0.0) > ml_thr and any(g["phase"] == "close" for g in fingers):
                st["ml_slow"], act = True, "slow"
            ps = max(P.get("y_slip_soon", 0.0), P.get("y_lose_contact_soon", 0.0))
            if (ps > ml_thr and touching and now - st.get("t_mlb", 0.0) > 1.0
                    and st["depth_ref"] < ml_boost_max * ref0 - 1e-6):
                st["t_mlb"] = st["t_mlact"] = now
                st["depth_ref"] = min(ml_boost_max * ref0, st["depth_max"] * 0.9, st["depth_ref"] * ml_boost)
                act = "grip+"
                note(f"[ML] slip {P.get('y_slip_soon', 0):.2f} / contact loss {P.get('y_lose_contact_soon', 0):.2f} "
                     f"predicted -> grip harder, depth-ref {st['depth_ref']:.2f} mm")
            elif (touching and P.get("y_overload_soon", 0.0) > ml_thr_over and now - st.get("t_mlo", 0.0) > 1.0
                    and st["depth_ref"] > 0.7 * ref0 + 1e-6):
                st["t_mlo"] = st["t_mlact"] = now
                st["depth_ref"] = max(0.7 * ref0, st["depth_ref"] * 0.9)
                act = "grip-"
                note(f"[ML] overload {P['y_overload_soon']:.2f} predicted -> lighter, depth-ref {st['depth_ref']:.2f} mm")
        if st["mode"] != "GRASP" and st.get("t_mlact"):
            st["depth_ref"], st["t_mlact"] = st.get("ref_base", ref0), 0.0   # ML changes never carry over
        if (st["mode"] == "GRASP" and now - st.get("t_mlact", 0.0) > 3.0 and st.get("t_mlact")
                and abs(st["depth_ref"] - st.get("ref_base", ref0)) > 1e-4):
            base = st.get("ref_base", ref0)
            st["depth_ref"] += (base - st["depth_ref"]) * min(1.0, 0.5 * TICK)  # slowly back to the base ref
        if log:
            log.ml = dict(p=P, action=act)

    rs_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    no_rebase = "--no-rebase" in args

    def sensor_reset(why):
        """Baseline reset of the tactile sensors (= key r in the sensor window) via UDP 9871."""
        if no_rebase:
            return
        try:
            rs_sock.sendto(b"reset", ("127.0.0.1", 9871))
        except OSError:
            return
        for g in fingers:
            g["dhist"], g["d_filt"] = [], 0.0
        note(f"[TACTILE] {why} -> sensor baseline reset (the gel's leftover imprint is not a touch)")

    def aref_ctl(now):
        """While the fingers grasp / hold, the sensor must NOT take a new reference by itself
        (adaptive referencing): a light or edge contact that flickers 'released' would be taken
        into the reference and the depth of the held object would vanish. -> 'aref hold' while
        GRASP / HOLD / ACTIVE (re-sent every 3 s), 'aref release' once the fingers are open."""
        if no_rebase:
            return
        want = "aref hold" if st["mode"] in ("GRASP", "HOLD", "ACTIVE") else None
        if want and (st.get("aref") != want or now - st.get("t_aref", 0.0) > 3.0):
            try:
                rs_sock.sendto(want.encode(), ("127.0.0.1", 9871))
            except OSError:
                return
            if st.get("aref") != want:
                note("[TACTILE] grasping -> the sensor keeps its reference (no automatic re-reference)")
            st["aref"], st["t_aref"] = want, now

    def aref_release(why):
        if no_rebase or st.get("aref") != "aref hold":
            return
        try:
            rs_sock.sendto(b"aref release", ("127.0.0.1", 9871))
        except OSError:
            return
        st["aref"] = "aref release"

    def rebase_check(now):
        """With the fingers fully OPEN the gels touch nothing: whatever they still show is the imprint
        of the last grasp (the gel recovers slowly) -> reset the baseline, and once more 3 s later."""
        R = st.setdefault("rebase", {})
        if (st["mode"] not in ("OPEN", "IDLE") or any(g["u"] > 1e-3 for g in fingers)
                or any(g["act"] is None or abs(g["act"] - P_open[g["j"]]) > 3.0 for g in fingers)):
            R.clear()
            return
        if "t1" not in R:
            R["t1"] = now
            aref_release("fingers open")
            sensor_reset("fingers open")
        elif "t2" not in R and now - R["t1"] > 3.0:
            R["t2"] = now
            sensor_reset("fingers open 3 s (gel recovered further)")

    def wrist_obs():
        """Per finger: shear / twist of its newest frame, its controller contact and slip state."""
        obs = {}
        for g in fingers:
            r = g.get("raw")
            if r is None:
                obs[g["id"]] = None
                continue
            m = r.get("msg") or {}
            obs[g["id"]] = dict(sx=float(m.get("shear_x", 0.0)), sy=float(m.get("shear_y", 0.0)),
                                tw=float(m.get("twist", 0.0)), rx=r["rx"], cam=g["cam"],
                                d=float(m["depth_max_mm"]) if "depth_max_mm" in m else None,
                                contact=bool(g["contact"]) and float(m.get("contact", 1.0)) > 0.5,
                                slip=float(m.get("slip", 0.0)) > 0.5 or st["slip_since"].get(g["cam"]) is not None)
        return obs

    def wrist_cmd(c, now):
        """w / z keys and the --wrist-cmd port."""
        if wrist is None:
            return
        n_t = sum(1 for g in fingers if g["contact"])
        if c == "cal":
            if wrist.calib:
                return
            if st["mode"] != "HOLD" or n_t < 2:
                st["msg"] = "wrist calibration: grasp the object first (HOLD, >= 2 pads touching), then w"
                note("[WRIST] " + st["msg"])
                return
            wrist.start_cal(now, {g["id"]: g["cam"] for g in fingers})
        elif c == "done":
            if wrist.cal_phase() in ("turn", "other"):
                wrist.finish_turn()
            elif wrist.calib:
                wrist.cancel_cal("w pressed before the turning phase")
        elif c == "cancel":
            wrist.cancel_cal("cancel")
        elif c == "zero":
            if not wrist.zero(now, wrist_obs(), "key / command"):
                st["msg"] = ("wrist: calibrate first (w in HOLD)" if wrist.cal is None
                             else "wrist zero needs >= 2 pads touching")

    def wrist_step(now):
        """Every loop: torsion estimate, calibration squeeze pulse, auto zero in the first HOLD, UDP out."""
        if wrist is None:
            st["wrist"] = {}
            return
        if st["mode"] in ("IDLE", "OPEN", "STOPPED"):
            if wrist.calib:
                wrist.cancel_cal(f"mode {st['mode']}")
            if wrist.b is not None:
                wrist.unzero(f"mode {st['mode']}")
            st["wr_zeroed_ep"] = False
        if st["mode"] != "HOLD":
            st["t_hold_in"] = None
        elif st.get("t_hold_in") is None:
            st["t_hold_in"] = now
        # the FIRST HOLD of a grasp sets the zero (0.6 s after it settled); a later HOLD keeps it, so a
        # torque that is already on (re-grasp while turning) is not zeroed away
        refining = rf_hold and (st.get("rf") or {}).get("phase") not in (None, "done")
        if refining:
            st["t_hold_in"] = now                        # the zero waits until the refinement is done
        if (wrist.cal is not None and not wrist.calib and not st.get("wr_zeroed_ep")
                and st.get("t_hold_in") is not None and now - st["t_hold_in"] >= 0.6):
            if wrist.zero(now, wrist_obs(), "grasp settled in HOLD"):
                st["wr_zeroed_ep"] = True
        if wr_cmd is not None:
            try:
                while True:
                    m_ = json.loads(wr_cmd.recv(4096))
                    wrist_cmd(str(m_.get("cmd", "")), now)
            except (BlockingIOError, OSError, ValueError, AttributeError):
                pass
        W_ = wrist.update(now, wrist_obs())
        if wrist.calib and W_["cal_msg"] != st.get("wr_msg"):
            st["wr_msg"] = st["msg"] = W_["cal_msg"]
        elif not wrist.calib and st.get("wr_msg"):
            st["wr_msg"] = None
            st["msg"] = ("wrist calibrated: torsion live (z = zero again)" if wrist.cal is not None and wrist.b is not None
                         else "wrist calibration ended (see terminal)")
        st["wrist"] = W_
        if wr_udp is not None:
            def _j(v):
                if isinstance(v, (bool, np.bool_)):
                    return bool(v)
                if isinstance(v, (float, np.floating)):
                    return round(float(v), 4)
                if isinstance(v, np.integer):
                    return int(v)
                return v
            try:
                wr_sock.sendto(json.dumps(dict(t=time.time(), **{k: _j(v) for k, v in W_.items()})).encode(), wr_udp)
            except (OSError, TypeError, ValueError) as e_:
                if not st.get("wr_udp_err"):
                    st["wr_udp_err"] = True
                    note(f"[WRIST] udp send failed: {e_}")

    def tactile_grip(now):
        """Grip force from the tactile SENSING of each finger (shear, slip, contact position)."""
        T = st.setdefault("tg", dict(sh0={}, t_in={}, need=0.0, why=""))
        touch = [g for g in fingers if g["phase"] == "squeeze" and g["contact"]]
        holding = st["mode"] == "HOLD" and hold_sense
        if holding:
            touch = [g for g in fingers if g["contact"]]
        if (not use_tg or (st["mode"] != "GRASP" and not holding) or len(touch) < 2
                or (st["mode"] == "GRASP" and len(touch) < len(fingers)
                    and now - (st.get("t_first_touch") or now) < sync_wait)   # not all touch yet: a slip
                                                                          # here means "a finger missing"
                or (st.get("opt") or {}).get("phase") in ("search", "settle")):
            if st["mode"] not in ("GRASP", "HOLD"):
                T.update(sh0={}, t_in={}, need=0.0, why="", edge=set(), same_edge=set())
                if st.get("lgo") is not None:
                    st["lgo"].save()                      # what this grasp learned about the object
                st["lg"], st["le"], st["lgo"] = None, None, None
                st["loadinfo"] = {}
            return
        # shear the HAND makes itself (a finger still closing, base probing / moving, centring) is not a
        # load from outside: while the hand moves, the shear reference simply follows the shear
        # (the fingers' own grip motion does not count: that is the reaction to the load)
        q_now = np.array([B["off"][b] for b in base_ids]) if base_ids else np.zeros(1)
        n_t = sum(1 for g in fingers if g["contact"])
        if n_t != T.get("n_t"):
            T["n_t"], T["t_nchg"] = n_t, now                  # a finger just touched / let go
        moving = (any(seeking(g) for g in fingers) or B["phase"] == "probe"
                  or (T.get("q") is not None and np.abs(q_now - T["q"]).max() > 0.01)
                  or now - T.get("t_nchg", -1e9) < 2.0                       # the grasp settles
                  or (st["mode"] == "GRASP" and st.get("ctr_act") and not st.get("ctr_stuck")
                      and not st.get("ctr_blk")))                               # centring moves it
        T["q"] = q_now
        dt_ = min(0.2, max(0.0, now - T.get("t_prev", now)))     # real time since the last call
        T["t_prev"] = now
        a_ref = 1.0 if moving else min(1.0, dt_ / tg_tau)       # reference: snap / slow follow
        base = st.get("ref_base", ref0)
        need, why = 0.0, ""
        for g in fingers:
            if g not in touch:
                T["t_in"].pop(g["id"], None); T["sh0"].pop(g["id"], None)
                continue
            T["t_in"].setdefault(g["id"], now)
            sx, sy = g.get("sx_f", 0.0), g.get("sy_f", 0.0)
            if g["id"] not in T["sh0"]:
                if now - T["t_in"][g["id"]] >= 0.8:      # shear of the settled grasp = its reference
                    T["sh0"][g["id"]] = (sx, sy)
                continue
            x0, y0 = T["sh0"][g["id"]]
            dsh = math.hypot(sx - x0, sy - y0)
            slipping = st["slip_since"].get(g["cam"]) is not None
            if not slipping:                             # a steady load is held -> it becomes the reference
                T["sh0"][g["id"]] = (x0 + a_ref * (sx - x0), y0 + a_ref * (sy - y0))
            n_i = tg_k * max(0.0, dsh - tg_dead)
            w_i = f"ID{g['id']} shear +{dsh:.1f} px" if n_i > 0 else ""
            t_sl = st["slip_since"].get(g["cam"])
            if t_sl is not None and now - t_sl >= 0.1 and tg_slip > n_i:
                n_i, w_i = tg_slip, f"ID{g['id']} slips"
            if n_i > need:
                need, why = n_i, w_i
            r = math.hypot(g.get("cx_f", 0.0), g.get("cy_f", 0.0))
            if r > tg_edge and tg_edge_need > n_i and st["mode"] == "GRASP":   # edge contact = small area:
                n_i, w_i = tg_edge_need, f"ID{g['id']} edge contact"   # a bit more grip as a margin
                if n_i > need:
                    need, why = n_i, w_i
            if r > tg_edge and g["id"] not in T.setdefault("edge", set()):
                T["edge"].add(g["id"])                   # once per grasp
                note(f"[TACTILE] ID {g['id']} touches near its pad EDGE (centre {g.get('cx_f', 0):+.2f}, "
                     f"{g.get('cy_f', 0):+.2f}) -> the base works to move the contact to the pad centre")
        # all contacts on the SAME edge of their pads: the object sits off the pads' centre line -
        # the base cannot move it there (it barely changes the contact position): tell the user once
        cys = [g.get("cy_f", 0.0) for g in touch]
        cxs = [g.get("cx_f", 0.0) for g in touch]
        for ax, vals in (("cy", cys), ("cx", cxs)):
            if len(vals) == len(fingers) and (all(v < -tg_edge for v in vals) or all(v > tg_edge for v in vals)) \
                    and ax not in T.setdefault("same_edge", set()):
                T["same_edge"].add(ax)
                side = "top" if ax == "cy" and vals[0] < 0 else "bottom" if ax == "cy" else ("left" if vals[0] < 0 else "right")
                note(f"[TACTILE] ALL fingers touch the {side.upper()} edge of their pads (image {ax} mean "
                     f"{np.mean(vals):+.2f}): the object sits off the pads' centre -> place it / the hand so "
                     f"the contact moves toward the pad centre (the base cannot shift it that far)")
        # ---- LOAD GRIP: the load on the object (weight), the grip it needs, and the slip memory
        Lg = st.get("lg")
        if Lg is None:
            Lg = st["lg"] = dict(floor=0.0, in_slip=False, n_slip=0, t_slip=-1e9, t_low=None, was=False)
            st["le"] = LoadEstimator(log=note)
            st["lgo"] = LoadGrip(LGP, obj_name, rho0=lg_rho0, sf=lg_sf, w_dead=0.3, step=tg_slip, log=note)
            if st["lgo"].src != "prior":
                note(f"[LOAD-GRIP] '{obj_name or '_default'}': grip per load rho {st['lgo'].rho:.3f} / px "
                     f"({st['lgo'].src})" + (f", its load last time {st['lgo'].W_last:.2f} px -> that grip from "
                                              f"the first HOLD on (anticipation)" if lg_anti and st['lgo'].W_last > 0 else ""))
        E_, LGo = st["le"], st["lgo"]
        slip_now = any(st["slip_since"].get(g["cam"]) is not None and now - st["slip_since"][g["cam"]] >= 0.1
                       for g in touch)
        pads = {}
        for g in touch:
            m_ = (g.get("raw") or {}).get("msg") or {}
            if g["fresh"] and m_:
                pads[g["id"]] = (float(m_.get("shear_x", 0.0)), float(m_.get("shear_y", 0.0)),
                                 float(m_.get("depth_max_mm", g["depth"])))
        busy = rf_hold and (st.get("rf") or {}).get("phase") not in (None, "done")     # still refining
        n_ev = len(E_.events)
        le = E_.update(now, pads, hand_moving=bool(moving or busy), slipping=slip_now)
        for ev in E_.events[n_ev:]:
            gtxt = f" = {ev[2] * wcal['g_per_px']:.0f} g" if wcal.get("g_per_px") and ev[2] > 0 else ""
            if ev[1] == "load":
                note(f"[LOAD] the object is loaded: {ev[2]:.2f} px{gtxt} -> grip +{100 * LGo.need(ev[2]):.0f} % "
                     f"(rho {LGo.rho:.3f} / px)")
            elif ev[1] == "change":
                note(f"[LOAD] load changed: {ev[2]:.2f} px{gtxt} -> grip +{100 * LGo.need(ev[2]):.0f} %")
            else:
                note("[LOAD] load released (put down) -> the grip goes back down slowly")
        W = le["W"]
        if use_lg:
            # a slip that goes ON (> 0.5 s) counts again every 0.5 s: one raise was not enough
            again = slip_now and Lg["in_slip"] and now - Lg.get("t_slip_step", now) >= 0.5
            if (slip_now and not Lg["in_slip"]) or again:
                Lg["t_slip_step"] = now
                if le["loaded"]:
                    LGo.slip(W, T.get("need", 0.0))             # this object needs more grip per load
                new_floor = min(tg_max - 1.0, max(Lg["floor"], T.get("need", 0.0)) + (tg_slip if not again else 0.5 * tg_slip))
                if new_floor > Lg["floor"] + 1e-6:
                    Lg["floor"], Lg["n_slip"] = new_floor, Lg["n_slip"] + 1
                    note(f"[LOAD-GRIP] slip" + (f" under load ({W:.2f} px)" if le["loaded"] else "")
                         + f" -> the grip stays at +{100 * new_floor:.0f} % while the load is on")
                Lg["t_slip"] = now
            Lg["in_slip"] = slip_now
            released = Lg["was"] and not le["loaded"]
            Lg["was"] = le["loaded"]
            if not slip_now:
                Lg.pop("t_slip_step", None)
            if released:
                Lg["t_low"] = now
            if Lg["floor"] > 0 and not slip_now:
                gone = (Lg["t_low"] is not None and not le["loaded"]) or (not le["loaded"] and now - Lg["t_slip"] > 30.0)
                if gone:
                    Lg["floor"] = max(0.0, Lg["floor"] - 0.05 * dt_)
                    if Lg["floor"] == 0.0:
                        Lg["t_low"] = None
            if le["loaded"]:
                LGo.seen(W)
                Lg["anti_off"] = True                           # the real load rules from now on
            n_load = min(tg_max - 1.0, LGo.need(W)) if le["loaded"] else 0.0
            if n_load > need:
                need, why = n_load, f"load {W:.2f} px" + (f" = {W * wcal['g_per_px']:.0f} g" if wcal.get("g_per_px") else "")
            # ANTICIPATION: this object was this heavy last time -> grip for it before it is lifted
            if lg_anti and holding and not le["loaded"] and not Lg.get("anti_off") and LGo.W_last > 0:
                n_a = min(tg_max - 1.0, LGo.need(LGo.W_last))
                if n_a > need:
                    need, why = n_a, f"anticipating its load of last time ({LGo.W_last:.2f} px)"
            if Lg["floor"] > need:
                need, why = Lg["floor"], "load held (slip memory)"
        # cannot hold: still slipping under load with the grip at its limit (--tg-max or the load guard)
        at_lim = need >= tg_max - 1.0 - 0.02 or any(g.get("guard") or g.get("loadlim") for g in touch)
        Lg["t_cant"] = (Lg.get("t_cant") or now) if (slip_now and le["loaded"] and at_lim) else None
        if Lg["t_cant"] is not None and now - Lg["t_cant"] > 2.0 and not Lg.get("cant_noted"):
            Lg["cant_noted"] = True
            st["msg"] = "TOO HEAVY / SLIPPERY for this grasp: it slips with the grip at its limit"
            note(f"[LOAD-GRIP] it still SLIPS with the grip at its limit (load {W:.2f} px, grip +{100 * need:.0f} %, "
                 + ", ".join(f"ID{g['id']} {abs(g['load']):.2f} Nm" for g in touch)
                 + ") -> too heavy or too slippery for this grasp: put it down, grasp it lower / with more pad "
                 "area, or raise --grip-load / --tg-max if the object can take it")
        st["loadinfo"] = dict(px=W, live=le["W_live"], loaded=le["loaded"], building=le["building"],
                              g=(W * wcal["g_per_px"]) if wcal.get("g_per_px") else None,
                              floor=Lg["floor"], n_slip=Lg["n_slip"], zeroed=True, rho=LGo.rho,
                              need=(min(tg_max - 1.0, LGo.need(W)) if le["loaded"] else 0.0), sig=le["sig"])
        if st.get("rg") and rg_grip > need:
            need, why = rg_grip, f"ID{st['rg']['fg']['id']} re-grasps: the others hold tighter"
        Wd = st.get("wrist") or {}
        if wrist is not None and wrist.calib:
            # WRIST CALIBRATION: the grip is frozen except the squeeze pulse of phase 2 (+40 % for 1.5 s,
            # then back), which teaches the pattern a grip change makes
            C_ = wrist.calib
            need = (wrist.SQ_GAIN if C_["phase"] == "squeeze" and now - C_.get("t1", now) < wrist.SQ_UP_S else 0.0)
            why = "wrist calibration squeeze" if need else ""
        elif wr_grip and Wd.get("valid"):
            # torsion needs friction around the axis: normal force ~ torque -> grip grows with |torsion|
            n_w = wr_k * max(0.0, abs(Wd["tau_px"]) - wr_dead)
            w_w = f"wrist torsion {Wd['tau_px']:+.2f} px ({Wd['dir_name'] or '-'})"
            if Wd.get("rot_slip"):
                n_w, w_w = max(n_w, tg_slip + 0.1), "the object TURNS in the hand (rotational slip)"
            if n_w > need:
                need, why = n_w, w_w
        need = min(need, tg_max - 1.0)
        target = min(st["depth_max"] * 0.9, base * (1.0 + need))
        d = target - st["depth_ref"]
        st["depth_ref"] += float(np.clip(d, -tg_down * dt_, tg_up * dt_)) if abs(d) > 1e-4 else 0.0
        if need > 0.05 and need > T.get("n_note", 0.0) + 0.08 and now - T.get("t_note", 0.0) > 0.5:
            T["t_note"], T["n_note"] = now, need
            note(f"[TACTILE-GRIP] {why} -> grip up to {target:.2f} mm (+{100 * need:.0f} %)")
        if need < 0.02:
            T["n_note"] = 0.0
        T["need"], T["why"] = need, why if need > 0.05 else ""

    def hold_check(now):
        """Entering HOLD: remember pose + depth per finger. While holding: a finger that loses its
        contact for --hold-lost s -> back to GRASP (it closes again, the others keep the grip)."""
        if st["mode"] != "HOLD" or not hold_sense:
            st["hold"] = None
            return
        Hd = st.get("hold")
        if Hd is None:
            # the depth to hold = at least the grip reference: a HOLD reached early (angles already even,
            # depth still low) tightens to it; the load limits of the HOLD rule still apply (--refine=hold
            # manages the depths itself)
            d_min = 0.0 if rf_hold else min(st.get("ref_base", ref0), st["depth_ref"])
            PW_ = (st.get("par") or {}).get("w") or {}            # parallel: the lone finger x par_ratio
            dmn = {g["id"]: d_min * PW_.get(g["id"], 1.0) for g in fingers}
            st["hold"] = Hd = dict(u={g["id"]: g["u"] for g in fingers if g["contact"]},
                                   d={g["id"]: max(0.05, g["d_hat"], 0.0 if g.get("loadlim") else dmn[g["id"]])
                                      for g in fingers if g["contact"]}, lost={})
            low = [g for g in fingers if g["contact"] and not g.get("loadlim") and g["d_hat"] < dmn[g["id"]] - 0.03]
            if low:
                note("[HOLD] reached with a light grip (depth " + " ".join(f"ID{g['id']} {g['d_hat']:.2f}" for g in low)
                     + " mm) -> tightens to " + " ".join(f"ID{g['id']} {dmn[g['id']]:.2f}" for g in low)
                     + " mm while holding")
            off = [g for g in fingers if g.get("loadlim") and not g["contact"]]
            if off:
                n_p = sum(1 for g in fingers if g["contact"])
                st["msg"] = (f"HOLD with {n_p} pads - ID" + ",".join(str(g["id"]) for g in off)
                             + " presses beside its pad (see terminal) - o = open")
                for g in off:
                    note(f"[HOLD] with {n_p} pads: ID{g['id']} stays where it is ({abs(g['load']):.2f} Nm, off its pad)"
                         + (f" - {g['diag']}" if g.get("diag") else ""))
            return
        for g in fingers:
            if g["id"] not in Hd["u"]:
                continue
            if g["contact"]:
                Hd["lost"].pop(g["id"], None)
                continue
            Hd["lost"].setdefault(g["id"], now)
            if now - Hd["lost"][g["id"]] >= hold_lost:
                st["mode"], st["msg"] = "GRASP", "contact lost while holding -> grasping again"
                for f2 in fingers:
                    f2["phase"] = "squeeze" if f2["contact"] else "close"
                note(f"[HOLD] ID {g['id']} lost its contact for {hold_lost:.1f} s -> GRASP again "
                     f"(the other fingers keep the grip, ID {g['id']} closes again)")
                st["hold"] = None
                return

    def rg_faults(now):
        """Faulty fingers -> {id: (priority, reason)}; higher priority = re-grasp first."""
        out = {}
        touch_ = [g for g in fingers if g["phase"] == "squeeze" and g["contact"]]
        for g in fingers:
            if not g["contact"] and abs(g["load"]) > 0.3 and g["phase"] in ("miss", "squeeze"):
                out[g["id"]] = (3, "presses OFF its gel pad")
            elif g["contact"]:
                r = math.hypot(g.get("cx_f", 0.0), g.get("cy_f", 0.0))
                if r > rg_edge and rg_edge_fixable(g):
                    out[g["id"]] = (2, f"touches at the very pad edge (centre {g.get('cx_f', 0):+.2f}, {g.get('cy_f', 0):+.2f})")
        if len(touch_) == len(fingers):
            c = {g["id"]: g["act"] * np.sign(span[g["j"]]) for g in fingers}
            sp = max(c.values()) - min(c.values())
            if sp > rg_spread:
                m = float(np.mean(list(c.values())))
                far = max(fingers, key=lambda g: abs(c[g["id"]] - m))
                out.setdefault(far["id"], (1, f"finger angles {sp:.1f} deg apart (this one {c[far['id']] - m:+.1f})"))
        return out

    def rg_edge_fixable(g):
        """Can re-grasping THIS finger (its own rotation) move its contact off the pad edge? Not when
        all fingers sit on the same edge (the object is placed off the pads), nor when the probe showed
        that its rotation barely moves its contact along that edge (< 0.05 per try)."""
        same = (st.get("tg") or {}).get("same_edge") or set()
        ax = 2 if abs(g.get("cy_f", 0.0)) >= abs(g.get("cx_f", 0.0)) else 1
        if ("cy" if ax == 2 else "cx") in same:
            return False
        b = rot_map.get(g["id"], 0) - 1
        J = B.get("J")
        if J is None or b not in base_ids or cen_w <= 0:
            return True
        eff = abs(J[fingers.index(g) * NFEAT + ax, base_ids.index(b)]) / cen_w * rg_rot
        return eff >= 0.05

    def regrasp_check(now):
        """ONE finger re-grasps while the others keep holding the object."""
        if not use_rg or st["mode"] != "GRASP":
            st["rg"] = None
            return
        for b, v in list(st.setdefault("rg_revert", {}).items()):          # undo a useless rotation
            o = B["off"][b]
            B["off"][b] = o + float(np.clip(v - o, -rg_rot_v * TICK, rg_rot_v * TICK))
            if abs(B["off"][b] - v) < 1e-6:
                del st["rg_revert"][b]
        R = st.get("rg")
        if R is not None:
            fg = R["fg"]
            holders = [g for g in fingers if g is not fg and g["id"] in R["hold"]]
            if R["step"] == "prep":
                # the holders tighten first (tactile grip +--regrasp-grip); the finger opens only when
                # they still all touch firmly and nothing slips
                # firm = still touching with (nearly) the depth they had - NOT a depth they cannot reach:
                # at the load limit the +25 % target is not reachable (last log: 0.15 mm < 0.19 -> refused)
                firm = (all(g["contact"] and g["d_hat"] >= max(0.06, 0.7 * R["d_pre"].get(g["id"], 0.0))
                            for g in holders)
                        and not any(st["slip_since"].get(g["cam"]) is not None for g in holders))
                if now - R["t0"] >= rg_prep and (firm or now - R["t0"] >= rg_prep + 1.5):
                    if firm:
                        R["step"], R["t_open"] = "open", now
                        R["hold"] = {g["id"]: (g["d_hat"], g.get("sx_f", 0.0), g.get("sy_f", 0.0)) for g in holders}
                    else:
                        note(f"[REGRASP] ID {fg['id']}: the other fingers do not hold firmly -> not now (try "
                             f"{R['n']}/{rg_max} used)")
                        fg["phase"] = "squeeze" if fg["contact"] else ("miss" if fg["u"] >= fg["u_max"] - 1e-6 else "close")
                        rg_done(now)
                return
            if R["step"] in ("open", "rot") or (R["step"] == "close" and not R.get("abort")):
                # DROP GUARD: a holder loses its contact / its depth falls / it slips / its shear jumps
                # -> the object starts to go: this finger closes back at once (rotation back), and no
                # more re-grasps in this grasp
                bad = None
                for g in holders:
                    d0, sx0, sy0 = R["hold"][g["id"]]
                    if not g["contact"]:
                        bad = f"ID {g['id']} lost its contact"
                    elif g["d_hat"] < 0.5 * d0:
                        bad = f"ID {g['id']} depth {d0:.2f} -> {g['d_hat']:.2f} mm"
                    elif (st["slip_since"].get(g["cam"]) or -1e9) >= R["t_open"]:
                        bad = f"ID {g['id']} slips"
                    elif math.hypot(g.get("sx_f", 0.0) - sx0, g.get("sy_f", 0.0) - sy0) > rg_drop_sh:
                        bad = f"ID {g['id']} shear moved {math.hypot(g.get('sx_f', 0.0) - sx0, g.get('sy_f', 0.0) - sy0):.1f} px"
                    if bad:
                        break
                if bad:
                    R["abort"], R["step"] = True, "back"         # fast straight back to where it held
                    fg["phase"], fg["adv_block"], fg["adv_noted"], fg["contact_deg"] = "regrasp", False, False, None
                    fg["vd"] = 0.0
                    if R.get("b") is not None:
                        st["rg_revert"][R["b"]] = R["prev"]
                    st["rg_n"] = {g["id"]: rg_max for g in fingers}            # no more this grasp
                    rg_unsafe(fg["id"])
                    note(f"[REGRASP] ID {fg['id']} away -> {bad}: the object starts to go -> ID {fg['id']} closes "
                         f"back AT ONCE, rotation back, no more re-grasps this grasp; ID {fg['id']} never "
                         f"re-grasps '{obj_name or '_default'}' again (grasp_logs/regrasp_unsafe.json)")
                    return
            if R["step"] in ("open", "rot"):
                b = R.get("b")
                if b is not None and (R["step"] == "rot" or R.get("rot_go")):
                    # the rotation turns WHILE the finger opens (once its gel is off the object)
                    o = B["off"][b]
                    B["off"][b] = o + float(np.clip(R["goal"] - o, -rg_rot_v * TICK, rg_rot_v * TICK))
                if R["step"] == "rot" and (b is None or abs(B["off"][b] - R["goal"]) < 1e-6):
                    R["step"] = "close"
                    fg["phase"], fg["adv_block"], fg["adv_noted"], fg["contact_deg"] = "close", False, False, None
                    fg["vd"] = 0.0
            elif R["step"] == "close":
                if fg["contact"] and fg["phase"] == "squeeze" and R.get("abort"):
                    note(f"[REGRASP] ID {fg['id']} back on the object at {fg['act']:+.1f} deg - all fingers hold again")
                    rg_done(now)
                elif fg["contact"] and fg["phase"] == "squeeze":
                    sc = rg_score()
                    msg_ = f"[REGRASP] ID {fg['id']} try {R['n']}: back on its pad at {fg['act']:+.1f} deg"
                    if sc >= R["score0"] - 0.5 and R.get("b") is not None:
                        st["rg_revert"][R["b"]] = R["prev"]           # not better: rotation back
                        msg_ += f" - not better ({R['score0']:.1f} -> {sc:.1f}) -> rotation back"
                    else:
                        msg_ += f" - better ({R['score0']:.1f} -> {sc:.1f})"
                    note(msg_)
                    rg_done(now)
                elif (fg["phase"] == "miss" and fg["u"] >= fg["u_adv"] - 1e-6) or now - R["t0"] > 12.0:
                    if R.get("b") is not None:
                        st["rg_revert"][R["b"]] = R["prev"]
                    note(f"[REGRASP] ID {fg['id']} try {R['n']}: no pad contact -> rotation back")
                    rg_done(now)
            return
        touching = [g for g in fingers if g["phase"] == "squeeze" and g["contact"]]
        if touching and st.get("rg_t_first") is None:
            st["rg_t_first"] = now                                   # first contact of this grasp
        if (len(touching) < 2 or any(g["phase"] in ("close", "advance") for g in fingers)
                or (st.get("opt") or {}).get("phase") in ("search", "settle")
                or sum(st.setdefault("rg_n", {}).values()) >= rg_total
                or now - st.get("rg_t_end", -1e9) < rg_wait or st.get("rg_revert")):
            st["rg_fault"] = {}                          # (after a re-grasp: let the grasp settle first)
            return
        faults = rg_faults(now)
        F = st.setdefault("rg_fault", {})
        for k in list(F):
            if k not in faults:
                del F[k]
        rb = st.setdefault("rg_rbest", {})
        for k in faults:
            F.setdefault(k, now)
            g = next(g for g in fingers if g["id"] == k)
            if faults[k][0] == 2:
                # pad edge: the base servo moves this finger's OWN rotation joint first - while it is
                # still identifying, or the contact still moves toward the pad centre, no re-grasp
                r = math.hypot(g.get("cx_f", 0.0), g.get("cy_f", 0.0))
                if (use_base and B["phase"] in ("idle", "probe")) or r < rb.get(k, 9.0) - 0.03:
                    F[k] = now
                    rb[k] = min(r, rb.get(k, 9.0))
            else:
                rb.pop(k, None)
        skip = set(st.get("rg_skip") or set())
        for g0 in fingers:                               # needs the OTHER two on the object
            if sum(1 for g in fingers if g is not g0 and g["phase"] == "squeeze" and g["contact"]) < 2:
                skip.add(g0["id"])
        due = [k for k in faults if now - F[k] >= rg_wait and st["rg_n"].get(k, 0) < rg_max
               and (not rg_ids or k in rg_ids) and k not in skip]
        why = None
        if due:
            k = max(due, key=lambda k_: faults[k_][0])
            why = f"{faults[k][1]} for {rg_wait:.0f} s"
        elif (st.get("rg_t_first") is not None and now - st["rg_t_first"] >= rg_after
              and not (use_base and (B["phase"] in ("idle", "probe")
                                     or (B["phase"] == "track" and now - (B.get("t_prog") or -1e9) < rg_wait)))):
            # (not while the base servo still identifies or still improves the tactile error)
            # no optimal position yet: the worst finger (any fault, else the angle-farthest one)
            c = {g["id"]: g["act"] * np.sign(span[g["j"]]) for g in fingers}
            m = float(np.mean(list(c.values())))
            cand = [g["id"] for g in fingers if st["rg_n"].get(g["id"], 0) < rg_max
                    and (not rg_ids or g["id"] in rg_ids) and g["id"] not in skip]
            if cand:
                k = max(cand, key=lambda k_: (faults.get(k_, (0, ""))[0], abs(c[k_] - m)))
                why = f"no optimal position {rg_after:.0f} s after the first contact"
        if why is None:
            return
        fg = next(g for g in fingers if g["id"] == k)
        hold_ = [g for g in fingers if g is not fg and g["phase"] == "squeeze" and g["contact"]]
        if len(hold_) < 2 or any(now - (st["slip_since"].get(g["cam"]) or -1e9) < 1.5 for g in fingers):
            return                                       # the others must hold FIRMLY (2 fingers, no slip)
        if B["phase"] == "probe" and B.get("probe"):
            B["phase"], B["probe"] = "off", None                       # the re-grasp has priority
        n = st["rg_n"].get(k, 0) + 1
        st["rg_n"][k] = n
        b = rot_map.get(k, 0) - 1
        s0, src = rg_dir(fg, b)
        step = rg_rot * ((n + 1) // 2) * (s0 if n % 2 else -s0)      # the tactile direction first, then the other
        R = dict(fg=fg, n=n, step="prep", t0=now, goal=None, b=None, prev=None, score0=rg_score(),
                 u0=fg["u"], u_to=max(0.0, fg["u"] - rg_open / abs(span[fg["j"]])),
                 hold={g["id"]: None for g in hold_}, d_pre={g["id"]: g["d_hat"] for g in hold_}, t_open=now)
        if 0 <= b < N and b not in [g["j"] for g in fingers]:
            org = st.setdefault("rg_org", {}).setdefault(k, float(B["off"][b]))
            R["goal"] = float(np.clip(org + step, -base_max, base_max))
            R["b"], R["prev"] = b, float(B["off"][b])
        st["rg"] = R
        fg["phase"] = "regrasp"
        F.pop(k, None)
        note(f"[REGRASP] ID {k}: {why} -> try {n}/{rg_max}: ID " + "+".join(str(g["id"]) for g in hold_)
             + (f" keep holding, ID {k} LOOSENS to a light touch ({rg_loosen:.1f} x ref, never lets go)" if rg_mode == "loosen" else
                f" hold tighter (+{100 * rg_grip:.0f} %), then ID {k} opens (<= {rg_open:.0f} deg) ALONE") + " (the others keep "
             f"holding)" + (f", its rotation ID{b + 1} {step:+.1f} deg ({src if n % 2 else 'other way'}) while it opens"
                            if R["b"] is not None else "") + ", closes again")

    def rg_done(now):
        """A re-grasp try ended: the base servo goes on from the new rotation (fresh PID / Broyden),
        the next try only after the grasp settled."""
        st["rg"], st["rg_t_first"], st["rg_t_end"], st["rg_fault"] = None, now, now, {}
        if B.get("pid_i") is not None:
            B["pid_i"][:] = 0.0
        B["pid_prev"], B["q_prev"] = None, None

    def rg_dir(fg, b):
        """Which way finger fg's OWN rotation joint b should turn, from its tactile sensing and the
        learned per-finger effect (base probe): contact at the pad edge -> toward the pad centre;
        off its pad -> where its gel felt more depth; else the way the base servo was pushing it."""
        if b not in base_ids:
            return 1.0, "no tactile direction"
        c = base_ids.index(b)
        i = fingers.index(fg)
        J = B.get("J")
        if J is not None:
            if fg["contact"]:
                g_ = sum(J[i * NFEAT + a, c] * cen_w * fg.get(nm, 0.0) for a, nm in ((1, "cx_f"), (2, "cy_f")))
                if abs(g_) > 1e-5:
                    return (-1.0 if g_ > 0 else 1.0), "moves its contact toward the pad centre"
            elif abs(J[i * NFEAT, c]) > 1e-3:
                return (1.0 if J[i * NFEAT, c] > 0 else -1.0), "toward more gel depth"
        pr = B.get("pid_rate")
        if pr is not None and len(pr) > c and abs(pr[c]) > 0.05:
            return (1.0 if pr[c] > 0 else -1.0), "the way the base servo pushed it"
        return 1.0, "no tactile direction yet"

    def rg_score():
        """How bad the grasp is: finger angle spread (deg) + 10 per finger off its pad / at its pad edge."""
        c = [g["act"] * np.sign(span[g["j"]]) for g in fingers]
        sc = max(c) - min(c)
        for g in fingers:
            if not g["contact"]:
                sc += 10.0
            elif math.hypot(g.get("cx_f", 0.0), g.get("cy_f", 0.0)) > rg_edge:
                sc += 5.0
        return float(sc)

    def loadlimit_step(now):
        """Flag fingers that press hard while their gel stays shallow (contact off the pad)."""
        for g in fingers:
            m = (g.get("raw") or {}).get("msg") or {}
            near = g.get("pre") or any(o["contact"] for o in fingers if o is not g)
            act = (ll_on and st["mode"] in ("GRASP", "HOLD") and g["act"] is not None
                   and (g["contact"] or g["phase"] in ("squeeze", "miss", "offpad")
                        or (g["phase"] in ("close", "advance") and near)))   # slow approach: others touch
            L = abs(g["load"])
            if act and not g["contact"] and float(m.get("depth_max_mm", 0.0)) > 0.03:
                g["edge_seen"] = (float(m.get("cx", 0.0)), float(m.get("cy", 0.0)))   # the gel felt a little
            thr = (ll_frac if g["contact"] else 0.5) * grip_load
            short = (not g["contact"]) or g["d_hat"] < st["depth_ref"] * (rf_secure if rf_hold and st["mode"] == "GRASP"
                                                                         else 1.0) - 0.05
            if not act:
                g["loadlim"], g["offpad"], g["t_ll"], g["t_ll_off"], g["u_ll"] = False, False, None, None, None
                if st["mode"] not in ("GRASP", "HOLD"):
                    g["edge_seen"], g["diag"] = None, ""
                continue
            if not g.get("loadlim"):
                g["t_ll"] = (g.get("t_ll") or now) if (L >= thr and short) else None
                wait_ = ll_wait if g["contact"] else 0.5 * ll_wait          # nothing on the pad: decide faster
                if g["t_ll"] is not None and now - g["t_ll"] >= wait_:
                    g["loadlim"], g["t_ll_off"] = True, None
                    edge = max(abs(float(m.get("cx", 0.0))), abs(float(m.get("cy", 0.0))))
                    # OFF-PAD only when the gel feels NOTHING. A shallow gel or a contact near the pad edge IS
                    # contact on the pad (stiff object / depth-ref higher than reachable): just LOAD-LIMIT
                    # (4 Dec 03:20: pads touching the ball were all flagged OFF-PAD)
                    g["offpad"] = not g["contact"]
                    note(f"[LOAD-LIMIT] ID {g['id']} presses with {L:.2f} Nm but its gel reads only {g['d_hat']:.2f} mm"
                         + (f" (contact centre {float(m.get('cx', 0.0)):+.2f} {float(m.get('cy', 0.0)):+.2f}"
                            + (" = pad edge" if edge > 0.7 else "") + ")" if g["contact"] else " (no pad contact)")
                         + (": it touches OFF its pad" if g["offpad"] else "")
                         + f" -> stops closing at {g['act']:+.1f} deg, the other pads carry the grip")
                    if not g["contact"]:
                        # WHY: where the others met the object vs where this finger is now
                        oth = [o for o in fingers if o is not g and o["contact"] and o.get("contact_deg") is not None]
                        cf = lambda o, a: (a - P_open[o["j"]]) / span[o["j"]]
                        me = cf(g, g["act"])
                        txt = ", ".join(f"ID{o['id']} at {100 * cf(o, o['contact_deg']):.0f} %" for o in oth)
                        es = g.get("edge_seen")
                        g["diag"] = (f"ID{g['id']} is {100 * me:.0f} % closed and its pad is not on the object"
                                     + (f" (the others touched: {txt})" if txt else "")
                                     + (f"; its gel only felt the object at the pad edge (centre {es[0]:+.2f} {es[1]:+.2f})"
                                        if es and max(abs(es[0]), abs(es[1])) > 0.6 else "")
                                     + " -> the object is out of reach of this pad: centre the object (it sits closer"
                                     + " to " + "/".join(f"ID{o['id']}" for o in oth) + "), or re-teach the open pose"
                                     + f" / turn ID{rot_map.get(g['id'], '?')} so this pad faces the object")
                        note("[OFF-PAD] " + g["diag"])
                        if g["phase"] in ("close", "advance"):
                            g["phase"] = "offpad"
            else:
                low = (g["contact"] and not short) or (L < 0.6 * thr and g["contact"])
                g["t_ll_off"] = (g.get("t_ll_off") or now) if low else None
                if g["t_ll_off"] is not None and now - g["t_ll_off"] >= 1.0:
                    g["loadlim"], g["offpad"], g["t_ll"] = False, False, None
                    note(f"[LOAD-LIMIT] ID {g['id']} released (load {L:.2f} Nm, depth {g['d_hat']:.2f} mm)")
            g["twin_state"] = ("off-pad" if g.get("offpad") else "load-limit") if g.get("loadlim") else ""

    def pad_slips(g):
        m = (g.get("raw") or {}).get("msg") or {}
        return float(m.get("slip", 0.0)) > 0.5 or st["slip_since"].get(g["cam"]) is not None

    def refine_step(now, dt):
        """--refine=hold: the refinement inside HOLD (see the options). Works only on the hold record:
        Hd['u'] = pose floor per finger, Hd['d'] = depth target per finger; the HOLD rule moves the fingers."""
        Hd = st.get("hold")
        Rf = st.get("rf")
        if not rf_hold or st["mode"] != "HOLD" or Rf is None or Hd is None:
            if st["mode"] != "HOLD":
                st["rf"] = None
            st["rf_view"] = {}
            return
        dt = min(0.2, max(0.0, now - Rf.get("t_prev", now)))      # the real loop period
        Rf["t_prev"] = now
        held = [g for g in fingers if g["id"] in Hd["u"]]
        free = [g for g in held if not g.get("loadlim")]
        cap = min(0.85 * grip_load, mt_load) if mounted else 0.85 * grip_load
        for g in held:
            if g.get("loadlim"):
                Hd["d"][g["id"]] = min(Hd["d"].get(g["id"], 9.0), max(0.05, g["d_hat"]))   # never pushed
        view = dict(phase=Rf["phase"], finger=None, msg="")
        if Rf["phase"] == "settle":
            if now - Rf["t"] >= 0.5:
                d_c = float(np.mean([g["d_hat"] for g in free])) if free else 0.0
                Rf.update(phase="even", t=now, d_c=d_c, u0={g["id"]: Hd["u"][g["id"]] for g in held},
                          blocked=set(), opener=None, t_ok=None)
                note(f"[REFINE] 1/2 even the pressure at {d_c:.2f} mm: depth "
                     + " ".join(f"ID{g['id']} {g['d_hat']:.2f}" for g in held)
                     + " (one finger at a time, the others hold)")
        elif Rf["phase"] == "even":
            d_c = Rf["d_c"]
            for g in free:
                Hd["d"][g["id"]] = d_c
            exc = {g["id"]: g["d_hat"] - d_c for g in free}
            op = Rf.get("opener")
            if op is not None:
                g = op["g"]
                view["finger"] = g["id"]
                rate = 1.0 / abs(span[g["j"]])
                floor = Rf["u0"][g["id"]] - rf_open * rate
                bad = [o for o in held if o is not g and (not o["contact"] or pad_slips(o))]
                if bad:
                    Hd["u"][g["id"]] = op["u_from"]                 # DROP GUARD: undo, leave this finger alone
                    g["u"] = max(g["u"], op["u_from"])
                    Rf["blocked"].add(g["id"])
                    Rf["opener"] = None
                    note(f"[REFINE] ID {bad[0]['id']} " + ("slipped" if bad[0]["contact"] else "lost its contact")
                         + f" while ID {g['id']} opened -> step undone, ID {g['id']} keeps its pose")
                elif g["d_hat"] <= d_c + 0.02 or not g["contact"]:
                    Rf["opener"] = None
                    if not g["contact"]:
                        Hd["u"][g["id"]] = op["u_from"]
                        g["u"] = max(g["u"], op["u_from"])
                        Rf["blocked"].add(g["id"])
                elif Hd["u"][g["id"]] <= floor + 1e-9 or now - op["t"] > 4.0:
                    Rf["blocked"].add(g["id"])                       # as far as it may open
                    Rf["opener"] = None
                else:
                    Hd["u"][g["id"]] = max(floor, Hd["u"][g["id"]] - 0.5 * hold_v * rate * dt)
            else:
                steady = all(o["contact"] and not pad_slips(o) for o in held)
                cand = [g for g in free if exc[g["id"]] > rf_tol and g["id"] not in Rf["blocked"]]
                if cand and steady and len(held) >= 2:
                    g = max(cand, key=lambda q: exc[q["id"]])
                    Rf["opener"] = dict(g=g, u_from=Hd["u"][g["id"]], t=now)
                    note(f"[REFINE] ID {g['id']} presses {exc[g['id']]:+.2f} mm more than the others -> it opens "
                         f"a little (<= {rf_open:.0f} deg), the others hold")
            settled = Rf.get("opener") is None and all(
                abs(e) <= rf_tol or (e > 0 and i in Rf["blocked"])
                or (e < 0 and abs(next(q for q in free if q["id"] == i)["load"]) >= 0.95 * cap)
                for i, e in exc.items())
            Rf["t_ok"] = (Rf.get("t_ok") or now) if settled else None
            if (Rf["t_ok"] is not None and now - Rf["t_ok"] >= 0.5) or now - Rf["t"] > 12.0:
                Rf["opener"] = None
                Rf.update(phase="ramp", t=now, d_t=d_c)
                note("[REFINE] 2/2 pressure even (" + " ".join(f"ID{g['id']} {g['d_hat']:.2f}" for g in held)
                     + f" mm) -> all fingers together up to {st.get('ref_base', ref0):.2f} mm")
        elif Rf["phase"] == "ramp":
            final = st.get("ref_base", ref0)
            Rf["d_t"] = min(final, Rf["d_t"] + rf_ramp * dt) if Rf["d_t"] < final else final
            capped = {g["id"]: abs(g["load"]) >= 0.95 * cap or g.get("guard") for g in free}
            for g in free:
                if not capped[g["id"]]:
                    Hd["d"][g["id"]] = Rf["d_t"]
            reached = all(g["d_hat"] >= Rf["d_t"] - 0.03 or capped[g["id"]] for g in free)
            if (Rf["d_t"] >= final and reached) or now - Rf["t"] > (final - Rf["d_c"]) / max(rf_ramp, 1e-3) + 5.0 \
                    or (free and all(capped.values())):
                for g in free:
                    Hd["d"][g["id"]] = min(Hd["d"][g["id"]], max(0.05, g["d_hat"])) if capped[g["id"]] else Hd["d"][g["id"]]
                    Hd["u"][g["id"]] = min(Hd["u"][g["id"]], g["u"]) if capped[g["id"]] else g["u"]
                Rf["phase"] = "done"
                st["msg"] = "refined: holding (g = grasp again, o = open)"
                note("[REFINE] done: depth " + " ".join(f"ID{g['id']} {g['d_hat']:.2f}" for g in held)
                     + " mm, load " + " ".join(f"{abs(g['load']):.2f}" for g in held) + " Nm"
                     + (" (load cap reached)" if any(capped.values()) else "")
                     + ", angles " + " ".join(f"ID{g['id']} {g['act']:+.1f}" for g in held if g["act"] is not None))
        for g in held:
            if Rf.get("opener") and Rf["opener"]["g"] is g:
                g["twin_state"] = "refine: opens"
            elif not g.get("loadlim"):
                g["twin_state"] = "" if Rf["phase"] == "done" else f"refine: {Rf['phase']}"
        st["rf_view"] = dict(view, phase="" if Rf["phase"] == "done" else Rf["phase"])

    def steady_check(now):
        """STOP when the grasp is symmetric: all fingers touch, the finger joints ID1-3 are within
        --stop-spread deg of each other and the rotation joints ID4-6 within --stop-spread-rot deg
        (a few frames in a row, so one noisy reading does not stop it). No time limit."""
        if not steady_on or st["mode"] != "GRASP" or any(a is None for a, _ in st["servo"]):
            st["sym_n"] = 0
            return
        # STALL WATCHDOG (log 18 Nov 15:37: ID1 yielding, ID2 at its max close without pad contact, ID3 off its
        # pad -> nothing moved for 60 s): no finger moved 0.5 deg and no contact changed for 6 s -> hold
        # there (never open: the object may hang on the off-pad fingers) and say why
        sig_ = tuple(sorted(g["id"] for g in fingers if g["contact"]))
        angs_ = np.array([st["servo"][g["j"]][0] for g in fingers], float)
        SW = st.get("stall")
        if SW is None or SW["sig"] != sig_ or float(np.max(np.abs(angs_ - SW["a"]))) > 0.5:
            st["stall"] = dict(sig=sig_, a=angs_, t=now)
        elif now - SW["t"] > 6.0 and any(g["contact"] or g.get("loadlim") for g in fingers):
            why_ = []
            for g in fingers:
                if g.get("loadlim") or g.get("phase") == "offpad":
                    why_.append(f"ID{g['id']} presses OFF its pad")
                elif not g["contact"]:
                    why_.append(f"ID{g['id']} at its max close without touching" if g["u"] >= g.get("u_max", 1.0) - 0.02
                                else f"ID{g['id']} no contact")
            note("[STALL] nothing moved for 6 s (" + ", ".join(why_ or ["all fingers wait"])
                 + f") -> holding here. The object is out of reach of those pads in grip '{PSET[0]}': "
                   "centre it / hold it nearer the pads, or choose another grip type")
            st["mode"], st["msg"] = "HOLD", "STALLED: " + ", ".join(why_ or ["no progress"]) + " -> holding here"
            st["stall"] = None
            return
        pads_ = [g for g in fingers if g["phase"] == "squeeze" and g["contact"]]
        all_touch = all(on_object(g) for g in fingers) and len(pads_) >= 2      # >= 2 pads really hold
        searching = (st.get("opt") or {}).get("phase") in ("wait", "search", "settle")
        ang = [a for a, _ in st["servo"]]
        op0 = (lambda j: P_open[j]) if REL[0] else (lambda j: 0.0)
        flex = [ang[g["j"]] for g in fingers if not g.get("loadlim")] or [ang[g["j"]] for g in fingers]
        rot = [ang[b] - op0(b) for b in base_ids] if base_ids else []
        # ID1-3 close along the circular grip's poses in every grip type -> equal angles = the object centred
        # (parallel: the pair at the same angle AND the lone finger matched to it; + optional align offsets)
        AL_ = (st.get("par") or {}).get("align") or {}
        fa_ = [ang[g["j"]] * np.sign(span[g["j"]]) - AL_.get(g["id"], 0.0) for g in fingers if not g.get("loadlim")] \
            or [ang[g["j"]] * np.sign(span[g["j"]]) for g in fingers]
        sp_f = max(fa_) - min(fa_)
        sp_r = (max(rot) - min(rot)) if rot else 0.0
        st["sym"] = (sp_f, sp_r)
        ok = all_touch and not searching and sp_f <= stop_spread and sp_r <= stop_spread_rot
        if rf_hold:
            # SECURE -> HOLD: every pad touches and the light common squeeze is reached (or the load cap /
            # a load-limited finger stops it), for 0.5 s; the refinement then runs inside HOLD
            fr = [g for g in fingers if not g.get("loadlim")] or fingers
            sec = rf_secure * st["depth_ref"]
            d_f = [g["d_hat"] for g in fr]
            oks = (all_touch and not searching and B["phase"] != "probe" and min(d_f) >= max(0.08, 0.5 * sec)
                   and (float(np.mean(d_f)) >= sec - 0.03 or st.get("load_capped") or len(fr) < len(fingers)))
            st["sym_n"] = st.get("sym_n", 0) + 1 if oks else 0
            if st["sym_n"] >= 10:
                st["sym_n"] = 0
                st["mode"], st["msg"] = "HOLD", "object secured by all pads -> refining while holding"
                st["rf"] = dict(phase="settle", t=now)
                note("[STOP] secured: all pads touch, depth " + " ".join(f"{g['d_hat']:.2f}" for g in fingers)
                     + f" mm (secure level {sec:.2f}), angles "
                     + " ".join(f"ID{i + 1} {a:+.1f}" for i, a in enumerate(ang)) + " -> HOLD + refine")
            return
        if mounted:
            # angles do not matter for a fixed object: HOLD when every pad presses at the target depth (or the
            # depths are even and the load cap stops the squeeze), steadily for 1 s
            d_a = [g["d_hat"] for g in fingers if not g.get("loadlim")] or [g["d_hat"] for g in fingers]
            at_ref = all(abs(d - st["depth_ref"]) <= mt_tol for d in d_a)
            even_cap = st.get("load_capped") and max(d_a) - min(d_a) <= 2 * mt_tol and min(d_a) > 0.5 * st["depth_ref"]
            okm = all_touch and not searching and B["phase"] != "probe" and (at_ref or even_cap)
            st["sym_n"] = st.get("sym_n", 0) + 1 if okm else 0
            if st["sym_n"] >= 20:
                st["sym_n"] = 0
                st["mode"], st["msg"] = "HOLD", "mounted object: all pads press evenly -> holding (g = grasp again, o = open)"
                note(f"[STOP] mounted: all pads touch, depth " + " ".join(f"{g['d_hat']:.2f}" for g in fingers)
                     + "".join(f" (ID{g['id']} load-limited)" for g in fingers if g.get("loadlim"))
                     + f" mm (target {st['depth_ref']:.2f} +-{mt_tol:.2f}" + (", load cap" if not at_ref else "")
                     + "), angles " + " ".join(f"ID{i + 1} {a:+.1f}" for i, a in enumerate(ang)) + " -> HOLD")
            return
        # converged short of the goal: the centring found that the object does not move any more
        # (no progress) and the rotation joints are within their limit -> this is the most symmetric
        # grasp reachable here: stop searching too
        PW_ = (st.get("par") or {}).get("w") or {}
        d_t = [g["d_hat"] / PW_.get(g["id"], 1.0) for g in fingers]     # parallel: normalised to the targets
        balanced = (max(d_t) - min(d_t)) <= 0.6 * st["depth_ref"]       # the depth balance has done its job
        rg_left = (use_rg and sum((st.get("rg_n") or {}).values()) < rg_total
                   and (sp_f > rg_spread or any(math.hypot(g.get("cx_f", 0.0), g.get("cy_f", 0.0)) > rg_edge
                                                for g in fingers)))
        best = (all_touch and not searching and sp_r <= stop_spread_rot and st.get("ctr_stuck")
                and (balanced or (modal and st.get("md_settled"))) and not ok and not rg_left and not st.get("rg"))
        if (ok or best) and B["phase"] == "probe":
            best = False                                 # a probe still identifying: no "best" yet
        st["sym_n"] = st.get("sym_n", 0) + 1 if (ok or best) else 0
        if st["sym_n"] >= 5 and best:
            st["sym_n"] = 0
            st["mode"], st["msg"] = "HOLD", "most symmetric grasp reachable -> holding (g = grasp again, o = open)"
            note(f"[STOP] ID1-3 within {sp_f:.1f} deg (goal {stop_spread:.1f}) and the centring cannot move the "
                 f"object any closer, ID4-6 within {sp_r:.1f} deg -> most symmetric grasp reachable: HOLD "
                 + " ".join(f"ID{i + 1} {a:+.1f}" for i, a in enumerate(ang))
                 + "  (depth " + " ".join(f"{g['d_hat']:.2f}" for g in fingers) + " mm)")
            return
        if st["sym_n"] >= 5:
            st["sym_n"] = 0
            if B["phase"] == "probe" and B.get("probe"):  # symmetric already: the probe is not needed,
                B["phase"], B["probe"] = "off", None      # the base stays where it is (no jerk)
            st["mode"], st["msg"] = "HOLD", "symmetric grasp reached -> holding (g = grasp again, o = open)"
            note(f"[STOP] ID1-3 within {sp_f:.1f} deg (<= {stop_spread:.1f}), ID4-6 within {sp_r:.1f} deg "
                 f"(<= {stop_spread_rot:.1f}), all fingers touch -> STOP searching: HOLD "
                 + " ".join(f"ID{i + 1} {a:+.1f}" for i, a in enumerate(ang))
                 + "  (depth " + " ".join(f"{g['d_hat']:.2f}" for g in fingers) + " mm)")

    ca_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "contact_angles.json")

    def smooth_v(fg, v_want, now, key="vd"):
        """Finger velocity (deg/s) with limited acceleration: no jumps between fast / slow / stop.
        If the servo lags the target by more than 4 deg the wanted speed is scaled down smoothly
        (instead of clamping the target, which made the motion stop-and-go)."""
        if fg["act"] is not None:
            u_now = (fg["act"] - P_open[fg["j"]]) / span[fg["j"]]
            lag = abs(fg["u"] - u_now) * abs(span[fg["j"]])
            if lag > lag_slow:
                v_want *= max(0.15, 1.0 - (lag - lag_slow) / 8.0)
        dt_ = TICK
        v = fg.get(key, 0.0)
        v += float(np.clip(v_want - v, -accel * dt_, accel * dt_))
        fg[key] = v
        fg["vd" if key == "vo" else "vo"] = 0.0          # the other direction starts from rest
        return v

    def ca_key():
        """the learned pre-grasp angles depend on the object AND the grip type (pose set)"""
        return (obj_name or "_default") + ("" if PSET[0] == "normal" else "@" + PSET[0])

    def ca_load():
        try:
            return json.load(open(ca_file))
        except (OSError, ValueError):
            return {}

    def ca_save(fid, deg):
        d = ca_load()
        key = ca_key()
        lst = d.setdefault(key, {}).setdefault(str(fid), [])
        lst.append(round(float(deg), 2))
        d[key][str(fid)] = lst[-5:]
        try:
            os.makedirs(os.path.dirname(ca_file), exist_ok=True)
            tmp = ca_file + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(d, fh, indent=1)
            os.replace(tmp, ca_file)
        except OSError:
            pass

    rgu_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "regrasp_unsafe.json")

    def rg_unsafe(fid=None):
        """Fingers that must NOT re-grasp this --object (the object started to go when they opened).
        With fid: remember that one."""
        try:
            d = json.load(open(rgu_file))
        except (OSError, ValueError):
            d = {}
        key = obj_name or "_default"
        if fid is not None:
            d[key] = sorted(set(d.get(key, [])) | {int(fid)})
            try:
                os.makedirs(os.path.dirname(rgu_file), exist_ok=True)
                with open(rgu_file + ".tmp", "w") as fh:
                    json.dump(d, fh, indent=1)
                os.replace(rgu_file + ".tmp", rgu_file)
            except OSError:
                pass
        return set(d.get(key, []))

    def pregrasp_u(fg):
        """u up to which the finger may move FAST: learned contact angle - margin, or closed - unknown."""
        j = fg["j"]
        lst = ca_load().get(ca_key(), {}).get(str(fg["id"]))
        if lst:
            deg = float(np.median(lst)) - np.sign(span[j]) * pg_margin
            src = f"learned {np.median(lst):+.1f}"
        else:
            deg = P_closed[j] - np.sign(span[j]) * pg_unknown
            src = "not learned yet"
        return float(np.clip((deg - P_open[j]) / span[j], 0.0, fg["u_max"])), deg, src

    def opt_load():
        try:
            return json.load(open(opt_file))
        except (OSError, ValueError):
            return {}

    def opt_save(val, load):
        d = opt_load()
        key = obj_name or "_default"
        d[key] = dict(depth_ref_mm=round(val, 4), load_Nm=round(load, 3), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        os.makedirs(os.path.dirname(opt_file), exist_ok=True)
        tmp = opt_file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, opt_file)

    def opt_signs(now, O):
        """First signs of slip, or '' if none."""
        for cam, t1 in st["slip_since"].items():
            if t1 >= O.get("t0", 0.0) and now - t1 >= opt_slip_hold:     # only slips that began in this phase
                return f"tactile slip on {cam}"
        P = st.get("ml_p") or {}
        if P.get("y_slip_soon", 0.0) > ml_thr:
            return f"ML slip {P['y_slip_soon']:.2f}"
        if P.get("y_lose_contact_soon", 0.0) > ml_thr:
            return f"ML contact loss {P['y_lose_contact_soon']:.2f}"
        lost = [g["id"] for g in fingers if g["id"] in O["held"] and not g["contact"]]
        if lost:
            return f"contact lost on ID {lost}"
        return ""

    def opt_step_fn(now):
        O = st.get("opt")
        if not use_opt or O is None or st["mode"] != "GRASP":
            return
        touching = [g["id"] for g in fingers if g["phase"] == "squeeze" and g["contact"]]
        if O["phase"] == "wait":
            d_all = [g["d_hat"] for g in fingers]
            steady = all(abs(d - min(st["depth_ref"], max(d_all))) < 0.3 * st["depth_ref"] + 0.03 for d in d_all)
            if (len(touching) == len(fingers) and not any(seeking(g) for g in fingers) and steady
                    and not st["slip_since"]):
                O["t_ok"] = O.get("t_ok") or now
                if now - O["t_ok"] >= opt_settle:
                    # start from the depth the fingers REALLY have (the load guard may keep it below the ref)
                    d_now = float(np.mean([g["d_hat"] for g in fingers]))
                    st["depth_ref"] = st["ref_base"] = max(opt_min, min(st["depth_ref"], d_now))
                    O.update(phase="search", t_step=now, held=set(touching), start=st["depth_ref"], t0=now)
                    note(f"[OPTIMAL] all fingers hold -> lowering the grip from {st['depth_ref']:.2f} mm "
                         f"in steps of {opt_step * ref0:.3f} mm every {opt_dt:.1f} s until the first slip sign")
            else:
                O["t_ok"] = None
            return
        sign = opt_signs(now, O)
        if O["phase"] == "search":
            if sign:
                # the grip the fingers REALLY had when the slip began (the ref may be ahead of them)
                onset = max(opt_min, float(np.mean([g["d_hat"] for g in fingers if g["contact"]] or [st["depth_ref"]])))
                best = min(st["depth_max"] * 0.9, max(onset * opt_margin, onset + 0.02))
                st["depth_ref"] = st["ref_base"] = best
                load = max(abs(g["load"]) for g in fingers)
                O.update(phase="hold" if opt_keep else "settle", onset=onset, best=best, t_sign=now, t0=now)
                opt_save(best, load)
                note(f"[OPTIMAL] slip sign ({sign}) at {onset:.3f} mm -> OPTIMAL GRIP {best:.3f} mm "
                     f"(x{opt_margin:.1f}), load ~{load:.2f} Nm; saved for '{obj_name or '_default'}'")
            elif now - O["t_step"] >= opt_dt:
                O["t_step"] = now
                if st["depth_ref"] - opt_step * ref0 < opt_min:
                    best = max(opt_min, st["depth_ref"]) * opt_margin
                    st["depth_ref"] = st["ref_base"] = best
                    O.update(phase="hold" if opt_keep else "settle", onset=None, best=best, t_sign=now, t0=now)
                    opt_save(best, max(abs(g["load"]) for g in fingers))
                    note(f"[OPTIMAL] no slip down to {opt_min:.2f} mm -> grip {best:.3f} mm (x{opt_margin:.1f}); saved")
                else:
                    st["depth_ref"] = st["ref_base"] = st["depth_ref"] - opt_step * ref0
        elif O["phase"] == "settle":
            # let the grip PID reach the optimal depth, then STOP adjusting: HOLD the fingers there
            d_m = float(np.mean([g["d_hat"] for g in fingers if g["contact"]] or [0.0]))
            ok = abs(d_m - O["best"]) < 0.1 * O["best"] + 0.01
            O["t_set"] = (O.get("t_set") or now) if ok else None
            if (O["t_set"] and now - O["t_set"] >= 0.5) or now - O["t0"] > 4.0:
                O["phase"] = "done"
                st["mode"], st["msg"] = "HOLD", f"optimal grip {O['best']:.3f} mm reached -> holding (g = grasp again, o = open)"
                note(f"[OPTIMAL] grip {d_m:.3f} mm (target {O['best']:.3f}) reached -> STOP adjusting, HOLD "
                     + " ".join(f"ID{g['id']} {g['act']:+.1f}" for g in fingers)
                     + f"  load {max(abs(g['load']) for g in fingers):.2f} Nm")
        elif O["phase"] == "hold" and sign and now - O["t_sign"] > 1.5:
            # slips again while held (object / load changed): one margin step up, remember it
            O["t_sign"] = now
            best = min(st["depth_max"] * 0.9, st["depth_ref"] * opt_margin)
            st["depth_ref"] = st["ref_base"] = O["best"] = best
            opt_save(best, max(abs(g["load"]) for g in fingers))
            note(f"[OPTIMAL] {sign} while holding -> grip up to {best:.3f} mm; saved")

    def coord_v(fg, now):
        """Speed of one touching finger = grip + balance, limited, and within --excursion.
        While another finger is still seeking the object (closing / advancing) the touching fingers
        YIELD: they keep only a light depth (--yield-depth x ref) on their OWN sensor, never push
        harder, and open when their load goes above --yield-load. So the object is not clamped
        rigidly between them while the seeking finger pushes it, and it can move onto that finger."""
        others = [g for g in fingers if g is not fg]
        fg["yield"] = False
        if fg["raw"] is None or now - fg["raw"]["rx"] > stale:
            v = 0.0                                              # stale -> hold
        elif (yield_on and not st.get("rg")              # re-grasp: the holders NEVER go light
              and (any(seeking(g) for g in others) or fg.get("grip_mean", 0.0) == 0.0
                   or (st["mode"] == "GRASP" and any(not (g["contact"] or g.get("loadlim")) for g in others)
                       and now - (st.get("t_first_touch") or now) < sync_wait))):
            # GRIP TOGETHER: two fingers squeezing while the third has no pad contact push the object
            # out (slips) - they stay light until all touch, so the object can still shift onto the
            # third pad; after --sync-wait they grip anyway
            fg["yield"] = True
            yref = mt_touch if (mounted or rf_hold) else max(0.15, yield_frac * st["depth_ref"])
            e = yref - fg["d_hat"]
            if abs(e) < dead:
                e = 0.0
            n_touch = sum(1 for g in fingers if g["phase"] == "squeeze" and g["contact"])
            v = float(np.clip(kp * e, -v_max, 0.5 if n_touch >= 2 else 0.0))   # alone: never pushes
            v += fg.get("ctr", 0.0)                              # adaptive centring of the touching fingers
            if abs(fg["load"]) > yield_load:
                v = min(v, -1.0)                                 # loaded by the others' push: give way
            blk = [abs(g["load"]) for g in others if g.get("adv_block") and g["phase"] == "miss"]
            if blk and abs(fg["load"]) > 0.8 * max(blk) / max(1, n_touch):
                v = min(v, -1.0)                                 # a seeker is blocked by the load: the touching
                                                                 # fingers together push less than it, so the
                                                                 # object can move onto its pad (--excursion caps it)
        elif fg.get("grip_mean", 0.0) == 0.0:
            v = 0.0                                              # alone (--no-yield) -> hold
        else:
            v = float(np.clip(st["c_v"] + fg["bal"] + fg.get("ctr", 0.0), -v_max, v_max))
        fg["at_limit"] = False
        if fg["contact_deg"] is not None and fg["act"] is not None:
            moved = (fg["act"] - fg["contact_deg"]) * np.sign(span[fg["j"]])
            if (moved >= excursion and v > 0) or (moved <= -excursion and v < 0):
                v, fg["at_limit"] = 0.0, True
        fg["pid_e"], fg["pid_p"], fg["pid_i"] = st["c_e"], kp * st["c_e"], st["c_i"]
        fg["pid_dterm"], fg["pid_v"] = -kd * st["c_d"], v
        return v


    base_ids = ([int(x) - 1 for x in opt(args, "base-ids", "", str).split(",") if x]
                or [j for j in range(N) if j not in moving])
    B = dict(phase="idle", off=np.zeros(N), J=None, cols=[], t_touch=None, probe=None, t_note=0.0, S=None)
    need = int(opt(args, "need", len(fingers)))
    # ---- WRIST TORSION (wrist_torsion.py): feel the wrist turning against the held object ----
    use_wrist = "--no-wrist" not in args and not together
    wr_grip = "--no-wrist-grip" not in args
    wr_k = opt(args, "wrist-grip-k", 0.25)               # grip + this fraction per px of torsion above --wrist-dead
    wr_dead = opt(args, "wrist-dead", 0.2)               # px: torsion below this needs no extra grip
    wr_names = (opt(args, "wrist-names", "+,-", str).split(",") + ["+", "-"])[:2]
    wrist = (WristTorsion([fg["id"] for fg in fingers],
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrist_cal.json"), obj_name,
                          nmm_per_px=opt(args, "wrist-nmm-per-px", 0.0), names=tuple(wr_names),
                          drift_s=opt(args, "wrist-drift", 2.0), hold_s=opt(args, "wrist-hold", 120.0), log=note)
             if use_wrist else None)
    # ---- DIGITAL TWIN (twin_view.py): one state dict per loop -> drawn in the GUI and sent as JSON ----
    twin_mode = opt(args, "twin", "side", str)           # side (next to the panel) | window (own window) | off
    screen_layout = emb_sock is not None and twin_mode == "side" and "--classic-layout" not in args
    two_panel = screen_layout and "--three-panels" not in args   # [twin | cameras + control panel], no graphs
    twin_layout = [float(x) for x in opt(args, "twin-layout", "90,210,330", str).split(",")]
    twin_sign = [float(x) for x in opt(args, "twin-rot-sign", "-1,-1,-1", str).split(",")]
    # rotation joint: degrees on the hand per servo degree (1:1, the rotor sits on the servo horn)
    twin_rscale = [float(x) for x in opt(args, "twin-rot-scale", "1,1,1", str).split(",")]
    # rotation 0 in the twin = the CIRCULAR grip's open pose (pads facing the hand axis, as in the CAD file),
    # whatever grip type is active (log 3 Dec: the raw -55..-70 deg turned every pad sideways)
    try:
        _bp = json.load(open(base_json))
        rot_zero = {j_: float(_bp["open"][j_]) for j_ in range(N // 2, N)}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        rot_zero = {}
    if opt(args, "twin-rot-zero", "", str):                # --twin-rot-zero=ID4,ID5,ID6 (servo deg)
        rot_zero = {N // 2 + i_: float(v_) for i_, v_ in enumerate(str(opt(args, "twin-rot-zero", "", str)).split(","))}
    twin_pad = opt(args, "twin-pad", "", str)            # how the sensor image lies on the pad: swap,flipx,flipy
    twin_w = int(opt(args, "twin-width", 640))
    twin_hz = opt(args, "twin-hz", 10.0)                 # GUI redraw rate of the twin (the UDP stream: every loop)
    st["twin_view"] = dict(top=opt(args, "twin-top", "3d", str), yaw=opt(args, "twin-yaw", -62.0),
                           pitch=opt(args, "twin-pitch", 22.0))
    twin_udp = None
    if opt(args, "twin-udp", "", str):
        h_, _, p_ = opt(args, "twin-udp", "", str).rpartition(":")
        twin_udp = ((h_ or "127.0.0.1"), int(p_))
        twin_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        note(f"[TWIN] state sent as JSON to udp {twin_udp[0]}:{twin_udp[1]} every loop "
             f"(view it anywhere: python3 twin_viewer.py --port={twin_udp[1]})")

    def twin_state():
        """The complete hand state for the digital twin (schema: twin_view.py)."""
        def num(v):
            return None if v is None else round(float(v), 4)
        fs = []
        for k, g in enumerate(fingers):
            m = (g.get("raw") or {}).get("msg") or {}
            rj = rot_map.get(g["id"])
            ra = st["servo"][rj - 1][0] if rj and rj - 1 < len(st["servo"]) else None
            rot = ((ra - rot_zero.get(rj - 1, 0.0 if REL[0] else P_open[rj - 1])) * twin_sign[k % len(twin_sign)]
                   * twin_rscale[k % len(twin_rscale)]
                   if ra is not None else 0.0)              # pose set (parallel): the real turn from zero
            touch = bool(g["contact"])
            if m.get("grid"):
                g["grid_last"] = (m["grid"], (g.get("raw") or {}).get("rx", 0.0))   # depth frames only
            gl_ = g.get("grid_last")
            grid = gl_[0] if gl_ and g["fresh"] and time.monotonic() - gl_[1] < 1.0 else None
            fs.append(dict(
                id=g["id"], rot_id=rj, cam=g["cam"], phase=g["phase"], contact=touch, fresh=bool(g["fresh"]),
                fps=num(g["fps"]), flex_deg=num(g["act"]), open_deg=num(g["open_deg"]), closed_deg=num(g["closed_deg"]),
                closed=num((g["act"] - P_open[g["j"]]) / span[g["j"]]) if g["act"] is not None else 0.0,
                rot_deg=num(rot), depth=num(g["depth"]), cx=num(m.get("cx", 0.0)), cy=num(m.get("cy", 0.0)),
                area=num(m.get("area_frac", 0.0)), force=num(m.get("force", 0.0)),
                shear_x=num(m.get("shear_x", 0.0)), shear_y=num(m.get("shear_y", 0.0)), twist=num(m.get("twist", 0.0)),
                slip=bool(touch and (float(m.get("slip", 0.0)) > 0.5 or st["slip_since"].get(g["cam"]) is not None)),
                load=num(g["load"]), offpad=bool(g.get("offpad")), state=g.get("twin_state") or "", grid=grid))
        Wd = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else num(v) if isinstance(v, (float, np.floating))
                  else int(v) if isinstance(v, np.integer) else v) for k, v in (st.get("wrist") or {}).items()}
        return dict(v=1, t=round(time.time(), 3), mode=st["mode"], msg=st["msg"], depth_ref=num(st["depth_ref"]),
                    depth_max=num(st["depth_max"]), grip_load=num(grip_load),
                    joints=[dict(id=i + 1, deg=num(a), load=num(l),
                                 sent=num(cmd[i]) if cmd is not None else None) for i, (a, l) in enumerate(st["servo"])],
                    fingers=fs, wrist=Wd, refine=dict(st.get("rf_view") or {}), layout=twin_layout, pad_map=twin_pad,
                    grip=PSET[0],
                    load={k_: (num(v_) if isinstance(v_, (float, np.floating)) else v_)
                          for k_, v_ in (st.get("loadinfo") or {}).items()})

    wr_udp, wr_cmd = None, None
    if use_wrist and opt(args, "wrist-udp", "", str):
        h_, _, p_ = opt(args, "wrist-udp", "", str).rpartition(":")
        wr_udp = ((h_ or "127.0.0.1"), int(p_))
        wr_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        note(f"[WRIST] state sent as JSON to udp {wr_udp[0]}:{wr_udp[1]} every loop")
    if use_wrist and opt(args, "wrist-cmd", 0, int):
        wr_cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        wr_cmd.bind(("0.0.0.0", opt(args, "wrist-cmd", 0, int)))
        wr_cmd.setblocking(False)
        note(f"[WRIST] commands on udp port {opt(args, 'wrist-cmd', 0, int)}: "
             '{"cmd": "zero" | "cal" | "done" | "cancel"}')

    def base_reset():
        B.update(phase="idle", J=None, cols=[], t_touch=None, probe=None, S=None, amp=base_probe, n_dist=0)

    NFEAT = 5                                            # per finger: depth, cx, cy, shear x, shear y

    def pair_mask():
        """(fingers*NFEAT) x base joints: 1 where base joint c may act on finger i. Per finger
        (default): only finger i's own rotation joint (rot_map); a finger without one keeps all."""
        M = np.ones((len(fingers) * NFEAT, len(base_ids)))
        if base_coupled:
            return M
        for i, fg in enumerate(fingers):
            b = rot_map.get(fg["id"], 0) - 1
            if b in base_ids:
                M[i * NFEAT:(i + 1) * NFEAT, :] = 0.0
                M[i * NFEAT:(i + 1) * NFEAT, base_ids.index(b)] = 1.0
        return M

    def feat(fg, touching):
        """Tactile feature vector of one finger (mm-equivalent units).
        depth: filtered/compensated if touching, raw depth (also below the contact threshold) if not;
        cx, cy: contact centre on the gel (-1..1, or mm with --gel-mm), shear: mean flow in the contact."""
        if touching:
            return np.array([fg["d_hat"], cen_w * fg.get("cx_f", 0.0), cen_w * fg.get("cy_f", 0.0),
                             shear_w * fg.get("sx_f", 0.0), shear_w * fg.get("sy_f", 0.0)])
        return np.array([max(fg["d_filt"], 0.0) if fg["fresh"] else np.nan, np.nan, np.nan, np.nan, np.nan])

    def base_step(now, dt):
        if st.get("rg") or st.get("rg_revert"):
            return                                       # a finger is re-grasping: the rotation is ITS move
        if (st.get("opt") or {}).get("phase") in ("search", "settle"):
            return                                       # optimal-grip search: the base holds still
        """Base = continuous, LINEAR tactile servo (no trial and error):
          identify -> each base joint +-base_probe, measure J = d(tactile features)/d(q_base)
          servo    -> dq/dt = -gain * (J'J + lam I)^-1 J' e(tactile), every 50 ms, where e =
                      * touching fingers: contact centre -> middle of the gel, shear -> 0,
                        depth -> same as the other touching fingers
                      * fingers NOT touching yet: depth -> --depth-ref (they pull the object to them)
                      J is refined online (Broyden) from every base move, so a missing finger whose
                      sensor starts to feel the object immediately pulls harder."""
        if not use_base or not base_ids:
            return
        loads = {b: abs(st["servo"][b][1]) for b in base_ids}
        if st["mode"] == "OPEN" or any(l > base_load for l in loads.values()):
            if any(l > base_load for l in loads.values()) and now - B["t_note"] > 2.0:
                B["t_note"] = now
                note("[BASE] load " + ", ".join(f"ID{b + 1} {l:.2f}" for b, l in loads.items() if l > base_load)
                     + f" Nm > {base_load:.2f}: base back to its pose")
            for b in base_ids:                                   # back to the taught pose, slowly
                B["off"][b] -= float(np.clip(B["off"][b], -base_speed * dt, base_speed * dt))
            if st["mode"] != "OPEN":
                B["phase"] = "off"
            return
        if st["mode"] != "GRASP":
            return
        touch = [fg for fg in fingers if fg["phase"] == "squeeze" and fg["contact"]]
        done_closing = all(fg["phase"] in ("squeeze", "miss") for fg in fingers)
        if sweep_mode and B["phase"] in ("idle", "search") and done_closing and len(touch) < need:
            base_search(now, dt, touch)                          # old trial-and-error search (--base-sweep)
            return
        if not touch:
            B["t_touch"] = None
            if B["phase"] in ("probe", "track"):
                back = B["probe"]["base0"] if (B["phase"] == "probe" and B["probe"]) else B["off"]
                B["off"][:] = back
                what = "identification" if B["phase"] == "probe" else "servo"
                B["phase"], B["probe"] = "idle", None
                note(f"[BASE] contact lost during {what} -> base holds, fingers close again")
            return
        F = np.array([feat(fg, fg in touch) for fg in fingers])  # fingers x NFEAT
        if B["phase"] == "idle":
            # start once every finger is done closing (touching, at its closed pose, or held) and
            # nothing has moved for 1.5 s
            moving_now = any(fg["act"] is None or abs(fg["act"] - fg.get("act_settle", 1e9)) > 0.6 for fg in fingers)
            if moving_now or B["t_touch"] is None:
                B["t_touch"] = now
                for fg in fingers:
                    fg["act_settle"] = fg["act"]
            if now - B["t_touch"] > start_wait and done_closing:
                amp = B.get("amp", base_probe)
                nb = len(base_ids)
                if nb <= 3:                              # 4 runs identify up to 3 joints at once
                    H = [[+1, +1, +1], [+1, -1, -1], [-1, +1, -1], [-1, -1, +1]]
                    pats = [h[:nb] for h in H]
                else:                                    # more joints: one joint at a time, +-
                    pats = [[(1 if i == c else 0) * sg for i in range(nb)] for c in range(nb) for sg in (+1, -1)]
                B["phase"], B["probe"] = "probe", dict(s=0, t=None, J={}, Fs=[], pats=pats, base0=B["off"].copy(),
                                                      amp=amp, held={fg["id"]: fg["d_hat"] for fg in touch},
                                                      t0=now)
                note(f"[BASE] {len(touch)}/{len(fingers)} touching -> identifying all base joints together "
                     f"(+-{amp:.1f} deg, {len(pats)} positions)")
            return
        if B["phase"] == "probe":
            # each base joint: +probe, wait, -probe, wait, back. J = (F(+) - F(-)) / (2 probe):
            # symmetric, so sensor lag / slow drift cancel out
            P = B["probe"]
            # only what the PROBE caused counts: a slip that was already going on before it started does not
            moved = any(abs(B["off"][b] - P["base0"][b]) > 0.05 for b in base_ids)
            bad = [fg["id"] for fg in fingers if fg["id"] in P["held"] and moved and
                   (not fg["contact"] or fg["d_hat"] < 0.5 * P["held"][fg["id"]] or
                    (st["slip_since"].get(fg["cam"], -1e9) >= P["t0"]
                     and now - st["slip_since"][fg["cam"]] >= slip_hold))]
            if bad:                                      # the probe disturbs the grasp: undo, smaller next time
                B["off"][:] = P["base0"]
                B["amp"] = max(0.3, 0.5 * P["amp"])
                B["n_dist"] = B.get("n_dist", 0) + 1
                if B["n_dist"] >= 3:                     # it keeps disturbing: no base identification this grasp
                    B["phase"], B["probe"] = "off", None
                    note(f"[BASE] probe disturbed finger(s) {bad} {B['n_dist']}x -> base stays where it is for this grasp")
                    return
                B["phase"], B["probe"], B["t_touch"] = "idle", None, None
                note(f"[BASE] probe disturbed finger(s) {bad} -> base back, next probe +-{B['amp']:.1f} deg")
                return
            # all base joints at once: Hadamard sign patterns (orthogonal columns, each sums to 0)
            pat, wait = P["pats"][P["s"]], probe_wait
            goal = P["base0"].copy()
            for c, b in enumerate(base_ids):
                goal[b] += pat[c] * P["amp"]
            reached = True
            for b in base_ids:
                o = B["off"][b]
                B["off"][b] = o + float(np.clip(goal[b] - o, -probe_speed * dt, probe_speed * dt))
                reached &= abs(B["off"][b] - goal[b]) < 1e-6
            if not reached:
                P["t"] = None
                return
            if P["t"] is None:
                P["t"] = now
            if now - P["t"] < wait:
                return
            P["Fs"].append(F.copy())
            P["s"], P["t"] = P["s"] + 1, None
            if P["s"] >= len(P["pats"]):
                B["off"][:] = P["base0"]                 # back (the command ramp keeps it smooth)
                Fs = np.array(P["Fs"])                   # runs x fingers x NFEAT
                S = np.array(P["pats"], dtype=float)     # runs x base joints
                seen = (np.nan_to_num(Fs[:, :, 0]) > 0.03).sum(axis=0) >= 2      # per finger
                for c, b in enumerate(base_ids):
                    # J_b = sum_k s_kb F_k / (amp * sum_k s_kb^2); NaN (not seen) stays NaN
                    Jb = np.tensordot(S[:, c], Fs, axes=(0, 0)) / (P["amp"] * float(S[:, c] @ S[:, c]))
                    for i, fg in enumerate(fingers):
                        if fg["id"] not in P["held"] and not seen[i]:
                            Jb[i, :] = 0.0                 # never really felt the object during the probe
                    P["J"][b] = Jb
                finish_probe(P)
            return
        if B["phase"] != "track" or B["J"] is None:
            return
        J = B["J"]                                               # (fingers*NFEAT) x base joints
        nf = len(fingers)
        # ---- online refinement (Broyden): every >= 0.4 deg of base motion, correct J along it
        q = np.array([B["off"][b] for b in base_ids])
        if B.get("q_prev") is None:
            B["q_prev"], B["F_prev"] = q.copy(), F.copy()
        dqm = q - B["q_prev"]
        if np.linalg.norm(dqm) >= 0.4:
            dF = (F - B["F_prev"]).reshape(-1)
            ok = np.isfinite(dF)
            if ok.any():
                pred = J @ dqm
                corr = np.zeros_like(dF)
                corr[ok] = dF[ok] - pred[ok]
                J += 0.5 * np.outer(corr, dqm) / float(dqm @ dqm)
                J *= pair_mask()                         # per finger: stays paired
                B["J"] = J
            B["q_prev"], B["F_prev"] = q.copy(), F.copy()
        # ---- tactile error (linear): rows and targets
        rows, err = [], []
        idx_t = [i for i, fg in enumerate(fingers) if fg in touch]
        if len(idx_t) >= 2:                                      # touching fingers: equal depth
            dm = float(np.mean(F[idx_t, 0]))
            Jt = np.array([J[i * NFEAT + 0] for i in idx_t])
            if base_coupled:
                Jt = Jt - Jt.mean(axis=0, keepdims=True)
            for k_, i in enumerate(idx_t):
                e_ = F[i, 0] - dm
                rows.append(Jt[k_]); err.append(0.0 if abs(e_) < dead_bal else e_)
        for i in idx_t:                                          # contact centre -> middle, shear -> 0
            for c, dz in ((1, cen_w * 0.1), (2, cen_w * 0.1), (3, shear_w * shear_dead), (4, shear_w * shear_dead)):
                if (c <= 2 and cen_w > 0) or (c >= 3 and shear_w > 0):
                    e_ = F[i, c]
                    rows.append(J[i * NFEAT + c]); err.append(0.0 if abs(e_) < dz else e_)
        for i, fg in enumerate(fingers):                         # fingers not touching: bring the object to them
            # only once their sensor has shown an effect of the base (else this row is a constant
            # that the base cannot change and would only hide real progress)
            if fg not in touch and np.isfinite(F[i, 0]) and np.any(np.abs(J[i * NFEAT + 0]) > 1e-4):
                rows.append(J[i * NFEAT + 0]); err.append(F[i, 0] - st["depth_ref"])
        A = np.array(rows) if rows else np.zeros((0, len(base_ids)))
        e = np.array(err) if err else np.zeros(0)
        if not np.any(e):
            if B.get("pid_i") is not None:
                B["pid_i"][:] = 0.0                              # at the optimum: no I push left over
            # nothing the base could correct: fine when every finger touches; otherwise tell the
            # user after --base-patience (the missing fingers' sensors feel nothing at all)
            if len(touch) < len(fingers):
                if B.get("t_idle") is None:
                    B["t_idle"] = now
                elif now - B["t_idle"] > base_patience:
                    B["phase"] = "off"
                    miss = [fg["id"] for fg in fingers if fg not in touch]
                    note(f"[BASE] the tactile signals give the base no direction (ID {miss} feel nothing, "
                         f"the touching contact is centred) -> base stays. Re-place the object and grasp again")
            return
        B["t_idle"] = None
        # damped least squares; damping = 5 % of the strongest direction (not a fixed number:
        # tactile effects are only ~0.005-0.03 mm per deg, a fixed damping ate most of the step)
        AtA = A.T @ A
        lam = 0.05 * float(np.max(np.diag(AtA))) + 1e-9
        dq = -np.linalg.solve(AtA + lam * np.eye(A.shape[1]), A.T @ e)
        # PID that PUSHES the object to the optimal base position: dq = the base correction (deg) that
        # the tactile error asks for (contact centred, shear 0, depths even, missing fingers reached)
        #   rate = kp*dq + ki*integral(dq) + kd*d(dq)/dt
        # I keeps pushing while a small error remains (P alone stalls in the gel friction);
        # anti-windup: no integration while saturated / at --base-max; reset when the error rows change
        nb = len(base_ids)
        if B.get("pid_i") is None or len(B["pid_i"]) != nb:
            B["pid_i"], B["pid_prev"], B["pid_d"], B["pid_rows"] = np.zeros(nb), None, np.zeros(nb), None
        if B["pid_rows"] != len(rows):
            B["pid_i"][:], B["pid_prev"], B["pid_d"][:], B["pid_rows"] = 0.0, None, 0.0, len(rows)
        if B["pid_prev"] is not None and dt > 0:
            B["pid_d"] = 0.7 * B["pid_d"] + 0.3 * (dq - B["pid_prev"]) / dt
        B["pid_prev"] = dq.copy()
        rates = base_gain * dq + base_ki * B["pid_i"] + base_kd * B["pid_d"]
        # keep the rotation joints together: a base step that spreads ID4-6 further apart than
        # --stop-spread-rot (and further than they already are) is not taken (pid I frozen)
        # (only once ALL fingers touch: getting a missing finger onto its pad comes first - in the
        # last log ID4 moved finger 3's depth by 0.07 mm/deg but was not allowed to spread)
        if steady_on and len(base_ids) > 1 and len(touch) == len(fingers):
            pos0 = np.array([(0.0 if REL[0] else P_open[b]) + B["off"][b] for b in base_ids])
            pos1 = pos0 + np.clip(rates, -base_speed, base_speed) * dt
            sp0, sp1 = np.ptp(pos0), np.ptp(pos1)
            if sp1 > stop_spread_rot and sp1 > sp0 + 1e-9:
                # take out only the part of the step that spreads them (the joints may still move
                # together, or toward each other)
                dv = pos0 - pos0.mean()
                nn = float(dv @ dv)
                if nn > 1e-9:
                    rates = rates - max(0.0, float(rates @ dv) / nn) * dv
                pos1 = pos0 + np.clip(rates, -base_speed, base_speed) * dt
                if np.ptp(pos1) > max(stop_spread_rot, sp0) + 1e-6:
                    rates = np.full_like(rates, float(np.mean(rates)))   # common motion only
                if now - B.get("t_sprd", 0.0) > 5.0:
                    B["t_sprd"] = now
                    note(f"[BASE] keeping ID4-6 within {stop_spread_rot:.0f} deg of each other (they move together)")
        for c, b in enumerate(base_ids):
            rate = float(np.clip(rates[c], -base_speed, base_speed))
            sat = rate != rates[c] or (abs(B["off"][b]) >= base_max - 0.05 and np.sign(dq[c]) == np.sign(B["off"][b]))
            if not sat:
                B["pid_i"][c] = float(np.clip(B["pid_i"][c] + dq[c] * dt, -base_max, base_max))
            B["off"][b] = float(np.clip(B["off"][b] + rate * dt, -base_max, base_max))
        B["pid_e"], B["pid_rate"] = float(np.linalg.norm(e)), rates
        n_t = len(touch)
        # progress = more fingers touching, or the tactile error getting smaller (contact centre
        # moving to the gel middle, shear / depth differences shrinking, missing fingers feeling more)
        prog = n_t * 10.0 - float(np.linalg.norm(e)) / max(1e-6, B.setdefault("e0", float(np.linalg.norm(e))))
        if B.get("t_prog") is None or prog > B.get("best_prog", -1e9) + 0.05:
            B["t_prog"], B["best_prog"] = now, prog
        at_lim = sum(abs(B["off"][b]) >= base_max - 0.05 for b in base_ids) >= max(1, len(base_ids) - 1)
        if n_t < len(fingers) and (now - B["t_prog"] > base_patience or at_lim):
            B["off"][:] = B["probe0"]
            B["phase"] = "off"
            miss = [fg["id"] for fg in fingers if fg not in touch]
            note(f"[BASE] no progress for {now - B['t_prog']:.0f} s" + (" (at the limits)" if at_lim else "")
                 + f": the sensors of ID {miss} feel nothing to follow -> base back, stopped. "
                 f"Re-place the object (it touches those fingers off the gel pad) and grasp again")
            return
        if n_t != B.get("n_last"):
            if B.get("n_last") is not None:
                note(f"[BASE] servo: {n_t}/{len(fingers)} fingers touching now")
            B["n_last"] = n_t


    def base_search(now, dt, touch):
        """Sweep search: each base joint, each direction, in --search-step steps up to --base-max.
        Score = 10 x (fingers touching with their sensor) + depth seen by every sensor (also the
        ones not yet 'in contact': a rising depth on a missing finger means 'getting closer').
        More fingers touching -> keep at once. At the end of a sweep the best position is kept if
        it clearly improved the score, otherwise the base goes back and the next sweep starts."""
        def n_touch():
            return sum(1 for fg in fingers if fg["phase"] == "squeeze" and fg["contact"])

        def score():
            return 10.0 * n_touch() + sum(min(max(fg["depth"], 0.0), st["depth_ref"]) for fg in fingers
                                          if fg["fresh"])
        S = B["S"]
        if S is None:                                    # wait until the fingers stand still 1.5 s
            moving = any(fg["act"] is None or abs(fg["act"] - fg.get("act_s", 1e9)) > 0.6 for fg in fingers)
            if moving or B["t_touch"] is None:
                B["t_touch"] = now
                for fg in fingers:
                    fg["act_s"] = fg["act"]
            if now - B["t_touch"] < 1.5:
                return
            cands = [(b, sgn) for b in base_ids for sgn in (+1, -1)]
            sc = score()
            B["S"] = S = dict(base=B["off"].copy(), n0=n_touch(), s0=sc, cands=cands, k=0, n_step=1,
                              stage="go", t=None, best=(sc, B["off"].copy()))
            B["phase"] = "search"
            miss = [fg["id"] for fg in fingers if not (fg["phase"] == "squeeze" and fg["contact"])]
            note(f"[BASE] only {S['n0']}/{need} fingers touch (missing ID {miss}) -> sweeping the base")
            return
        if S["k"] >= len(S["cands"]):
            if B["phase"] != "search_fail":
                note(f"[BASE] search: no base position within +-{base_max:.0f} deg brings more fingers into "
                     f"contact -> re-place the object or open (o)")
            B["phase"] = "search_fail"
            return
        b, sgn = S["cands"][S["k"]]
        if S["stage"] == "go":
            goal = S["base"].copy()
            goal[b] = float(np.clip(goal[b] + sgn * S["n_step"] * search_step, -base_max, base_max))
        elif S["stage"] == "best":
            goal = S["best"][1]
        else:
            goal = S["base"]
        reached = True
        for j in base_ids:                               # move toward the goal
            o = B["off"][j]
            B["off"][j] = o + float(np.clip(goal[j] - o, -search_speed * dt, search_speed * dt))
            reached &= abs(B["off"][j] - goal[j]) < 1e-6
        n = n_touch()
        if S["stage"] in ("go", "best") and n > S["n0"]:  # more fingers touch: keep this position
            S["base"], S["n0"], S["k"], S["n_step"], S["t"] = B["off"].copy(), n, 0, 1, None
            S["stage"], S["s0"] = "go", score()
            S["best"] = (S["s0"], B["off"].copy())
            note(f"[BASE] search: ID{b + 1} at {B['off'][b]:+.1f} deg -> {n}/{need} fingers touch, kept")
            return
        if not reached:
            S["t"] = None
            return
        if S["t"] is None:
            S["t"] = now
        if now - S["t"] < search_settle:                 # let the fingers / sensors settle
            return
        S["t"] = None
        if S["stage"] == "go":
            sc = score()
            if sc > S["best"][0]:
                S["best"] = (sc, B["off"].copy())
            at_limit = abs(goal[b]) >= base_max - 1e-6
            if n < S["n0"] or at_limit:                  # end of this sweep
                if S["best"][0] > S["s0"] + 0.04:        # clearly closer somewhere: go there and keep it
                    S["stage"] = "best"
                else:
                    S["stage"] = "back"
            else:
                S["n_step"] += 1                         # one step further
        elif S["stage"] == "best":                       # at the best position of the sweep: keep it
            S["base"], S["s0"], S["k"], S["n_step"] = B["off"].copy(), score(), 0, 1
            S["best"] = (S["s0"], B["off"].copy())
            S["stage"] = "go"
            note(f"[BASE] search: closer at " + " ".join(f"ID{j + 1}{B['off'][j]:+.1f}" for j in base_ids)
                 + f" (score {S['s0']:.2f}) -> kept, searching on from there")
        else:                                            # back at the start of this sweep: next direction
            S["stage"], S["k"], S["n_step"] = "go", S["k"] + 1, 1


    def finish_probe(P):
        names = ["depth", "cx", "cy", "shx", "shy"]
        Jm = np.zeros((len(fingers) * NFEAT, len(base_ids)))
        parts = []
        M = pair_mask()
        for c, b in enumerate(base_ids):
            v = np.nan_to_num(np.array(P["J"].get(b), dtype=float))       # fingers x NFEAT
            v = v * M[:, c].reshape(len(fingers), NFEAT)                  # per finger: own joint only
            Jm[:, c] = v.reshape(-1)
            big = [(i, k) for i in range(len(fingers)) for k in range(NFEAT) if abs(v[i, k]) > 0.002]
            parts.append(f"ID{b + 1}: " + (", ".join(f"F{fingers[i]['id']}.{names[k]} {v[i, k]:+.3f}" for i, k in big)
                                             or "no effect"))
        if np.max(np.abs(Jm)) * P["amp"] < 0.01 and P["amp"] >= base_probe_max:
            # even the largest probe changed nothing: the base cannot help with this object -> off
            B["off"][:] = P["base0"]
            B["phase"], B["probe"] = "off", None
            note(f"[BASE] probe +-{P['amp']:.1f} deg changed no tactile signal either -> the base cannot help "
                 f"here, it stays (no more probing this grasp)")
            return
        if np.max(np.abs(Jm)) * P["amp"] < 0.01 and P["amp"] < base_probe_max:
            # the probe did not change any tactile signal noticeably (< 0.01 mm-eq): too small for
            # this object / servo backlash -> probe again, twice as far
            B["amp"] = min(base_probe_max, 2.0 * P["amp"])
            B["phase"], B["probe"], B["t_touch"] = "idle", None, None
            note(f"[BASE] probe +-{P['amp']:.1f} deg changed no tactile signal -> next probe +-{B['amp']:.1f} deg")
            return
        B["J"], B["cols"], B["phase"], B["q_prev"], B["n_last"] = Jm, list(base_ids), "track", None, None
        B["pid_i"], B["pid_prev"], B["pid_d"], B["pid_rows"] = np.zeros(len(base_ids)), None, np.zeros(len(base_ids)), None
        B["t_track0"] = time.monotonic()
        B["probe0"], B["t_prog"], B["best_prog"] = P["base0"].copy(), None, -1e9
        B.pop("e0", None)
        note("[BASE] effect per deg (mm-eq): " + "  |  ".join(parts) + " -> tactile servo running"
             + ("" if base_coupled else " (per finger: " + ", ".join(
                 f"ID{rot_map[fg['id']]}->ID{fg['id']}" for fg in fingers if rot_map.get(fg["id"], 0) - 1 in base_ids) + ")"))


    def tare():
        """Current sensor reading of every finger = zero (removes a static phantom offset).
        Only call it while the fingers touch nothing."""
        for fg in fingers:
            r = fg["raw"]
            fg["d0"], fg["a0"], fg["n_on"] = (r["depth"], r["area"], 0) if r else (0.0, 0.0, 0)
        note("[TARE] " + "  ".join(f"ID{fg['id']} d0={fg['d0']:.2f}mm a0={100 * fg['a0']:.1f}%" for fg in fingers))

    def assign_cams():
        """Default map: n-th moving ID -> n-th camera heard (sorted names)."""
        if tact is None or together:
            return
        names = tact.names()
        for k, fg in enumerate(fingers):
            if fg["id"] not in user_map:
                fg["cam"] = names[k] if k < len(names) else None
        note("[MAP] " + "  ".join(f"ID{fg['id']}->{fg['cam']}" for fg in fingers))

    log = None if "--no-log" in args else GraspLog(fingers, obj_name)
    if log:
        note(f"[LOG] {log.path}")
    keyname = {ord(c): c for c in "gaohtq102wznmpk"}

    cmd = None
    cmd_v = None                                         # command velocity per joint (trapezoid)
    log_dt = 1.0 / max(opt(args, "log-hz", 5.0), 0.1)
    t_log, last_phase, last_mode, last_msg = 0.0, {}, None, None
    t0 = time.monotonic()
    sending, t_start, heavy_n = False, 0.0, 0
    t_next = time.monotonic()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)   # scalable: fits the screen
    st["mouse3d"] = twin_view.Mouse3D(st["twin_view"])           # 3-D mouse: rotate / pan / zoom the twin hand
    st["pset"], st["psets"] = PSET[0], sorted(pose_sets(), key=lambda n: (n != "normal", n))
    if PSET[0] not in st["psets"]:
        st["psets"].append(PSET[0])
    par_setup()
    st["tiltobj"] = ObjectTilt(log=note)
    # OBJECT SHAPE + SIZE from touch (object_shape.py): finger kinematics + the three gel maps
    hm_ = [float(v) for v in str(opt(args, "hand-mm", "40,40", str)).split(",")]
    use_cad = "--no-cad" not in args                    # the real DG6 linkage from the STEP file (hand_model.py)
    pm_ = [float(v) for v in str(opt(args, "pad-mm", f"{CAD_PAD_W:g},{CAD_PAD_H:g}" if use_cad else "20,15",
                                     str)).split(",")]
    SG = ShapeGeom(palm_r=hm_[0], finger_l=hm_[1], pad_w=pm_[0], pad_h=pm_[1])
    try:                                                 # flexion reference: the circular grip's open / closed
        bp_ = json.load(open(base_json))
        for g in fingers:
            SG.ref[g["id"]] = (float(bp_["open"][g["j"]]), float(bp_["closed"][g["j"]]))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass
    if use_cad:
        HM = HandModel()
        cs_ = str(opt(args, "cad-servo", "", str))
        # servo reading in the CAD pose. The servo drives the crank 1:1; the reference comes from the taught MAX
        # CLOSED limit = the three pads touching each other (pad faces 7.2 mm from the axis = crank +49 deg
        # from the CAD pose). Without a limit: the OPEN pose = the CAD pose.
        lim_ = {}
        try:
            lim_ = {i_ + 1: float(v_) for i_, v_ in enumerate((json.load(open(base_json)).get("limit") or [])[:N // 2])}
        except (OSError, ValueError, TypeError):
            pass
        for g in fingers:
            HM.cad_servo[g["id"]] = (lim_[g["id"]] + HM.crank_meet() if g["id"] in lim_
                                     else SG.ref.get(g["id"], (0.0, 0.0))[0])
        if cs_:
            for i_, v_ in enumerate(cs_.split(",")):
                HM.cad_servo[i_ + 1] = float(v_)
        SG.model = HM
        note("[CAD] DG6 linkage model: servo reading in the CAD pose (pad 71 mm from the axis) "
             + "  ".join(f"ID{k_} {v_:+.1f}" for k_, v_ in sorted(HM.cad_servo.items()))
             + "  (--cad-servo=ID1,ID2,ID3 to correct)")
    st["shapeobj"] = ObjectShape(SG, log=note)
    # ONE-GO TEACHING: key l cycles the object in the hand (--teach=ball,cylinder,valve; '' = off), every grasp
    # that reaches HOLD is remembered under it and recognised from then on - no restart per object
    teach_names = [n_.strip() for n_ in str(opt(args, "teach", "ball,cylinder,box,valve", str)).split(",") if n_.strip()]
    teach_names = [""] + teach_names
    # ROS 2 (--ros): the whole hand as topics (hand_ros.py)
    hros = None
    ros_hz = opt(args, "ros-hz", 20.0)
    if "--ros" in args:
        from hand_ros import HandROS
        hros = HandROS(opt(args, "ros-ns", "/dg6", str), log=note)
    st["shapeobj"].surf = SurfaceClasses(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs",
                                                      "surface_classes_v2.json"), log=note)   # v2: panel depth (04:07)
    # TOUCH MEMORY (object_library.py): grasps with --object=NAME teach, every grasp is compared with them
    st["shapeobj"].library = TouchLibrary(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs",
                                                       "object_library.json"), log=note)

    def _save_recon(so):                                 # every grasp's tactile reconstruction -> a PLY file
        sig_ = so.signature()                            # teach the touch memory with a named object
        name_ = st.get("teach") or obj_name              # key l (in the GUI) or --object=NAME
        if sig_ and name_:
            so.library.add(name_, sig_)
        if name_ and so.surf is not None and so.surf_vecs:      # teach the SURFACE classes (ball / cylinder / box)
            c_ = so.surf.add(name_, so.surf_vecs)
            if c_:
                note(f"[SHAPE] taught: '{name_}' = {c_} ({len(so.surf_vecs)} pad imprints"
                     + ("; classes ready" if so.surf.ready() else "; teach at least 2 classes") + ")")
        d_ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs")
        os.makedirs(d_, exist_ok=True)
        pth = so.save_memory(os.path.join(d_, time.strftime("recon_%Y%m%d_%H%M%S.ply")))
        if pth:
            note(f"[SHAPE] grasp reconstruction saved: {pth} ({len(so.mem)} surface points, {so.out().get('text', '')})")
    st["shapeobj"].on_release = _save_recon
    # BAYESIAN camera-on-pad orientation (cam_orient.py): inferred from the grasps, used for every gel map
    co_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "cam_orient.json")
    if "--orient-reset" in args and os.path.exists(co_path):
        os.remove(co_path)
    st["orient"] = CamOrientBayes(co_path, log=note)
    known_mm = opt(args, "known-mm", 0.0)
    tmap_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_logs", "tilt_map.json")
    if "--tilt-relearn" in args and os.path.exists(tmap_path):
        os.remove(tmap_path)
    st["tiltobj"].load_map(tmap_path)
    if opt(args, "tilt-map", "", str):                   # manual: --tilt-map=1:-1:0,2:1:90,3:1:0  (id:s:o)
        try:
            st["tiltobj"].set_map({int(a.split(":")[0]): (float(a.split(":")[1]), float(a.split(":")[2]))
                                   for a in opt(args, "tilt-map", "", str).split(",")})
        except (ValueError, IndexError):
            note("[TILT] --tilt-map=ID:SIGN:OFFSET,... (e.g. 1:-1:0,2:1:90,3:1:0)")
    note(f"[TILT] pad orientation: {st['tiltobj'].map_src} " + (" ".join(
        f"ID{i} {'mirror ' if v[0] < 0 else ''}{'+90' if v[1] else '0'}" for i, v in st["tiltobj"].map.items())
        or "(not learned yet: grasp a LONG object with the CIRCULAR grip and turn it slowly +-20 deg by hand)"))
    st["tiltobj"].set_sides((st.get("par") or {}).get("lone"), [fg["id"] for fg in fingers])
    clicks = []

    def on_mouse(ev, x, y, flags, prm=None):
        """main window: grip-type buttons, the rest (side twin) -> the 3-D mouse"""
        cs_ = st.get("ctrl_scale") or 1.0
        ox_, oy_ = st.get("ctrl_off") or (0, 0)
        if two_panel and cs_ != 1.0:                       # two panels: the control panel sits under the cameras
            if x >= ox_ and y >= oy_ and ev == cv2.EVENT_LBUTTONDOWN:
                x, y = int((x - ox_) / cs_), int((y - oy_) / cs_)
                for x0_, y0_, x1_, y1_, nm in st.get("grip_btns") or []:
                    if x0_ - 3 <= x <= x1_ + 3 and y0_ - 4 <= y <= y1_ + 4:
                        clicks.append(nm)
                        print(f"[GRIP] click on '{nm}' (mode {st['mode']})", flush=True)
                return
            else:                                          # the twin (and drags that leave it) -> the 3-D mouse
                if twin_mode == "side":
                    st["mouse3d"](ev, x, y, flags, prm)
                return
        elif cs_ != 1.0 and x < ctrl_w:                    # the control panel is shown scaled (one screen)
            x, y = int(x / cs_), int(y / cs_)
        elif cs_ != 1.0 and ev == cv2.EVENT_LBUTTONDOWN:  # right of it: twin / cameras, no panel buttons
            if twin_mode == "side":
                st["mouse3d"](ev, x, y, flags, prm)
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            for x0_, y0_, x1_, y1_, nm in st.get("grip_btns") or []:
                if x0_ - 3 <= x <= x1_ + 3 and y0_ - 4 <= y <= y1_ + 4:
                    clicks.append(nm)                          # handled in the main loop
                    print(f"[GRIP] click on '{nm}' (mode {st['mode']})", flush=True)
                    return
            if y < 125:
                print(f"[GRIP] click at x {x} y {y}: no button there "
                      f"(buttons: {[(b[4], b[0], b[2]) for b in st.get('grip_btns') or []]})", flush=True)
        if twin_mode == "side":
            st["mouse3d"](ev, x, y, flags, prm)

    def stop(why):
        nonlocal sending
        if sending:
            note(f"[STOP] {why}")
        sending = False
        st["sub"] = None
        st["mode"], st["msg"] = "STOPPED", why

    def start(mode, msg):
        nonlocal sending, cmd, cmd_v, t_start, heavy_n
        f, _ = rd.get()
        if f is None or any(x is None for x in f):
            st["msg"] = "cannot start: a servo reads ERR or no feedback"
            return False
        act = np.array([math.degrees(x["pos"]) for x in f])
        if not sending:
            cmd, cmd_v, t_start, heavy_n = act.copy(), None, time.monotonic(), 0
            for fg in fingers:                       # start from where each finger is now
                fg["u"] = float(np.clip((act[fg["j"]] - P_open[fg["j"]]) / span[fg["j"]], 0, 1))
                fg["vd"] = fg["vo"] = 0.0
                fg["u_lim"] = fg["u_max"]
                fg["adv_block"], fg["adv_noted"], fg["pre_noted"] = False, False, False
        sending = True
        st["mode"], st["msg"] = mode, msg
        if mode == "GRASP":
            pg = []
            for fg in fingers:
                fg["u_pg"], deg, src = pregrasp_u(fg)
                fg["ca_saved"] = False
                pg.append(f"ID{fg['id']} {deg:+.1f} ({src})")
            note(f"[MOTION] fast {fast:.0f} deg/s (accel {accel:.0f} deg/s^2) to the pre-grasp angles "
                 + ", ".join(pg) + f", then {speed:.0f} deg/s until the gel feels the object")
            st["ref_base"] = ref0
            st["rg"], st["rg_n"], st["rg_org"], st["rg_fault"], st["rg_revert"], st["rg_t_first"] = \
                None, {}, {}, {}, {}, None
            st["rg_t_end"], st["rg_rbest"] = -1e9, {}
            st["t_first_touch"] = None
            # the rotation joints must be at their pose BEFORE the fingers close (they may have
            # been moved by hand / another program: a finger turned 20 deg misses the object)
            far = [b + 1 for b in base_ids if abs(act[b] - (P_open[b] + B["off"][b])) > 3.0]
            st["base_wait"], st["t_base_wait"] = bool(far), time.monotonic()
            if far:
                note("[BASE] rotation joints " + ", ".join(f"ID{b} {act[b - 1]:+.1f} (pose {P_open[b - 1] + B['off'][b - 1]:+.1f})" for b in far)
                     + " -> fingers wait until they are at their pose")
            st["rg_skip"] = rg_unsafe() if use_rg else set()
            st["opt"] = dict(phase="wait") if use_opt else None
            if use_opt:
                saved = opt_load().get(obj_name or "_default")
                if saved:
                    st["ref_base"] = float(saved["depth_ref_mm"])
                    note(f"[OPTIMAL] '{obj_name or '_default'}': last optimal grip {st['ref_base']:.3f} mm "
                         f"({saved.get('time', '')}) -> start there, search again from it")
            st["depth_ref"] = st["ref_base"]
        note(f"[{mode}] {msg}")
        return True

    def switch_grip(name, force=False):
        """GRIP TYPE: load another pose set (open / closed poses) and move the hand to its open pose.
        Only with the hand open (IDLE / OPEN / STOPPED) - never while touching or holding an object."""
        if name == PSET[0] and not force:
            return
        if st["mode"] not in ("IDLE", "OPEN", "STOPPED"):
            st["msg"] = f"grip type {name}: open the hand first (o), then choose it"
            note(f"[GRIP] {st['msg']} (mode {st['mode']})")
            return
        sets = pose_sets()
        if name not in sets:
            st["msg"] = f"grip type {name}: no open + closed pose in servo_grasp_{name}.json"
            note(f"[GRIP] {st['msg']}")
            return
        _, Po, Pc = sets[name]
        sp_ = Pc - Po
        mv = [j for j in range(N) if abs(sp_[j]) > 2.0]
        parked = [j for j in moving if j not in mv]          # e.g. PUSH: only ID2 closes, ID1 / ID3 stay open
        if not mv or any(j not in moving for j in mv):
            st["msg"] = (f"grip type {name}: its open / closed poses move ID{[j + 1 for j in mv]}, "
                         f"this hand closes ID{[j + 1 for j in moving]} -> fix the poses")
            note(f"[GRIP] {st['msg']}")
            return
        Pc = Pc.copy()
        for j in range(N):
            if j not in moving:
                Pc[j] = Po[j]                    # rotation joints: one angle for the whole grasp
        for j in parked:                         # a PARKED finger: held at its open angle the whole grasp;
            sg_ = np.sign(span[j]) or -1.0       # a dummy closing direction keeps the maths of u finite
            Pc[j] = Po[j] + sg_ * 10.0
        for fg in fingers:
            fg["parked"] = fg["j"] in parked
            if fg["parked"]:
                fg["u"], fg["contact"] = 0.0, False
        if parked:
            note(f"[GRIP] grip type '{name}': ID{[j + 1 for j in parked]} stay at their open angle (parked)")
        old_open = np.array([a_ if a_ is not None else P_open[i] for i, (a_, _) in enumerate(st["servo"])], float)
        P_open[:], P_closed[:] = Po, Pc
        span[:] = P_closed - P_open
        B["off"][:] = 0.0
        B["phase"] = "idle"
        finger_ranges()
        PSET[0] = name
        REL[0] = rel_for(name, P_open)
        st["pset"] = name
        par_setup()
        st["tiltobj"].set_sides((st.get("par") or {}).get("lone"), [fg["id"] for fg in fingers])
        st["tiltobj"].reset()
        # SAFE CHANGE (log 17 Nov 18:02: the pads turned while the fingers were half closed -> ID5 hit
        # another finger, 1.96 Nm, bus brown-out): 1) fingers fully OPEN (taught max open), 2) the rotation
        # joints turn there, slowly, stopping on any load, 3) fingers to the new open pose
        safe = {}
        for fg in fingers:
            j = fg["j"]
            sg_ = np.sign(span[j]) or -1.0
            if P_lopen is not None:
                safe[j] = float(P_lopen[j]) + sg_ * 1.0          # 1 deg inside the taught max open
            else:
                safe[j] = float(min(old_open[j] * sg_, P_open[j] * sg_) * sg_ - sg_ * 10.0)
        rot_ch = [j for j in range(N) if j not in moving and abs(P_open[j] - old_open[j]) > 0.5]   # from where they ARE
        st["gs"] = dict(phase="spread" if rot_ch else "close", safe=safe, name=name, t=time.monotonic(), n_load=0)
        note(f"[GRIP] grip type '{name}': open " + " ".join(f"ID{i + 1} {P_open[i]:+.1f}" for i in range(N))
             + " | closed " + " ".join(f"ID{fg['id']} {P_closed[fg['j']]:+.1f}" for fg in fingers)
             + (" -> fingers fully open first, then ID" + ",".join(str(j + 1) for j in rot_ch)
                + f" turn at {gs_speed:.0f} deg/s (stop at {gs_load:.2f} Nm), then the open pose" if rot_ch
                else " -> moving to its open pose"))
        if not start("OPEN", f"grip type {name}: " + ("fingers open fully, then the pads turn" if rot_ch
                                                      else "moving to its open pose")):
            note(f"[GRIP] grip type {name} loaded but the hand cannot move: {st.get('msg', '')}")

    while True:
        now = time.monotonic()
        f, t_fb = rd.get()
        st["load"] = max([abs(x["load"]) for x in f if x is not None] or [0.0]) if f else 0.0
        st["servo"] = [((math.degrees(x["pos"]), x["load"]) if x is not None else (None, 0.0))
                       for x in f] if f else [(None, 0.0)] * N
        for fg in fingers:
            a, l = st["servo"][fg["j"]]
            fg["act"], fg["load"] = a, l
            fg["u_act"] = float(np.clip((a - P_open[fg["j"]]) / span[fg["j"]], 0, 1)) if a is not None else 0.0

        # ---- per-finger contact / depth ----
        if tact:
            cur, events = tact.snapshot(max_age=stale + 0.2)
            for cam, e in events:
                note(f"[TACTILE] {cam}: {e}")
                if e == "slip_start":
                    st["slip_since"][cam] = now
                elif e == "slip_end":
                    st["slip_since"].pop(cam, None)
            # slip boost (off by default: the slip detector still flickers): only a slip that
            # LASTS --slip-hold seconds raises the reference, at most once per 2 s, up to 2x
            if slip_boost and st["mode"] == "GRASP":
                for cam, t1 in list(st["slip_since"].items()):
                    if now - t1 >= slip_hold and now - st["t_slip"] > 2.0 and st["depth_ref"] < 2 * ref0:
                        st["t_slip"] = now
                        st["depth_ref"] = min(st["depth_max"] * 0.9, 2 * ref0, st["depth_ref"] * 1.2)
                        st["msg"] = f"sustained slip on {cam} -> squeeze harder (ref {st['depth_ref']:.2f} mm)"
            for fg in fingers:
                if together:
                    v = max(cur.values(), key=lambda r: r["depth"]) if cur else None
                else:
                    v = cur.get(fg["cam"])
                fg["raw"], fg["fresh"] = v, v is not None
                if v is None:
                    if fg["contact"] and now - fg.get("t_rx", -1e9) < gap_hold:
                        fg["gap"] = True                 # short camera gap: keep contact + depth,
                        continue                         # the finger just holds still
                    fg["gap"] = False
                    fg["contact"], fg["depth"], fg["n_on"], fg["fps"] = False, 0.0, 0, 0.0
                    continue
                fg["gap"], fg["t_rx"] = False, now
                fg["fps"] = v["fps"]
                fg["depth"] = max(0.0, v["depth"] - fg["d0"])
                on = fg["depth"] >= c_depth and (v["area"] - fg["a0"]) >= c_area
                fg["n_on"] = fg["n_on"] + 1 if on else 0
                # contact: deep AND large enough for c_frames frames; released only after c_frames frames
                # below half the depth (a contact at the pad edge no longer flickers touch / release)
                if v["rx"] != fg.get("rx_c"):
                    fg["rx_c"] = v["rx"]
                    fg["n_off"] = fg.get("n_off", 0) + 1 if fg["depth"] < 0.5 * c_depth else 0
                if fg["contact"]:
                    fg["contact"] = fg.get("n_off", 0) < c_frames
                else:
                    fg["contact"] = fg["n_on"] >= c_frames
                    if fg["contact"]:
                        fg["n_off"] = 0
                # PRE-TOUCH: the gel starts to feel something (not yet a confirmed contact)
                if v["rx"] != fg.get("rx_p"):                # 2 frames in a row above --pre-depth
                    fg["rx_p"] = v["rx"]
                    fg["n_pre"] = fg.get("n_pre", 0) + 1 if fg["depth"] >= pre_depth else 0
                fg["pre"] = (not fg["contact"]) and fg.get("n_pre", 0) >= 2
        else:
            for fg in fingers:
                x = f[fg["j"]] if f else None
                fg["fresh"] = x is not None
                fg["contact"] = x is not None and abs(x["load"]) > contact_load
                fg["depth"] = 0.0

        for fg in fingers:                       # PARKED fingers (grip type closes only some): never touch / close
            if fg.get("parked"):
                fg["contact"], fg["u"] = False, 0.0
        # ---- control ----
        if sending:
            if f is None or now - t_fb > 0.5:
                stop("feedback stopped -> not sending")
            elif any(x is None for x in f):
                stop("a servo reads ERR -> not sending")
            else:
                act = np.array([math.degrees(x["pos"]) for x in f])
                heavy = st["load_stop"] > 0 and st["load"] > st["load_stop"] and now - t_start > 1.0
                heavy_n = heavy_n + 1 if heavy else 0
                lag = [i + 1 for i in range(N) if abs(act[i] - cmd[i]) > 25]
                if heavy_n >= 3:                                   # 0.15 s above the hard limit
                    # RELEASE first (holding a crushing pose keeps the force on the links), then stop
                    for fg in fingers:
                        jj = fg["j"]
                        cmd[jj] = float(np.clip(cmd[jj] - np.sign(span[jj]) * release_deg, -LIM[jj], LIM[jj]))
                        fg["u"] = max(0.0, fg["u"] - release_deg / abs(span[jj]))
                    link.send([math.radians(c) for c in cmd])
                    hv = [f"ID{i + 1} {abs(x['load']):.2f}" for i, x in enumerate(f) if x and abs(x["load"]) > st["load_stop"]]
                    stop(f"HARD LOAD {', '.join(hv)} Nm > {st['load_stop']:.1f} -> fingers opened {release_deg:.0f} deg, stopped")
                elif lag:
                    stop(f"ID {lag} not following (> 25 deg behind) -> stopped")
                elif now >= t_next:
                    dt = TICK
                    if st.get("base_wait"):
                        far = [b for b in base_ids if abs(act[b] - (P_open[b] + B["off"][b])) > 3.0]
                        if not far or now - st["t_base_wait"] > 4.0:
                            st["base_wait"] = False
                            if far:
                                note("[BASE] rotation joints not at their pose after 4 s ("
                                     + ", ".join(f"ID{b + 1} {act[b]:+.1f}" for b in far) + ") - fingers close anyway")
                    # filtered depth per finger (median of its last 3 NEW frames) + DROP COMPENSATION:
                    # depth between / without frames is predicted from the finger's own motion,
                    # d_hat = last measured depth + k * (closing since that frame), k learned online
                    for fg in fingers:
                        r = fg["raw"]
                        x = fg["act"] * np.sign(span[fg["j"]]) if fg["act"] is not None else None   # + = closing
                        if r is not None and r["rx"] != fg.get("f_rx"):
                            fg["f_rx"] = r["rx"]
                            fg["dhist"] = (fg["dhist"] + [fg["depth"]])[-d_med:]
                            fg["d_filt"] = float(np.median(fg["dhist"]))
                            m_ = r.get("msg", {})
                            for k_, kk in (("sx_f", "shear_x"), ("sy_f", "shear_y"), ("cx_f", "cx"), ("cy_f", "cy")):
                                fg[k_] = 0.6 * fg.get(k_, 0.0) + 0.4 * float(m_.get(kk, 0.0))
                            if x is not None:
                                if fg["contact"] and fg["x_prev"] is not None and abs(x - fg["x_prev"]) > 0.3:
                                    k_inst = (fg["d_filt"] - fg["d_prev"]) / (x - fg["x_prev"])
                                    fg["k_est"] = float(np.clip(0.8 * fg["k_est"] + 0.2 * k_inst, 0.002, 0.2))
                                if abs(x - (fg["x_prev"] if fg["x_prev"] is not None else 1e9)) > 0.3 or fg["x_prev"] is None:
                                    fg["x_prev"], fg["d_prev"] = x, fg["d_filt"]
                                fg["x_frame"], fg["d_frame"] = x, fg["d_filt"]
                        age = (now - r["rx"]) if r is not None else 1e9
                        if no_predict or x is None or fg["x_frame"] is None or not fg["contact"]:
                            fg["d_hat"], fg["predicted"] = fg["d_filt"], False
                        else:
                            fg["d_hat"] = max(0.0, fg["d_frame"] + fg["k_est"] * (x - fg["x_frame"]))
                            fg["predicted"] = age > 0.1                # no new frame for > 1.5 frame periods
                    loadlimit_step(now)
                    if st["mode"] == "GRASP" and not independent:
                        coordinate(now)
                        if B["phase"] in ("probe", "track"):
                            for g in fingers:
                                g["bal"] = 0.0                     # the base does the balancing
                            pass                                   # the grip keeps working during the probe
                    base_step(now, dt)
                    for fg in fingers:
                        rate = 1.0 / abs(span[fg["j"]])       # u per degree
                        if st["mode"] == "OPEN":
                            fg["u"] = max(0.0, fg["u"] - smooth_v(fg, fast, now, "vo") * rate * dt)
                            fg["phase"] = "open"
                        elif st["mode"] == "HOLD":
                            # SENSING HOLD: the pose stays, but the tactile grip may tighten it (shear /
                            # slip) and relax it back to the held pose - never further open than that
                            fg["phase"] = "hold"
                            Hd = st.get("hold") or {}
                            u_h = Hd.get("u", {}).get(fg["id"])
                            if fg.get("loadlim") and not fg["contact"]:
                                fg["phase"] = "offpad"
                                offpad_relax(fg, rate, dt)
                            if u_h is not None and fg["contact"] and hold_sense:
                                if fg.get("guard"):
                                    # the load guard had to step in: this pose is this finger's limit -
                                    # hold it here from now on (no tighten / guard / tighten cycle)
                                    Hd["d"][fg["id"]] = min(Hd["d"].get(fg["id"], 9.0), fg["d_hat"])
                                    Hd["u"][fg["id"]] = u_h = min(u_h, fg["u"])
                                tgt_d = Hd["d"].get(fg["id"], fg["d_hat"]) * (1.0 + (st.get("tg") or {}).get("need", 0.0))
                                h_cap = min(0.85 * grip_load, mt_load) if mounted else 0.85 * grip_load
                                if fg["d_hat"] < tgt_d - 0.01 and abs(fg["load"]) < h_cap and not fg.get("loadlim"):
                                    fg["u"] = min(fg["u_adv"], fg["u"] + hold_v * rate * dt)       # grip harder
                                elif fg["u"] > u_h and fg["d_hat"] > tgt_d + 0.02:
                                    fg["u"] = max(u_h, fg["u"] - 0.5 * hold_v * rate * dt)  # back to the hold
                        elif st["mode"] == "ACTIVE":
                            # stay put; a touched finger keeps ITS depth at the reference:
                            # pushed harder -> gives way, pushed less -> follows the object
                            if not fg["fresh"] or no_tact:
                                fg["phase"] = "nodata" if not fg["fresh"] else "hold"
                            elif not fg["contact"]:
                                fg["phase"] = "hold"
                            else:
                                if fg["phase"] != "squeeze":
                                    pid_reset(fg)
                                    fg["contact_deg"] = fg["act"]
                                fg["phase"] = "squeeze"
                                v = pid_step(fg)
                                fg["u"] = float(np.clip(fg["u"] + v * rate * dt, 0, fg["u_lim"]))
                        elif (st["mode"] == "GRASP" and st.get("rg") and st["rg"]["fg"] is fg and st["rg"]["step"] == "open"
                              and rg_mode == "loosen"):
                            R_ = st["rg"]
                            fg["phase"] = "regrasp"
                            had = R_.setdefault("had_contact", bool(fg["contact"]))
                            if had and not fg["contact"]:
                                # it must NOT leave the object: contact lost -> straight back
                                R_["step"], R_["abort"] = "back", True
                                if R_.get("b") is not None:
                                    st["rg_revert"][R_["b"]] = R_["prev"]
                                note(f"[REGRASP] ID {fg['id']} lost its contact while loosening -> back at once")
                            elif ((had and fg["d_hat"] <= rg_loosen * st["depth_ref"])
                                  or (not had and abs(fg["load"]) < 0.15) or fg["u"] <= R_["u_to"] + 1e-6):
                                R_["step"], R_["rot_go"] = "rot", True   # light touch reached: turn now
                            else:
                                fg["u"] = max(R_["u_to"], fg["u"] - pre_speed * rate * dt)
                        elif st["mode"] == "GRASP" and st.get("rg") and st["rg"]["fg"] is fg and st["rg"]["step"] == "open":
                            R_ = st["rg"]
                            fg["phase"] = "regrasp"
                            if not fg["contact"] and abs(fg["load"]) < 0.2 and R_.get("u_rel") is None:
                                R_["u_rel"] = fg["u"]           # gel AND link free (an off-pad finger: its
                                                                # load drops): 2 deg more is enough
                                R_["u_to"] = max(R_["u_to"], fg["u"] - 2.0 / abs(span[fg["j"]]))
                            fg["u"] = max(R_["u_to"], fg["u"] - speed * rate * dt)
                            if not fg["contact"] or fg["u"] <= 0.5 * (R_["u0"] + R_["u_to"]):
                                R_["rot_go"] = True             # gel off the object: rotate while opening
                            if fg["u"] <= R_["u_to"] + 1e-6:
                                R_["step"] = "rot"
                        elif st["mode"] == "GRASP" and st.get("rg") and st["rg"]["fg"] is fg and st["rg"]["step"] == "back":
                            R_ = st["rg"]                       # drop guard: back to its holding angle at --fast
                            fg["phase"] = "regrasp"
                            fg["u"] = min(R_["u0"], fg["u"] + fast * rate * dt)
                            if fg["contact"] or fg["u"] >= R_["u0"] - 1e-6:
                                R_["step"] = "close"
                                fg["phase"] = "close"
                        elif st["mode"] == "GRASP" and st.get("rg") and st["rg"]["fg"] is fg and st["rg"]["step"] in ("rot", "prep"):
                            fg["phase"] = "regrasp"                 # waits while its rotation servo turns
                        elif st["mode"] == "GRASP":
                            if not fg["fresh"]:
                                if not (fg.get("gap") and fg["phase"] == "squeeze"):
                                    fg["phase"] = "nodata"     # its sensor is silent: hold
                                # (a squeezing finger keeps its phase through a short gap)
                            elif fg.get("loadlim") and not fg["contact"]:
                                fg["phase"] = "offpad"           # presses off its pad: never closes further,
                                offpad_relax(fg, rate, dt)       # backs off to a light rest
                            elif fg["phase"] in ("open", "close", "miss", "hold", "nodata", "advance", "offpad") and not fg["contact"]:
                                if fg["u"] >= fg["u_max"]:
                                    # taught closed pose reached and the sensor still feels nothing:
                                    # go on forward (slowly) while the load stays light
                                    L = abs(fg["load"])
                                    if fg.get("adv_block") and L < adv_load - adv_hyst:
                                        fg["adv_block"] = False          # load came down (others yielded): go on
                                    elif (not fg.get("adv_block") and L >= adv_load
                                          and not (cmd_v is not None and abs(cmd_v[fg["j"]]) > 0.5 * speed + 5.0)):
                                        fg["adv_block"] = True
                                        if now - fg.get("t_advblk", 0.0) > 3.0:
                                            fg["t_advblk"] = now
                                            note(f"[ADVANCE] ID {fg['id']} paused at {fg['act']:+.1f} deg, load {L:.2f} Nm "
                                                 f"-> touching fingers yield, goes on below {adv_load - adv_hyst:.2f} Nm")
                                    if fg["u"] < fg["u_adv"] - 1e-6 and not fg.get("adv_block"):
                                        if not fg.get("adv_noted"):
                                            fg["adv_noted"] = True
                                            note(f"[ADVANCE] ID {fg['id']} at its closed pose, sensor feels nothing "
                                                 f"-> moving on forward (max {advance:.0f} deg)")
                                        fg["phase"] = "advance"
                                        fg["u"] = min(fg["u_adv"], fg["u"] + adv_speed * rate * dt)
                                        fg["u_lim"] = max(fg["u_lim"], fg["u"])
                                    else:
                                        fg["phase"] = "miss"
                                else:
                                    fg["phase"] = "close"
                                    # once any finger touches, the others keep closing, but slower
                                    sp = search if any(g["phase"] == "squeeze" for g in fingers) else speed
                                    if fg["u"] < fg.get("u_pg", 0.0) and not fg.get("pre") and not fg["contact"]:
                                        # EARLY OBSTACLE (log 18 Nov 17:41: a bigger object under the same
                                        # --object name, ID1 hit it at -60 deg at 45 deg/s -> 0.96 Nm): a load
                                        # above fast_load that is still rising = the object, not the motion
                                        L_ = abs(fg["load"])
                                        rise_ = L_ - fg.get("L_prev_fast", L_)
                                        fg["L_prev_fast"] = L_
                                        if L_ > fast_load and rise_ > 0.04:
                                            ua_ = (fg["act"] - P_open[fg["j"]]) / span[fg["j"]]
                                            fg["u"] = min(fg["u"], max(0.0, ua_))   # stop pushing: back to where it IS
                                            fg["u_pg"] = fg["u"]
                                            for g2 in fingers:            # the others: slow down too (it is there)
                                                if not g2["contact"] and g2["u"] < g2.get("u_pg", 0.0):
                                                    g2["u_pg"] = g2["u"]
                                            note(f"[MOTION] ID {fg['id']} met the object EARLY at {fg['act']:+.1f} deg "
                                                 f"(load {L_:.2f} Nm, rising) -> all fingers slow now (a different / "
                                                 "bigger object than the learned one? use its own --object name)")
                                        else:
                                            sp = fast            # free space before the object: full speed
                                    if fg.get("pre"):
                                        sp = min(sp, pre_speed)  # the gel starts to feel it: arrive gently
                                        if not fg.get("pre_noted"):
                                            fg["pre_noted"] = True
                                            note(f"[TACTILE] ID {fg['id']} gel starts to feel the object "
                                                 f"(depth {fg['depth']:.2f} mm) -> slows to {pre_speed:.0f} deg/s")
                                    if st.get("ml_slow"):
                                        sp *= ml_slow            # ML predicts the touch: arrive gently
                                    if not st.get("base_wait"):
                                        fg["u"] = min(fg["u_max"], fg["u"] + smooth_v(fg, sp, now) * rate * dt)
                            else:
                                if fg["phase"] != "squeeze":
                                    note(f"[CONTACT] ID {fg['id']} ({fg['cam'] or 'load'}) at {fg['act']:+.1f} deg")
                                    if st.get("t_first_touch") is None:
                                        st["t_first_touch"] = now
                                    fg["vd"] = 0.0
                                    if fg["cam"] and not fg.get("ca_saved"):
                                        fg["ca_saved"] = True             # first pad contact of this grasp
                                        ca_save(fg["id"], fg["act"])
                                    pid_reset(fg)
                                    fg["contact_deg"] = fg["act"]
                                fg["phase"] = "squeeze"
                                if no_tact:
                                    continue                     # load fallback: hold at first contact
                                if not fg["contact"] and fg["u"] < fg.get("u_pg", 0.0) and not fg.get("pre") \
                                        and abs(fg["load"]) < grip_load:
                                    fg["phase"] = "close"        # 'squeeze' without any contact in free space
                                    v = 0.0                      # (a load spike): just keep closing normally
                                elif not fg["contact"]:          # lost the contact: close again (to the
                                    v = search                   # closed pose at most, force guard active)
                                    if yield_on and any(g.get("adv_block") and g["phase"] == "miss" for g in fingers):
                                        v = 0.0                  # it made room for a blocked finger: wait, the
                                                                 # object is pushed back onto it
                                    pid_reset(fg)
                                    fg["contact_deg"] = None
                                    if fg["u"] >= fg["u_max"]:
                                        fg["phase"] = "miss"
                                else:
                                    v = pid_step(fg) if independent else coord_v(fg, now)
                                if fg.get("loadlim"):
                                    v = min(v, 0.0)              # pressing off its pad: never closes further
                                # a finger its SENSOR confirms on the object may use the --advance range
                                # (grip + centring); force guard / load stop still apply
                                fg["u"] = float(np.clip(fg["u"] + v * rate * dt, 0,
                                                        fg["u_adv"] if fg["contact"] else fg["u_lim"]))
                    # FORCE GUARD (independent of the tactile sensors): a finger whose servo load is
                    # above --grip-load never closes further; it backs off at --backoff deg/s and its
                    # target never runs ahead of where it actually is
                    if st["mode"] in ("GRASP", "ACTIVE", "HOLD"):
                        for fg in fingers:
                            if fg["act"] is None:
                                continue
                            jj, rate = fg["j"], 1.0 / abs(span[fg["j"]])
                            u_now = (fg["act"] - P_open[jj]) / span[jj]
                            # moving FAST through free space the servo load is mostly its own motion
                            # (0.4-0.6 Nm at 60 deg/s): that is no contact force -> the grip guard
                            # waits for the slow part (the hard --load-stop stays active everywhere)
                            # free zone = before the pre-grasp angle, nothing felt: the servo's own
                            # acceleration load is no contact; the guard only acts near the hard limit
                            moving_free = (not fg["contact"] and not fg.get("pre") and fg["phase"] == "close"
                                           and fg["u"] < fg.get("u_pg", 0.0) + 2.0 * rate
                                           and abs(fg["load"]) < 0.9 * max(st["load_stop"], grip_load + 0.1))
                            if abs(fg["load"]) > grip_load and not moving_free:
                                fg["u"] = max(0.0, min(fg["u"], u_now) - backoff * rate * dt)
                                if not fg.get("guard") and now - fg.get("t_guard", 0.0) > 2.0:
                                    fg["t_guard"] = now
                                    note(f"[GUARD] ID {fg['id']} load {abs(fg['load']):.2f} Nm > {grip_load:.2f}: backing off")
                                if not fg.get("guard") and st["mode"] == "GRASP" and fg["contact"]:
                                    # the grip asks for more depth than the load limit allows: the
                                    # reachable depth IS the grip (no push / guard / push cycle)
                                    gl = [t_ for t_ in fg.get("guard_t", []) if now - t_ < 4.0] + [now]
                                    fg["guard_t"] = gl
                                    if len(gl) >= 2:
                                        d_ok = float(np.mean([g["d_hat"] for g in fingers if g["contact"]]))
                                        new = max(0.12, 0.6 * ref0, min(st["depth_ref"], 0.95 * d_ok))
                                        if new < st["depth_ref"] - 0.005:
                                            st["depth_ref"] = new
                                            st["ref_base"] = min(st.get("ref_base", new), new)
                                            fg["guard_t"] = []
                                            note(f"[GUARD] load limit reached again (ID {fg['id']}) -> grip set to the "
                                                 f"depth this object allows: {new:.2f} mm")
                                fg["guard"] = True
                                if fg["phase"] == "advance":          # loaded while advancing: pause there
                                    fg["phase"], fg["adv_block"] = "miss", True
                                if fg["phase"] == "close":            # pressing on something the sensor did not see
                                    fg["phase"] = "squeeze"
                                    fg["contact_deg"] = fg["act"]

                            else:
                                fg["guard"] = False
                            if (not fg["contact"] and not fg.get("pre") and fg["phase"] in ("miss", "squeeze") and abs(fg["load"]) > 0.3
                                    and now - fg.get("t_offpad", 0.0) > 5.0):
                                fg["t_offpad"] = now
                                note(f"[WARN] ID {fg['id']} presses with {abs(fg['load']):.2f} Nm but its sensor feels "
                                     f"nothing: the object touches the finger OFF the gel pad")
                            # never command more than 3 deg ahead of the actual position in the closing direction
                            if fg["contact"] or fg.get("pre") or fg["u"] >= fg.get("u_pg", 0.0):
                                fg["u"] = min(fg["u"], u_now + ahead * rate)     # near the object: <= --ahead deg ahead
                            else:
                                fg["u"] = min(fg["u"], u_now + 12.0 * rate)      # free space: smooth_v slows first
                    if st["mode"] == "GRASP":
                        ph = [fg["phase"] for fg in fingers]
                        if all(p == "squeeze" for p in ph):
                            st["msg"] = "all fingers in contact: holding depth " + f"{st['depth_ref']:.2f} mm"
                        elif all(p in ("squeeze", "miss") for p in ph) and "miss" in ph:
                            st["msg"] = "finger(s) " + ",".join(str(fg["id"]) for fg in fingers
                                                                if fg["phase"] == "miss") + " closed without contact"
                        elif "nodata" in ph:
                            st["msg"] = "no data from " + ",".join(str(fg["cam"]) for fg in fingers
                                                                   if fg["phase"] == "nodata") + " -> that finger holds"
                    if st["mode"] == "OPEN" and st.get("gs") is None and all(fg["u"] <= 0 for fg in fingers) \
                            and np.all(np.abs(cmd - P_open) < 0.5):
                        st["mode"], st["msg"] = "IDLE", "open. g = grasp"
                        st["depth_ref"] = ref0
                    # target pose -> ramp the command (each joint <= speed deg/s)
                    tgt = P_open.copy() + (B["off"] if (use_base or use_rg) else 0.0)
                    for fg in fingers:
                        tgt[fg["j"]] = (P_open[fg["j"]] if fg.get("parked")
                                        else P_open[fg["j"]] + fg["u"] * span[fg["j"]])
                    GS = st.get("gs")
                    if GS is not None:                          # grip-type change, staged (see switch_grip)
                        if st["mode"] != "OPEN":
                            st["gs"] = None
                        else:
                            rj_ = [j for j in range(N) if j not in moving]
                            if GS["phase"] in ("spread", "turn", "blocked"):
                                for j_, a_ in GS["safe"].items():
                                    tgt[j_] = a_
                            if GS["phase"] in ("spread", "blocked"):
                                for j_ in rj_:
                                    tgt[j_] = GS.get("hold", {}).get(j_, cmd[j_])
                                if GS["phase"] == "spread":
                                    GS.setdefault("hold", {j_: float(cmd[j_]) for j_ in rj_})
                                    if all(abs(cmd[j_] - a_) < 0.5 for j_, a_ in GS["safe"].items()):
                                        GS["phase"] = "turn"
                                        note("[GRIP] fingers fully open -> the pads turn now")
                            elif GS["phase"] == "turn":
                                hit = [j_ for j_ in rj_ if st["servo"][j_][0] is not None
                                       and abs(st["servo"][j_][1]) > gs_load and abs(tgt[j_] - cmd[j_]) > 0.3]
                                GS["n_load"] = GS["n_load"] + 1 if hit else 0
                                if GS["n_load"] >= 3:                # collision: back off 4 deg and hold there
                                    GS["phase"] = "blocked"
                                    GS["hold"] = {j_: float(cmd[j_] - (4.0 * np.sign(tgt[j_] - cmd[j_]) if j_ in hit else 0.0))
                                                  for j_ in rj_}
                                    st["msg"] = ("grip change BLOCKED: ID" + ",".join(str(j_ + 1) for j_ in hit)
                                                 + " pushes on something while turning -> held. Clear it, choose the grip again")
                                    note("[GRIP] " + st["msg"] + " (loads " + ", ".join(
                                        f"ID{j_ + 1} {abs(st['servo'][j_][1]):.2f} Nm" for j_ in hit) + ")")
                                    PSET[0] = st["pset"] = "?"
                                elif all(abs(cmd[j_] - P_open[j_]) < 0.5 for j_ in rj_):
                                    GS["phase"] = "close"
                                    note("[GRIP] pads turned -> fingers to the open pose")
                            if GS["phase"] == "close":
                                st["gs"] = None
                    tgt = np.clip(tgt, -LIM, LIM)
                    # trapezoidal velocity per joint: accelerate / brake with --accel, cruise at the
                    # speed the target moves with (fast in free space), stop exactly on the target
                    if cmd_v is None or len(cmd_v) != len(cmd):
                        cmd_v = np.zeros(len(cmd))
                    vlim = np.full(len(cmd), max(speed, squeeze, v_max, base_speed))
                    if st.get("gs") is not None:
                        for j_ in range(N):
                            if j_ not in moving:
                                vlim[j_] = gs_speed
                    for fg in fingers:
                        if st["mode"] == "OPEN":
                            vlim[fg["j"]] = fast
                        elif fg["u"] < fg.get("u_pg", 0.0) and not fg["contact"]:
                            # the approach slows down over the last fast_ramp deg before the pre-grasp angle
                            # (an object bigger than the learned one is met there: arrive at <= 20 deg/s)
                            togo_ = abs(fg.get("u_pg", 0.0) - fg["u"]) * abs(span[fg["j"]])
                            vlim[fg["j"]] = min(fast, max(fast_min, fast * togo_ / max(1.0, fast_ramp)))
                    d_ = tgt - cmd
                    v_des = np.sign(d_) * np.minimum(vlim, np.sqrt(2.0 * accel * np.abs(d_)))
                    cmd_v = cmd_v + np.clip(v_des - cmd_v, -accel * dt, accel * dt)
                    nxt = cmd + cmd_v * dt
                    over = np.sign(tgt - nxt) != np.sign(d_)               # would pass the target
                    nxt[over] = tgt[over]
                    cmd_v[over] = 0.0
                    cmd = nxt
                    link.send([math.radians(c) for c in cmd])
                    t_next = now + TICK
                    st["sub"] = (now, cmd.copy(), cmd_v.copy(), tgt.copy())
                elif (st.get("sub") is not None and sub_hz > 0 and now - st.get("t_sub", 0.0) >= 1.0 / sub_hz
                      and st["mode"] in ("OPEN", "GRASP") and not any(g_["contact"] for g_ in fingers)):
                    # SMOOTH SERVOS: between the 20 Hz control ticks the command moves on along the
                    # current velocity (never past the target), sent at --servo-hz -> no 20 Hz steps
                    t0_, c0_, v0_, g0_ = st["sub"]
                    pos_ = c0_ + v0_ * min(now - t0_, TICK)
                    ov_ = np.sign(g0_ - pos_) != np.sign(g0_ - c0_)
                    pos_[ov_] = g0_[ov_]
                    link.send([math.radians(c) for c in pos_])
                    st["t_sub"] = now
        for fg in fingers:
            fg["cmd_deg"] = float(cmd[fg["j"]]) if (cmd is not None and sending) else None
            fg["tgt_deg"] = float(P_open[fg["j"]] + fg["u"] * span[fg["j"]]) if sending else None
            fg["u_cmd"] = (float(np.clip((cmd[fg["j"]] - P_open[fg["j"]]) / span[fg["j"]], 0, 1))
                           if cmd is not None else 0.0)

        if log:
            log.row(now, st, fingers, cmd if sending else None, sending, notes)
            notes.clear()
            if ml is not None:
                ml.send(now - log.t0, log.last_row)
        opt_step_fn(now)                                 # before the ML: a predicted slip is the onset
        wrist_step(now)
        tactile_grip(now)
        hold_check(now)
        refine_step(now, TICK)
        aref_ctl(now)
        rebase_check(now)
        regrasp_check(now)
        steady_check(now)
        if ml is not None:
            ml_step(now)
        if sensor and not sensor.alive() and not st.get("sensor_dead"):
            st["sensor_dead"] = True
            stop(f"sensor program ended (exit {sensor.p.returncode}) -> not sending")
        # ---- terminal log: phase / mode / message changes at once, full status every log_dt ----
        tt = now - t0
        if st["mode"] != last_mode:
            print(f"[{tt:7.2f}s] MODE {last_mode} -> {st['mode']}")
            last_mode = st["mode"]
        if st["msg"] != last_msg and st["msg"]:
            print(f"[{tt:7.2f}s] MSG  {st['msg']}")
            last_msg = st["msg"]
        for fg in fingers:
            if last_phase.get(fg["id"]) != fg["phase"]:
                print(f"[{tt:7.2f}s] ID{fg['id']} {last_phase.get(fg['id'], '-')} -> {fg['phase']}"
                      f"  act {fg['act'] if fg['act'] is None else round(fg['act'], 1)}"
                      f"  depth {fg['depth']:.2f} mm  ({fg['cam']})")
                last_phase[fg["id"]] = fg["phase"]
        if now - t_log >= log_dt:
            t_log = now
            parts = []
            for fg in fingers:
                a = "  ERR " if fg["act"] is None else f"{fg['act']:+6.1f}"
                sc = "   -  " if fg["cmd_deg"] is None else f"{fg['cmd_deg']:+6.1f}"
                tg = "   -  " if fg["tgt_deg"] is None else f"{fg['tgt_deg']:+6.1f}"
                cam = f"{fg['cam'] or '-'}" + (f"@{fg['fps']:.0f}" if fg["fresh"] else "@--")
                parts.append(f"ID{fg['id']} {('yld' if fg.get('yield') and fg['phase'] == 'squeeze' else fg['phase'][:4]):4s} act{a} sent{sc} tgt{tg} "
                             f"L{fg['load']:+.2f} d{fg['d_hat']:.2f}{'*' if fg['contact'] else ' '}{'~' if fg['predicted'] else ' '}"
                             f"v{fg['pid_v']:+.1f} I{fg['pid_i']:+.3f} sh{fg.get('sx_f', 0.0):+.1f},{fg.get('sy_f', 0.0):+.1f} {cam}")
            others = " ".join(f"ID{i + 1}{a:+.1f}" if a is not None else f"ID{i + 1}ERR"
                              for i, (a, _) in enumerate(st["servo"]) if i not in [fg["j"] for fg in fingers])
            mlp = st.get("ml_p") or {}
            O = st.get("opt") or {}
            sym = st.get("sym")
            tg_ = st.get("tg") or {}
            sym_txt = (f"TGRIP +{100 * tg_.get('need', 0.0):.0f}% | " if st["mode"] in ("GRASP", "HOLD") and use_tg else "")
            sym_txt += (f"SPREAD ID1-3 {sym[0]:.1f}/{stop_spread:.0f} ID4-6 {sym[1]:.1f}/{stop_spread_rot:.0f} | "
                       if sym and st["mode"] == "GRASP" and steady_on else "")
            ml_txt = sym_txt + ((f"OPT {O['phase']}" + (f" best{O['best']:.3f}" if O.get("best") else "") + " | ") if O else "")
            Wd = st.get("wrist") or {}
            if Wd.get("cal") and Wd.get("zeroed") and not Wd.get("cal_phase"):
                ml_txt += ((f"WRIST {Wd['tau_px']:+.2f}px" + (f"={Wd['tau_nmm']:+.0f}Nmm" if Wd["tau_nmm"] else "")
                            + (f" {Wd['dir_name']}" if Wd["dir_name"] else "") + (" ROT-SLIP" if Wd["rot_slip"] else "")
                            + (" mixed" if Wd["active"] and not Wd["pure"] else "")) if Wd.get("valid")
                           else f"WRIST off ({Wd.get('why', '')})") + " | "
            ml_txt += ("ML contact{:.2f} lose{:.2f} slip{:.2f} over{:.2f} | ".format(*(mlp.get(k, 0.0) for k in
                      ("y_contact_soon", "y_lose_contact_soon", "y_slip_soon", "y_overload_soon"))) if mlp else "")
            if use_base and base_ids:
                others = ((f"CTR {'ok' if st['ctr_ok'] else 'move'} " + " ".join(f"ID{g['id']}{g.get('ctr', 0.0):+.1f}" for g in fingers) + " | ")
                          if st.get("ctr_ok") is not None else "") + (f"BASE {B['phase']} " + (f"|e|{B.get('pid_e', 0.0):.3f} " if B['phase'] == "track" else "") + " ".join(f"ID{b + 1}{st['servo'][b][0]:+.1f}({B['off'][b]:+.1f})"
                                                          if st['servo'][b][0] is not None else f"ID{b + 1}ERR"
                                                          for b in base_ids))
            print(f"[{tt:7.2f}s] {st['mode']:7s} ref{st['depth_ref']:.2f} | " + ml_txt + " | ".join(parts)
                  + (f" | {others}" if others else ""), flush=True)

        TS = twin_state()
        SO = st["shapeobj"]
        # PERCEPTION at <= 10 Hz (CAD poses, camera orientation, object shape): the control loop keeps its rate
        perc = now - st.get("t_perc", -9.0) >= 0.1
        if perc:
            st["t_perc"] = now
        cad_cache = st.setdefault("cad_cache", {})
        if SO.G.model is not None and not perc:
            u_tw = 1.0 / 60.0
            TS["geom"] = dict(model=True, u=u_tw, z0=-PALM_Z * u_tw, pad_w=SO.G.pad_w, pad_h=SO.G.pad_h)
            for f_ in TS["fingers"]:
                if f_["id"] in cad_cache and f_.get("flex_deg") is not None:
                    f_["cad"] = cad_cache[f_["id"]]
        elif SO.G.model is not None:                         # the real linkage: every joint point for the twin
            u_tw = 1.0 / 60.0
            TS["geom"] = dict(model=True, u=u_tw, z0=-PALM_Z * u_tw, pad_w=SO.G.pad_w, pad_h=SO.G.pad_h)
            lay_ = TS.get("layout") or [90, 210, 330]
            for k_, f_ in enumerate(TS["fingers"]):
                if f_.get("flex_deg") is None:
                    continue
                F_ = SO.G.model.finger(f_["id"], f_["flex_deg"], lay_[k_ % len(lay_)], f_.get("rot_deg") or 0.0)
                r1 = lambda a_: [round(float(x_), 1) for x_ in a_]
                f_["cad"] = dict(pts={kk: r1(vv) for kk, vv in F_["pts"].items()},
                                 pad=[r1(F_["pad"][0]), [round(float(x_), 3) for x_ in F_["pad"][1]],
                                      [round(float(x_), 3) for x_ in F_["pad"][2]],
                                      [round(float(x_), 3) for x_ in F_["pad"][3]]],
                                 tip=[r1(c_) for c_ in F_["tip"]], base=[r1(c_) for c_ in F_["base"]],
                                 dcrank=float(F_["dcrank"]))
                cad_cache[f_["id"]] = f_["cad"]
        else:
            u_tw = 0.82 / SO.G.palm_r                        # twin units per mm (finger base radius = 0.82)
            TS["geom"] = dict(palm_r=SO.G.palm_r, finger_l=SO.G.finger_l, u=u_tw)
            for f_ in TS["fingers"]:                         # the twin uses the same kinematics as the estimate
                if f_.get("flex_deg") is not None:
                    f_["phi_deg"] = round(SO.G.phi(f_["id"], f_["flex_deg"]), 2)
                    f_["len"] = round(SO.G.finger_l * u_tw + 0.187, 4)
        # CAMERA-ON-PAD ORIENTATION (Bayesian): every frame with whole contacts on >= 2 pads is evidence
        CB = st["orient"]
        if perc and SO.G.model is not None and st["mode"] in ("GRASP", "HOLD", "ACTIVE"):
            ev_ = []
            for f_ in TS["fingers"]:
                g_ = next((g for g in fingers if g["id"] == f_["id"]), None)
                gl_ = g_.get("grid_last") if g_ else None
                if (f_.get("cad") and g_ and g_["contact"] and g_["fresh"] and gl_ and not g_.get("offpad")
                        and time.monotonic() - gl_[1] < 1.0):
                    gd_ = twin_view.decode_grid(gl_[0])
                    if gd_ is not None:
                        _, n_, u_, v_ = f_["cad"]["pad"]
                        ev_.append(dict(id=f_["id"], grid=gd_, n=n_, u=u_, v=v_,
                                        cell_mm=0.5 * (SO.G.pad_w / gd_.shape[1] + SO.G.pad_h / gd_.shape[0])))
            if len(ev_) >= 2:
                CB.update(ev_)
        cmap = CB.map() if SO.G.model is not None else {}

        def to_pad_(fid, gd):                            # an image-frame gel map -> the pad frame
            return cam_to_pad(gd, cmap[fid]) if (gd is not None and fid in cmap) else gd
        if cmap:                                         # the twin shows the gel maps the right way round
            for f_ in TS["fingers"]:
                if f_["id"] in cmap and f_.get("grid"):
                    gd_ = twin_view.decode_grid(f_["grid"])
                    if gd_ is not None:
                        f_["grid"] = twin_view.encode_grid(to_pad_(f_["id"], gd_))
        # OBJECT TILT (object_tilt.py): long axis of every touching pad's contact patch vs. its zero
        TO = st["tiltobj"]
        for fid_ in cmap:                                # these cameras' maps are in the pad frame already
            TO.map[fid_] = (1.0, 0.0)
        grids_ = {}
        for g in fingers:
            gl_ = g.get("grid_last")
            m_ = (g.get("raw") or {}).get("msg") or {}
            good_ = (not g.get("loadlim") and not g.get("offpad") and float(m_.get("area_frac", 0.0)) >= 0.05
                     and abs(float(m_.get("cx", 0.0))) <= 0.5 and abs(float(m_.get("cy", 0.0))) <= 0.5)
            # (log 18 Nov 17:20: ID1 at its pad edge / load-limited -> its cut-off patch swung the tilt 60 deg)
            if g["contact"] and g["fresh"] and gl_ and time.monotonic() - gl_[1] < 1.0 and good_:
                grids_[g["id"]] = to_pad_(g["id"], twin_view.decode_grid(gl_[0]))
        if grids_:
            st["tiltinfo"] = TO.update(now, grids_, TS)          # all pads fused in ONE 3-D hand frame
            if st["mode"] == "HOLD" and not TO.zero and not st.get("tilt_auto"):
                st["tilt_auto"] = TO.zero_now("HOLD reached: the object as grasped = straight")
        else:
            st["tiltinfo"] = dict(valid=False, deg=None, spread=0.0, zeroed=bool(TO.zero), pads={})
        TS["tilt"] = st["tiltinfo"]
        SO = st["shapeobj"]
        gall_ = {}
        for g in (fingers if perc else []):                  # every touching pad's gel map (shape + size)
            gl_ = g.get("grid_last")
            # every touching pad's gel goes to the shape (OFF-PAD is a CONTROL flag - with a high depth-ref it
            # marks pads that do touch the object, 4 Dec 03:13: ID2 / ID3 excluded -> 'pad edges only')
            if g["fresh"] and gl_ and time.monotonic() - gl_[1] < 0.5:     # every fresh gel map (shape decides)
                gall_[g["id"]] = to_pad_(g["id"], twin_view.decode_grid(gl_[0]))
        ti_ = st["tiltinfo"]
        # the CAD pads are fed to the tilt fusion too (it reads f["cad"]); the shape uses its own patch axes
        # + the camera-on-pad map the tilt learned
        if perc:
            st["shapeinfo"] = SO.update(now, TS, gall_, ti_.get("axis") if ti_.get("valid") and SO.G.model is None else None,
                                        theta_map=st["tiltobj"].map,
                                        learn=st["mode"] in ("GRASP", "HOLD"))   # no memory while opening / released   # (identity for the Bayes-mapped cameras)
        TS["shape"] = st.get("shapeinfo") or {}
        ann_ = SO.announce(st["mode"])
        if ann_:
            note(ann_)
        if twin_udp is not None:
            try:
                twin_sock.sendto(json.dumps(TS).encode(), twin_udp)
            except (OSError, TypeError, ValueError) as e_:
                if not st.get("twin_err"):
                    st["twin_err"] = True
                    note(f"[TWIN] udp send failed: {e_}")
        if not st.get("hist_t") or now - st["hist_t"] >= 0.05:
            st["hist_t"] = now
            st.setdefault("hist", collections.deque(maxlen=700)).append(
                (now, [g["depth"] for g in fingers], [g["load"] for g in fingers]))
        st["grip_load"] = grip_load
        if emb_flag[0]:                                            # a new camera panel (receiver thread)
            emb_flag[0] = False
            st["emb_new"], st["emb_t"] = True, now
        st["loop_n"] = st.get("loop_n", 0) + 1
        gui_now_ = now - st.get("gui_t", 0.0) >= 1.0 / gui_hz   # the screen at --gui-hz; control runs every loop
        if gui_now_:
            st["gui_t"] = now
            t_gui0_ = time.perf_counter()
            st["gui_h"] = (0 if two_panel else int(canvas_wh[1] * 900 / ctrl_w) if screen_layout
                           else 700 if twin_mode == "side" else 560)   # two panels: compact, no history graphs
            panel = draw(st, fingers)
            if st["twin_view"].pop("dirty", False):
                st["twin_t"] = 0.0          # the 3-D mouse moved the view: redraw now (keep the old image meanwhile)
            if screen_layout and two_panel:
                # TWO HALVES (default): LEFT = digital twin (3-D hand) over the control panel,
                #                       RIGHT = the cameras + their sliders, as big and sharp as fits
                CW_, CH_ = canvas_wh
                R_ = cam_w if any(a.startswith("--cam-w=") for a in args) else (CW_ - 6) // 2
                L_ = CW_ - R_ - 6
                cs_ = min(L_ / panel.shape[1], CH_ * 0.40 / panel.shape[0])   # the control panel: <= 40 % height
                ctl_ = cv2.resize(panel, (max(1, int(panel.shape[1] * cs_)), max(1, int(panel.shape[0] * cs_))),
                                  interpolation=cv2.INTER_AREA)
                ctl_h_ = ctl_.shape[0]
                tw_h_ = CH_ - ctl_h_ - 4
                if twin_proc[0] is None:
                    twin_proc[0] = twin_view.TwinProc(note)            # the 3-D twin drawn in its own process
                got_ = twin_proc[0].poll()
                if got_ is not None:
                    st["twin_img"], st["prof_twin"] = got_[0], got_[2]
                    st["twin_view"]["_box"] = got_[1]
                if now - st.get("twin_t", 0.0) >= 1.0 / max(1.0, twin_hz) and twin_proc[0].request(TS, L_, tw_h_,
                                                                                                    st["twin_view"]):
                    st["twin_t"] = now
                if st.get("twin_img") is None:
                    st["twin_img"] = np.full((tw_h_, L_, 3), (34, 28, 26), np.uint8)
                elif st["twin_img"].shape[:2] != (tw_h_, L_):
                    st["twin_img"] = cv2.resize(st["twin_img"], (L_, tw_h_))
                canvas = np.full((CH_, CW_, 3), (34, 28, 26), np.uint8)
                canvas[:tw_h_, :L_] = st["twin_img"][:tw_h_, :L_]
                st["mouse3d"].x_off = 0
                canvas[tw_h_:tw_h_ + 4, :L_] = (20, 16, 15)
                cx_ = (L_ - ctl_.shape[1]) // 2
                canvas[tw_h_ + 4:tw_h_ + 4 + ctl_h_, cx_:cx_ + ctl_.shape[1]] = ctl_
                st["ctrl_scale"], st["ctrl_off"] = cs_, (cx_, tw_h_ + 4)
                x_ = L_ + 6
                # the camera panel: trimmed + resized ONLY when a new one arrived (cached between frames)
                if emb_img[0] is not None and (st.pop("emb_new", False) or st.get("emb_R") != (R_, CH_)
                                               or st.get("emb_cache") is None):
                    e_ = emb_img[0]
                    sm_ = e_[::4, ::4].astype(np.int16)             # empty bottom: found on a 1/4 sample
                    rows_ = np.where(np.abs(sm_ - sm_[-1:]).max(axis=(1, 2)) > 12)[0]
                    if len(rows_):
                        e_ = e_[:min(e_.shape[0], 4 * rows_[-1] + 8)]
                    sc_ = min(R_ / e_.shape[1], CH_ / e_.shape[0])
                    ew_, eh_ = max(1, int(e_.shape[1] * sc_)), max(1, int(e_.shape[0] * sc_))
                    st["emb_cache"] = (gpu_resize(e_, (ew_, eh_)), sc_)
                    st["emb_R"] = (R_, CH_)
                if st.get("emb_cache") is not None:
                    e_ = st["emb_cache"][0]
                    eh_, ew_ = e_.shape[:2]
                    xe_ = x_ + (R_ - ew_) // 2
                    canvas[:eh_, xe_:xe_ + ew_] = e_
                    if now - st.get("emb_t", now) > 2.0:          # the panel stopped updating: say so
                        cv2.putText(canvas, f"CAMERA PANEL NOT UPDATING ({now - st['emb_t']:.0f} s) - see the "
                                    "[SENSOR] lines", (xe_ + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (70, 70, 235),
                                    2, cv2.LINE_AA)
                else:
                    cv2.putText(canvas, "waiting for the cameras ...", (x_ + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (150, 150, 150), 1, cv2.LINE_AA)
                canvas[:, L_:L_ + 6] = (20, 16, 15)
                panel = canvas
            elif screen_layout:
                # THREE PANELS ON ONE SCREEN (--canvas=1920x1080): [control panel (scaled) | digital twin | cameras]
                CW_, CH_ = canvas_wh
                cs_ = ctrl_w / panel.shape[1]
                st["ctrl_scale"] = cs_
                ctl_ = cv2.resize(panel, (ctrl_w, max(1, int(panel.shape[0] * cs_))), interpolation=cv2.INTER_AREA)
                tw_w_ = CW_ - ctrl_w - cam_w - 12
                if (st.get("twin_img") is None or st["twin_img"].shape[1] != tw_w_
                        or now - st.get("twin_t", 0.0) >= 1.0 / max(1.0, twin_hz)):
                    st["twin_t"] = now
                    st["twin_img"] = twin_view.render(TS, tw_w_, CH_, st["twin_view"])
                canvas = np.full((CH_, CW_, 3), (34, 28, 26), np.uint8)
                h_ = min(CH_, ctl_.shape[0])
                canvas[:h_, :ctrl_w] = ctl_[:h_]
                x_ = ctrl_w + 6
                tw_ = st["twin_img"][:CH_, :tw_w_]
                canvas[:tw_.shape[0], x_:x_ + tw_.shape[1]] = tw_
                st["mouse3d"].x_off = x_
                x_ += tw_w_ + 6
                if emb_img[0] is not None:
                    e_ = emb_img[0]
                    sc_ = min(cam_w / e_.shape[1], CH_ / e_.shape[0])
                    e_ = cv2.resize(e_, (max(1, int(e_.shape[1] * sc_)), max(1, int(e_.shape[0] * sc_))),
                                    interpolation=cv2.INTER_AREA)
                    canvas[:e_.shape[0], x_:x_ + e_.shape[1]] = e_
                else:
                    cv2.putText(canvas, "waiting for the cameras ...", (x_ + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (150, 150, 150), 1, cv2.LINE_AA)
                canvas[:, ctrl_w:ctrl_w + 6] = (20, 16, 15)
                canvas[:, x_ - 6:x_] = (20, 16, 15)
                panel = canvas
            else:
                st["ctrl_scale"] = 1.0
                if twin_mode in ("side", "window") and (st.get("twin_img") is None
                                                        or now - st.get("twin_t", 0.0) >= 1.0 / max(1.0, twin_hz)):
                    st["twin_t"] = now                                 # the twin is redrawn at --twin-hz
                    st["twin_img"] = twin_view.render(TS, twin_w, max(panel.shape[0], 700), st["twin_view"])
                if twin_mode == "side":
                    tw_ = st["twin_img"]
                    if panel.shape[0] < tw_.shape[0]:
                        panel = np.vstack([panel, np.full((tw_.shape[0] - panel.shape[0], panel.shape[1], 3),
                                                          (34, 28, 26), np.uint8)])
                    st["mouse3d"].x_off = panel.shape[1] + 6           # the twin starts right of the panel
                    panel = np.hstack([panel, np.full((panel.shape[0], 6, 3), (20, 16, 15), np.uint8), tw_])
                elif twin_mode == "window":
                    cv2.imshow("digital twin", st["twin_img"])
                if emb_img[0] is not None:
                    e_ = emb_img[0]
                    sc_ = min(panel.shape[0] / e_.shape[0], emb_w / e_.shape[1])
                    e_ = cv2.resize(e_, (max(1, int(e_.shape[1] * sc_)), max(1, int(e_.shape[0] * sc_))),
                                    interpolation=cv2.INTER_AREA)
                    if e_.shape[0] < panel.shape[0]:
                        e_ = np.vstack([e_, np.full((panel.shape[0] - e_.shape[0], e_.shape[1], 3), (34, 28, 26), np.uint8)])
                    panel = np.hstack([panel, np.full((panel.shape[0], 6, 3), (20, 16, 15), np.uint8), e_])
            # FIT THE SCREEN: the window keeps the canvas' aspect and is sized to the screen (--screen=WxH)
            if st.get("fit_shape") != panel.shape[:2]:
                st["fit_shape"] = panel.shape[:2]
                sw_, sh_ = screen_wh
                sc_ = min(1.0, (sw_ - 20) / panel.shape[1], (sh_ - 90) / panel.shape[0])
                try:
                    if "--fullscreen" in args:
                        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    else:
                        cv2.resizeWindow(WIN, int(panel.shape[1] * sc_), int(panel.shape[0] * sc_))
                        cv2.moveWindow(WIN, 0, 30)
                except cv2.error:
                    pass
            t_sh_ = time.perf_counter()
            cv2.imshow(WIN, panel)
            t_end_ = time.perf_counter()
            P_ = st.setdefault("gprof", dict(n=0, gui=0.0, show=0.0, t=now))
            P_["n"] += 1
            P_["gui"] += 1000 * (t_end_ - t_gui0_)
            P_["show"] += 1000 * (t_end_ - t_sh_)
            if now - P_["t"] >= 5.0:                               # GUI cost, every 5 s in the terminal
                note(f"[GUI] screen {P_['n'] / (now - P_['t']):.1f} fps, {P_['gui'] / P_['n']:.0f} ms per frame "
                     f"(imshow {P_['show'] / P_['n']:.0f} ms, twin {st.get('prof_twin', 0.0):.0f} ms) | "
                     f"CONTROL LOOP {st.get('loop_n', 0) / (now - P_['t']):.0f} Hz")
                st["gprof"] = dict(n=0, gui=0.0, show=0.0, t=now)
                st["loop_n"] = 0
        if hros is not None and now - st.get("t_ros", 0.0) >= 1.0 / ros_hz:
            st["t_ros"] = now
            hros.publish(TS, twin_view.decode_grid)
        if not st.get("mouse3d_on"):
            try:                                                   # after the first imshow (Qt needs the window)
                cv2.setMouseCallback(WIN, on_mouse)
                if twin_mode == "window":
                    cv2.setMouseCallback("digital twin", st["mouse3d"])
                st["mouse3d_on"] = True
            except cv2.error:
                pass
        while clicks:
            switch_grip(clicks.pop(0))
        if not st.get("grip_seen") and base_ids and all(st["servo"][b][0] is not None for b in base_ids) \
                and st["mode"] == "IDLE" and not opt(args, "poses", "", str):   # --poses given: that one
            st["grip_seen"] = True                               # which grip type are the pads at NOW?
            best_ = None
            for nm_, (_, Po_, _) in pose_sets().items():
                e_ = max(abs(st["servo"][b][0] - Po_[b]) for b in base_ids)
                if e_ < 8.0 and (best_ is None or e_ < best_[1]):
                    best_ = (nm_, e_)
            if best_ and best_[0] != PSET[0]:
                note(f"[GRIP] the pads are at the '{best_[0]}' pose -> grip type {best_[0]} (click another to change)")
                switch_grip(best_[0])
        k = cv2.waitKey(max(1, int(1000 * (1.0 / loop_hz - (time.monotonic() - now))))) & 0xFF
        if 65 <= k <= 90:                                          # CAPS LOCK / Shift: G = g, O = o, ...
            k += 32
        if k in keyname:
            notes.append(f"key {keyname[k]}")
        if k in (ord("q"), 27):
            stop("quit")
            break
        if emb_sock is not None and k in (ord("r"), ord("d"), ord("a"), ord("x"), ord("f"), ord("s")):
            try:                                                   # sensor keys (one window): r reset, d ROI,
                rs_sock.sendto(f"key {chr(k)}".encode(), ("127.0.0.1", 9871))   # a arrows, x detail, f refine,
            except OSError:                                        # s snapshot
                pass
        far_rot = [b for b in base_ids if st["servo"][b][0] is not None
                   and abs(st["servo"][b][0] - (P_open[b] + B["off"][b])) > 10.0] if base_ids else []
        if k in (ord("g"), ord("a")) and far_rot and st["mode"] in ("IDLE", "OPEN", "STOPPED") \
                and st.get("gs") is None:
            # log 18 Nov 14:21: the pads were still at the parallel pose, grip type circular -> the rotation
            # joints turned while the fingers closed. Now: turn them SAFELY first (fingers open), then g again
            note("[GRIP] the pads are not at the '" + PSET[0] + "' pose (" + ", ".join(
                f"ID{b + 1} {st['servo'][b][0]:+.1f} -> {P_open[b] + B['off'][b]:+.1f}" for b in far_rot)
                 + ") -> turning them safely first; press g again when IDLE")
            switch_grip(PSET[0], force=True)
            k = -1
        if k in (ord("g"), ord("a")):
            if tact and not any(fg["fresh"] for fg in fingers) and not together:
                assign_cams()
            if tact and not tact.snapshot()[0]:
                st["msg"] = "no tactile data: start the sensors with --udp (or use --no-tactile)"
            else:
                if not sending or st["mode"] in ("IDLE", "OPEN", "STOPPED"):
                    assign_cams()
                    time.sleep(0.15)                     # one fresh message per camera
                    cur, _ = tact.snapshot() if tact else ({}, [])
                    for fg in fingers:
                        fg["raw"] = (cur.get(fg["cam"]) if not together
                                     else (max(cur.values(), key=lambda r: r["depth"]) if cur else None))
                        fg["contact"] = False
                    tare()
                for fg in fingers:
                    fg["phase"] = "open"
                base_reset()
                slow = [f"{fg['cam']} {fg['fps']:.0f} fps" for fg in fingers if fg["fresh"] and 0 < fg["fps"] < min_fps]
                if log:
                    log.start_episode(time.monotonic(), dict(st, mode="GRASP" if k == ord("g") else "ACTIVE"))
                    note(f"[EPISODE] {log.n_ep} started" + (f" (object {obj_name})" if obj_name else "")
                         + " - label it with 1 success / 0 fail / 2 slip-drop")
                st["wr_zeroed_ep"] = False
                if wrist is not None and wrist.b is not None:
                    wrist.unzero("new grasp")
                st["tiltobj"].reset()                            # tilt: zero again at this grasp's HOLD
                st["tilt_auto"] = False
                if k == ord("g"):
                    start("GRASP", f"each finger closes at {speed:.0f} deg/s until its sensor touches")
                else:
                    start("ACTIVE", "fingers stay; touch a sensor: that finger keeps the reference depth")
                if slow:
                    st["msg"] = "WARNING low fps: " + ", ".join(slow) + " -> USB bandwidth (own port per Zero)"
                    note("[WARN] " + st["msg"])
        elif k in (ord("1"), ord("0"), ord("2")) and log and log.ep is not None:
            lab = {ord("1"): "success", ord("0"): "fail", ord("2"): "slip"}[k]
            log.set_label(lab)
            note(f"[EPISODE] {log.ep['id']} labelled {lab}")
            st["msg"] = f"episode {log.ep['id']} = {lab}"
        elif k == ord("t"):
            tare(); st["msg"] = "tare: current sensor readings = zero"
        elif k == ord("o"):
            if (st.get("gs") or {}).get("phase") == "blocked":
                st["msg"] = "grip change blocked: clear the fingers, then click a grip type (or p)"
            else:
                start("OPEN", "opening")
        elif k == ord("y"):                                          # object shape: calibrate with a known object
            if known_mm > 0 and st["mode"] == "HOLD":
                if st["shapeobj"].add_sample(known_mm):
                    note(f"[SHAPE] sample: a {known_mm:.1f} mm cylinder is held now")
            else:
                note("[SHAPE] calibrate: start with --known-mm=DIAMETER, grasp that cylinder, press y in HOLD")
        elif k == ord("l"):                                          # TEACH: which object is in the hand
            L_ = teach_names
            st["teach"] = L_[(L_.index(st.get("teach", "")) + 1) % len(L_)] if st.get("teach", "") in L_ else L_[0]
            note(f"[TOUCH] teaching: {st['teach'] or 'off (recognise only)'}  (l = next: "
                 + " / ".join(n_ or "off" for n_ in L_) + ")")
            st["msg"] = f"teach: {st['teach'] or 'off'} (l = next)"
        elif k == ord("k"):                                          # object tilt: this is straight
            st["tilt_auto"] = st["tiltobj"].zero_now("key k")
        elif k == ord("p"):                                          # next grip type (pose set)
            st["psets"] = sorted(set(pose_sets()) | {PSET[0]}, key=lambda n: (n != "normal", n))
            L_ = st["psets"]
            switch_grip(L_[(L_.index(PSET[0]) + 1) % len(L_)])
        elif k == ord("h") and sending:
            st["mode"], st["msg"] = "HOLD", "holding here (g = grasp again, o = open)"
        elif k == ord("w"):
            wrist_cmd("done" if (wrist is not None and wrist.calib) else "cal", time.monotonic())
        elif k == ord("z"):
            wrist_cmd("zero", time.monotonic())
        elif k == ord("n"):
            if st.get("le") is not None and st["mode"] == "HOLD":
                st["le"].zero_now()
                st["msg"] = "load zero: the object carries no load now"
                note("[LOAD] zero: the shear now = no load")
            else:
                st["msg"] = "load zero works in HOLD"
        elif k == ord("m"):
            Li = st.get("loadinfo") or {}
            if weigh_g <= 0:
                st["msg"] = "weight calibration: start with --weigh=GRAMS (the load you hang on / lift), then m"
            elif st["mode"] != "HOLD" or not Li.get("loaded") or Li.get("px", 0.0) < 0.3:
                st["msg"] = ("weight calibration: HOLD the object, put the known load on (lift it / hang it on) "
                             "until the panel shows LOAD ... px, then m")
            else:
                wcal["signal"] = "step"
                wcal.setdefault("points", []).append([round(Li["px"], 3), weigh_g])
                P_ = np.array(wcal["points"], float)
                wcal["g_per_px"] = float((P_[:, 0] @ P_[:, 1]) / max(1e-9, P_[:, 0] @ P_[:, 0]))   # line through 0
                res = P_[:, 1] - wcal["g_per_px"] * P_[:, 0]
                os.makedirs(os.path.dirname(WCAL), exist_ok=True)
                with open(WCAL, "w") as f_:
                    json.dump(wcal, f_, indent=1)
                st["msg"] = f"weight point saved: {Li['px']:.1f} px = {weigh_g:.0f} g  ({wcal['g_per_px']:.0f} g/px)"
                note(f"[LOAD] calibration point {len(wcal['points'])}: {Li['px']:.2f} px = {weigh_g:.0f} g -> "
                     f"{wcal['g_per_px']:.1f} g per px"
                     + (f", fit error +-{float(np.abs(res).max()):.0f} g over {len(P_)} points" if len(P_) >= 2
                        else " (add points with other weights for a better fit)")
                     + f" -> saved {os.path.basename(WCAL)}")
        elif k in (ord("["), ord("]"), ord("-"), ord("="), ord("v"), ord("b")):
            TV = st["twin_view"]                                   # rotate / switch the 3-D twin view
            if k == ord("b"):                                    # the fitted object in the twin: on / off
                TV["obj"] = not TV.get("obj", True)
                note(f"[TWIN] fitted object {'shown' if TV['obj'] else 'hidden'} (key b)")
            elif k == ord("v"):
                TV["top"] = {"3d": "cloud", "cloud": "2d"}.get(TV.get("top", "3d"), "3d")   # hand -> cloud -> 2-D
            elif k in (ord("["), ord("]")):
                TV["yaw"] = (TV["yaw"] + (-15.0 if k == ord("[") else 15.0) + 180.0) % 360.0 - 180.0
            else:
                TV["pitch"] = float(np.clip(TV["pitch"] + (-10.0 if k == ord("-") else 10.0), -10.0, 85.0))
            st["twin_t"] = 0.0
    aref_release("quit")
    if hros is not None:
        hros.close()
    if ml is not None:
        ml.stop()
    if log:
        log.row(time.monotonic(), st, fingers, None, False, notes)
        log.close()
        print(f"[LOG] saved {log.path} ({log.n} rows)")
    cv2.destroyAllWindows()
    if sensor:
        sensor.stop()


if __name__ == "__main__":
    main()
