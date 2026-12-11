#!/usr/bin/env bash
# fast_exposure.sh — let the Zero's camera really run at 30-40 fps.
#
# WHY: inside the tactile sensor the gel is dim, so the camera's auto-exposure (AGC) makes the
# exposure as long as its tuning allows: 66.7 ms in the 'normal' mode of the IMX219 tuning file
# = exactly 15 fps, whatever frame rate the host asks for (4 Dec: 30 fps asked, 15.15 fps measured).
# This writes a copy of the camera tuning file with the exposure capped (default 20 ms -> up to
# 50 fps) and more analogue gain allowed instead, and makes uvc-gadget use it. The image gets a bit
# darker / noisier; raise the LED brightness if needed. Fully reversible.
#
#   sudo bash fast_exposure.sh            # cap 20000 us (good for 40 fps)
#   sudo bash fast_exposure.sh 30000      # cap 30 ms (30 fps, brighter)
#   sudo bash fast_exposure.sh 32000 6    # 30 fps with LESS NOISE: max 32 ms and analogue gain <= 6
#   sudo bash fast_exposure.sh --undo
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
OUT=/etc/tactile/camera_fast.json
DROPIN_DIR=/etc/systemd/system/uvc-gadget.service.d
DROPIN=$DROPIN_DIR/fast-exposure.conf

if [[ ${1:-} == --undo ]]; then
    rm -f "$DROPIN" "$OUT"; systemctl daemon-reload; systemctl restart uvc-gadget || true
    echo "[undo] default exposure again (uvc-gadget restarted)"; exit 0
fi
MAX_US=${1:-20000}
MAX_GAIN=${2:-16}

# the sensor's tuning file (Zero / Zero 2 W = 'vc4' platform); imx219 unless another sensor is found
SENSOR=$( (rpicam-hello --list-cameras 2>/dev/null || libcamera-hello --list-cameras 2>/dev/null || true) \
          | grep -oE "^[[:space:]]*[0-9]+ : [a-z0-9_]+" | head -1 | awk '{print $3}' || true)
SENSOR=${SENSOR:-imx219}
SRC=$(ls /usr/share/libcamera/ipa/rpi/vc4/${SENSOR}.json /usr/share/libcamera/ipa/raspberrypi/${SENSOR}.json \
      2>/dev/null | head -1 || true)
[[ -n $SRC ]] || { echo "[ERROR] no tuning file for $SENSOR in /usr/share/libcamera/ipa"; exit 1; }
echo "sensor $SENSOR, tuning file $SRC, exposure cap ${MAX_US} us, gain cap ${MAX_GAIN}"
mkdir -p /etc/tactile

python3 - "$SRC" "$OUT" "$MAX_US" "$MAX_GAIN" <<'EOF'
import json, sys
src, out, cap, gcap = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
T = json.load(open(src))
n = 0
def fix_agc(agc):
    global n
    blocks = agc.get("channels", [agc])               # newer files: a list of channels
    for b in blocks:
        for name, m in (b.get("exposure_modes") or {}).items():
            # the key is 'shutter' in older tuning files, 'exposure' in newer libcamera (0.4+)
            key = "exposure" if "exposure" in m else "shutter"
            sh, gn = m.get(key), m.get("gain")
            if not sh or not gn:
                continue
            new_sh = sorted({min(int(v), cap) for v in sh})
            while len(new_sh) < len(sh):               # keep the list length (pairs with 'gain')
                new_sh.append(new_sh[-1])
            m[key] = new_sh
            # the light lost by the shorter exposure comes from gain instead (up to 16x)
            # the light lost by the shorter exposure comes from gain - but never above gcap (gain = noise)
            m["gain"] = [min(max(float(g), 1.0), gcap) for g in gn[:-1]] + [gcap]
            n += 1
for alg in T.get("algorithms", []):
    for k, v in alg.items():
        if k == "rpi.agc":
            fix_agc(v)
if n == 0:
    sys.exit("[ERROR] no AGC exposure modes found in the tuning file - nothing changed")
json.dump(T, open(out, "w"), indent=2)
print(f"[ok] {n} exposure modes capped at {cap} us -> {out}")
EOF

mkdir -p "$DROPIN_DIR"
cat > "$DROPIN" <<EOF2
[Service]
Environment=LIBCAMERA_RPI_TUNING_FILE=$OUT
EOF2
systemctl daemon-reload
systemctl restart uvc-gadget || true
echo "[ok] uvc-gadget restarted with the fast exposure. Check on the host:"
echo "     v4l2-ctl -d /dev/v4l/by-id/usb-$(hostname)_*-video-index0 --set-fmt-video=width=512,height=384,pixelformat=YUYV --set-parm=40 --stream-mmap --stream-count=200"
echo "     undo: sudo bash $0 --undo"
