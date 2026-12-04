#!/usr/bin/env bash
# setup_uvc_zero.sh — turn a Pi Zero W or Zero 2 W + CSI camera into a USB webcam (UVC)
# (the board is detected: a Zero 2 W gets faster modes, 640x480 YUYV up to 25 fps)
# Run ONCE on the Pi Zero:   sudo bash setup_uvc_zero.sh
# Works for any number of Zeros: each one shows up on the Pi 5 under its own hostname
#   /dev/v4l/by-id/usb-<hostname>_Tactile_UVC_Cam_<serial>-video-index0
# so give every Zero its own hostname in Raspberry Pi Imager (camera, camera2, ...).
# When done: reboot, then plug the "USB" (data) microUSB port into the Pi 5 / PC.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then echo "Run with sudo"; exit 1; fi
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f $SCRIPT_DIR/rpi-uvc-gadget.sh ]] || { echo "rpi-uvc-gadget.sh missing next to this script"; exit 1; }
MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
echo "== Board: $MODEL"
USER_HOME=$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)
CFG=/boot/firmware/config.txt
[[ -f $CFG ]] || CFG=/boot/config.txt

echo "== 1. Enable USB gadget (dwc2) in $CFG"
# Note: the stock config.txt already has "dtoverlay=dwc2,dr_mode=host" under [cm5]
# (applies to the CM5 only). Do not be fooled by that line: check for dr_mode=otg/peripheral.
if ! grep -qE "^dtoverlay=dwc2,dr_mode=(otg|peripheral)" "$CFG"; then
    printf '\n[all]\ndtoverlay=dwc2,dr_mode=otg\n' >> "$CFG"
fi
grep -q "^camera_auto_detect=1" "$CFG" || echo "[WARN] camera_auto_detect=1 missing in $CFG — the camera may not be detected"

echo "== 2. Install build packages"
apt-get update
# rpicam-apps-lite too (the full rpicam-apps pulls ffmpeg + mesa + LLVM, ~300 MB): installing libcamera-dev can pull a newer libcamera, and an old
# rpicam-apps then fails with "symbol lookup error ... generateConfiguration" (test tool only)
apt-get install -y git meson ninja-build build-essential pkg-config \
                   libcamera-dev libjpeg-dev v4l-utils rpicam-apps-lite

echo "== 3. Build & install uvc-gadget"
SRC="$USER_HOME/uvc-gadget"
if [[ ! -d $SRC ]]; then
    sudo -u "${SUDO_USER:-root}" git clone https://gitlab.freedesktop.org/camera/uvc-gadget.git "$SRC"
fi
cd "$SRC"
# New libcamera (Trixie) uses std::span -> needs C++20, while uvc-gadget is
# still C++17 + libcamera::Span. Small patch so it builds:
#   - Span<...> -> std::span<...>
#   - FrameDurationLimits filled via an initializer_list (a C++20 std::span
#     cannot be built from { a, b })
LCS=lib/libcamera-source.cpp
if [[ -f $LCS ]] && grep -q "Span<" "$LCS"; then
    perl -0pi -e 's/Span<const int64_t,\s*2>\(\{\s*frame_time,\s*frame_time\s*\}\)/{ static_cast<int64_t>(frame_time), static_cast<int64_t>(frame_time) }/g' "$LCS"
    perl -pi -e 's/(?<![:\w])Span</std::span</g' "$LCS"
    grep -q "#include <span>" "$LCS" || sed -i '0,/^#include/s//#include <span>\n#include/' "$LCS"
    echo "[patch] $LCS adapted for new libcamera (std::span)"
fi
chown -R "${SUDO_USER:-root}": "$SRC"
rm -rf build
sudo -u "${SUDO_USER:-root}" meson setup build --prefix=/usr -Dcpp_std=c++20 -Dwerror=false
sudo -u "${SUDO_USER:-root}" ninja -C build
ninja -C build install
ldconfig
UVC_BIN=$(command -v uvc-gadget || true)
[[ -n $UVC_BIN ]] || { echo "[ERROR] uvc-gadget is not installed"; exit 1; }
echo "[OK] uvc-gadget installed at $UVC_BIN"

# Camera: IMX219 clones (e.g. 200 deg lenses) are often NOT found by camera_auto_detect.
# If libcamera sees no camera, load the imx219 driver directly (takes effect after reboot).
if ! grep -q "^dtoverlay=imx219" "$CFG"; then
    if ! command -v cam >/dev/null 2>&1 || ! cam -l 2>/dev/null | grep -qi imx219; then
        if ! dmesg | grep -qi "imx219"; then
            sed -i 's/^camera_auto_detect=1/camera_auto_detect=0/' "$CFG"
            printf '\n[all]\ndtoverlay=imx219\n' >> "$CFG"
            echo "[camera] no camera auto-detected -> dtoverlay=imx219 forced in $CFG (after reboot)"
            echo "         (other sensor? replace imx219 by its overlay, e.g. ov5647)"
        fi
    fi
fi

echo "== 4. Write gadget script /usr/local/bin/rpi-uvc-gadget.sh"
install -m 755 "$SCRIPT_DIR/rpi-uvc-gadget.sh" /usr/local/bin/rpi-uvc-gadget.sh   # same file as in the repo
chmod +x /usr/local/bin/rpi-uvc-gadget.sh

echo "== 5. systemd service (starts automatically at boot)"
cat > /etc/systemd/system/uvc-gadget.service <<'EOS'
[Unit]
Description=Tactile UVC webcam gadget
After=local-fs.target

[Service]
ExecStart=/usr/local/bin/rpi-uvc-gadget.sh
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
EOS
systemctl daemon-reload
systemctl enable uvc-gadget.service

echo
echo "== Check that the camera is detected:"
rpicam-hello --list-cameras 2>/dev/null || libcamera-hello --list-cameras 2>/dev/null || true
echo
echo "DONE. Now:  sudo reboot"
echo "Then move the cable to the 'USB' microUSB port (middle) and plug it into the Pi 5 / PC."
echo "Logs if something goes wrong:  journalctl -u uvc-gadget -b"
echo "On the Pi 5 this camera is:  /dev/v4l/by-id/usb-$(hostname)_Tactile_UVC_Cam_*-video-index0"
echo "Use it with:  python3 run_sensor_fast.py --usb=$(hostname)"
if [[ $MODEL == *"Zero 2"* ]]; then
    echo "Zero 2 W: 640x480 YUYV offers 25/20/15/10 fps. On the host add --usb-fps=20 (or 25) for more speed;"
    echo "          the default stays 15 fps. Steady frame rate: sudo bash $SCRIPT_DIR/tune_zero.sh"
fi
