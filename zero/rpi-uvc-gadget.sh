#!/usr/bin/env bash
# rpi-uvc-gadget.sh — register the Pi Zero as a UVC camera via configfs, then run uvc-gadget.
# Install on the Zero:  sudo install -m 755 rpi-uvc-gadget.sh /usr/local/bin/rpi-uvc-gadget.sh
#
# IMPORTANT: configfs resolves RELATIVE symlink targets against the process's working
# directory (not the link location), so every link here uses an ABSOLUTE PATH.
set -e
modprobe libcomposite

CFS=/sys/kernel/config/usb_gadget
G=$CFS/g1
UVC_BIN=$(command -v uvc-gadget)

# The kernel UVC gadget driver (6.8+) spreads every frame over the frame interval it was given
# with VIDIOC_S_PARM, and uvc-gadget never sets it -> the driver default 666666 (= 15 fps) paced
# EVERY stream at 15 fps, whatever the host asked for (test pattern too). Set it to the fastest
# rate we offer (Zero 2 W: 90 = 320x256 mode; bigger frames are then sent at the full USB
# bandwidth, the driver clamps the packet size): each frame then goes out as soon as it is ready (slower streams just get idle
# gaps). UVC_FPS=0 leaves the driver default.
set_uvc_rate() {
    local fps=${UVC_FPS:-15} v d
    [[ $(tr -d '\0' < /proc/device-tree/model 2>/dev/null) == *"Zero 2"* ]] && fps=${UVC_FPS:-90}
    [[ $fps -gt 0 ]] || return 0
    for _ in $(seq 50); do                               # the video node appears after the UDC bind
        for v in /dev/video*; do
            v4l2-ctl -d "$v" -D 2>/dev/null | grep -q "Driver name.*g_uvc" && d=$v && break 2
        done
        sleep 0.1
    done
    if [[ -n ${d:-} ]] && v4l2-ctl -d "$d" --set-output-parm="$fps" >/dev/null 2>&1; then
        echo "UVC gadget $d: frame pacing set to $fps fps (driver: $(v4l2-ctl -d "$d" --get-output-parm 2>/dev/null | grep -i 'per second' | sed 's/.*: //'))"
    else
        echo "[WARN] could not set the UVC frame interval (gadget node ${d:-not found}) - stays 15 fps"
    fi
}

if [[ -d $G ]]; then
    if [[ -n "$(cat $G/UDC 2>/dev/null)" ]]; then
        echo "gadget already active -> starting uvc-gadget"
        set_uvc_rate
        exec "$UVC_BIN" -c 0 uvc.0
    fi
    echo "old (incomplete) gadget found -> reboot first to clear it: sudo reboot"
    exit 1
fi

mkdir -p $G
echo 0x0525 > $G/idVendor
echo 0xa4a2 > $G/idProduct
echo 0x0100 > $G/bcdDevice
echo 0x0200 > $G/bcdUSB
echo 0xEF   > $G/bDeviceClass
echo 0x02   > $G/bDeviceSubClass
echo 0x01   > $G/bDeviceProtocol
mkdir -p $G/strings/0x409
# serial = last 8 digits of the Pi's CPU serial -> unique per Zero (two Zeros on one Pi 5)
SER=$(awk '/^Serial/{print substr($3, length($3)-7)}' /proc/cpuinfo)
echo "${SER:-$(hostname)}" > $G/strings/0x409/serialnumber
echo "$(hostname)"     > $G/strings/0x409/manufacturer
echo "Tactile UVC Cam" > $G/strings/0x409/product
mkdir -p $G/configs/c.1/strings/0x409
echo "UVC" > $G/configs/c.1/strings/0x409/configuration
echo 500   > $G/configs/c.1/MaxPower

F=$G/functions/uvc.0
mkdir -p $F

# frame <format-dir> <w> <h> <interval100ns...>   (interval = 1e7 / fps, shortest first)
# the DEFAULT interval is $DEF if set (and listed), else the first one
frame() {
    local fmt=$1 w=$2 h=$3; shift 3
    local def=$1
    [[ -n ${DEF:-} && " $* " == *" $DEF "* ]] && def=$DEF
    local d=$F/streaming/$fmt/${h}p
    mkdir -p $d
    echo $w > $d/wWidth
    echo $h > $d/wHeight
    echo $(( w * h * 2 )) > $d/dwMaxVideoFrameBufferSize
    echo $(( w * h * 16 * 5 ))   > $d/dwMinBitRate
    echo $(( w * h * 16 * 120 )) > $d/dwMaxBitRate
    echo $def > $d/dwDefaultFrameInterval
    # MUST be a single write(): configfs replaces the content on every write, so
    # printf (which writes once per argument) would keep only the last interval.
    cat > $d/dwFrameInterval <<EOI
$(printf '%s\n' "$@")
EOI
}

# Which Pi? A Zero 2 W (4 x Cortex-A53) converts and sends frames much faster than a Zero W
# (1 x ARMv6), so it offers higher frame rates. The USB limit is the same for both: the dwc2
# FIFO allows 2048 B per 125 us microframe = 16.4 MB/s; 640x480 YUYV = 0.61 MB per frame
# -> at most ~26 fps. The default stays 15 fps (hosts that ask for nothing get what they had).
MODEL=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
if [[ $MODEL == *"Zero 2"* ]]; then
    echo "model: $MODEL -> Zero 2 W modes (640x480 YUYV up to 25 fps, 512x384 YUYV up to 40 fps)"
    # Uncompressed YUYV (best for speckle): 640x480 @ 25/20/15/10, 384x288 @ 60/30/15,
    # 320x256 @ 90/60/30. Heights must be multiples of 32 (320x240 gives EINVAL in uvc-gadget).
    DEF=666666 frame uncompressed/u 640 480 400000 500000 666666 1000000
    # 512x384 (4:3, the host works at 320x240 anyway): 40 / 30 / 15 fps fit the USB limit (15.7 MB/s at 40)
    DEF=333333 frame uncompressed/u 512 384 250000 333333 666666
    # 384x288 / 320x256: 40 fps for THREE cameras on one shared USB 2.0 hub (3 x 512x384 @ 40 = 47 MB/s
    # does not fit, 3 x 384x288 @ 40 = 27 MB/s does)
    DEF=333333 frame uncompressed/u 384 288 166666 250000 333333 666666
    DEF=166666 frame uncompressed/u 320 256 111111 166666 250000 333333
    # MJPEG (less USB bandwidth, compression artefacts): 640x480 @ 40/30/15
    DEF=333333 frame mjpeg/m 640 480 250000 333333 666666
else
    echo "model: $MODEL -> Zero W modes (640x480 YUYV 15 fps)"
    # Uncompressed YUYV (best for speckle): 640x480 @ 15 (default)/10,
    # 384x288 @ 30/15, 320x256 @ 60/30/15. Heights must be multiples of 32
    # (320x240 gives EINVAL in uvc-gadget).
    frame uncompressed/u 640 480 666666 1000000
    frame uncompressed/u 384 288 333333 666666
    frame uncompressed/u 320 256 166666 333333 666666
    # MJPEG (faster over USB, but compression artifacts)
    frame mjpeg/m 640  480 333333 666666
fi

mkdir -p $F/streaming/header/h
ln -s $F/streaming/uncompressed/u $F/streaming/header/h/u
ln -s $F/streaming/mjpeg/m        $F/streaming/header/h/m
ln -s $F/streaming/header/h $F/streaming/class/fs/h
ln -s $F/streaming/header/h $F/streaming/class/hs/h
ln -s $F/streaming/header/h $F/streaming/class/ss/h

mkdir -p $F/control/header/h
ln -s $F/control/header/h $F/control/class/fs/h
ln -s $F/control/header/h $F/control/class/ss/h

# 2048 = the maximum that fits the Pi Zero dwc2 FIFO (3072 -> 'No suitable fifo found').
# USB bandwidth reserved per 125 us microframe (640x480 YUYV @ 15 fps needs ~9.2 MB/s).
# 2048 (2 x 1024 B) = 16.4 MB/s, the maximum for the Zero's dwc2 FIFO (3072 -> 'No suitable
# fifo found'). 1536 (2 x 768 B) also works, but on the Jetson Orin Nano devkit it did NOT
# stop the frame drops of several cameras behind its internal USB hub (even two cameras
# drop there): give each camera its own USB port/root port instead.
echo ${UVC_MAXPACKET:-2048} > $F/streaming_maxpacket

ln -s $F $G/configs/c.1/uvc.0
ls /sys/class/udc | head -n1 > $G/UDC

echo "gadget active -> running $UVC_BIN"
set_uvc_rate
exec "$UVC_BIN" -c 0 uvc.0
