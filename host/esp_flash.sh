#!/usr/bin/env bash
# esp_flash.sh  —  flash the Waveshare ESP32 servo board WITHOUT the Arduino IDE (esptool only)
#
#   host/esp_flash.sh backup     save the WHOLE flash (= the lab sketch) to firmware/lab_backup.bin
#                                 (refuses to overwrite an existing backup)
#   host/esp_flash.sh scan       flash firmware/servo_id_scan_merged.bin (the ID / offset tool)
#   host/esp_flash.sh term       serial terminal at 115200 (type commands, Enter; Ctrl+] = quit)
#   host/esp_flash.sh restore    write firmware/lab_backup.bin back = the lab sketch exactly as before
#   host/esp_flash.sh patched    write firmware/lab_patched.bin (lab sketch, zero_offset changed by patch_zero.py)
#
#   PORT=/dev/ttyUSB1 host/esp_flash.sh ...   if the board is not /dev/ttyUSB0
# Close every program that uses the port first (servo_gui, servo_grasp, ...).
set -e
cd "$(dirname "$0")/.."
PORT="${PORT:-$(ls /dev/serial/by-id/*CP210* 2>/dev/null | head -1)}"
PORT="${PORT:-/dev/ttyUSB0}"
BK=firmware/lab_backup.bin
ESPT="python3 -m esptool"
$ESPT version >/dev/null 2>&1 || { echo "[INFO] installing esptool ..."; pip3 install --user esptool; }
if fuser "$PORT" >/dev/null 2>&1; then echo "[ERROR] $PORT is in use: close servo_gui / servo_grasp first"; exit 1; fi
echo "[INFO] port $PORT"
case "$1" in
  backup)
    if [ -s "$BK" ]; then echo "[ERROR] $BK already exists - not overwritten (it is the lab sketch)"; exit 1; fi
    mkdir -p firmware
    $ESPT --chip esp32 --port "$PORT" --baud 460800 read_flash 0 ALL "$BK"
    ls -la "$BK"; echo "[OK] backup saved. Keep this file: it is the only copy of the lab sketch." ;;
  scan)
    if [ ! -s "$BK" ]; then echo "[ERROR] no $BK yet: run  host/esp_flash.sh backup  first"; exit 1; fi
    $ESPT --chip esp32 --port "$PORT" --baud 460800 write_flash 0x0 firmware/servo_id_scan_merged.bin
    echo "[OK] scan tool flashed. Now:  host/esp_flash.sh term" ;;
  term)
    python3 -m serial.tools.miniterm --eol LF --raw --rts 0 --dtr 0 "$PORT" 115200 ;;   # RTS/DTR off: else the ESP32 is held in reset
  patched)
    if [ ! -s firmware/lab_patched.bin ]; then echo "[ERROR] no firmware/lab_patched.bin: run  ./run.sh --script=patch_zero.py"; exit 1; fi
    $ESPT --chip esp32 --port "$PORT" --baud 460800 write_flash 0x0 firmware/lab_patched.bin
    echo "[OK] lab sketch with the new zero flashed. Switch the servo DC power off / on." ;;
  restore)
    if [ ! -s "$BK" ]; then echo "[ERROR] no $BK"; exit 1; fi
    $ESPT --chip esp32 --port "$PORT" --baud 460800 write_flash 0x0 "$BK"
    echo "[OK] lab sketch restored." ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
