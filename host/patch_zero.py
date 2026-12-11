#!/usr/bin/env python3
"""
patch_zero.py  —  change the LAB SKETCH's zero_offset[] inside its flash backup (no source, no Arduino IDE)
=====================================================================================================
After a servo's encoder was shifted inside the servo (servo_id_scan 'z' / 'c'), host/servo_map.json holds
'enc_shift' (ticks per servo ID). This writes that shift INTO the lab sketch instead: the sketch's
zero_offset of that servo += shift, so every angle stays the same, the PC needs no correction any more, and
the servo works around the encoder middle like the others.

  ./run.sh --script=patch_zero.py            reads firmware/lab_backup.bin -> firmware/lab_patched.bin
                                            then:  host/esp_flash.sh patched
Finds the zero_offset[] array (6 x int32 close to servo_fw.ZERO_SKETCH) in the app image, changes it,
recomputes the image checksum + SHA-256, and checks them. Refuses if anything is not exactly as expected.
"""
import hashlib
import json
import os
import struct
import sys

import servo_fw as fw

HERE = os.path.dirname(os.path.abspath(__file__))
BK = os.path.join(HERE, "..", "firmware", "lab_backup.bin")
OUT = os.path.join(HERE, "..", "firmware", "lab_patched.bin")
N = fw.N
TOL = 6                                                   # ticks: the measured zeros are +-1 tick


def parts(flash):
    """app partitions from the partition table at 0x8000 -> [(label, offset, size)]"""
    out = []
    for i in range(0x8000, 0x8000 + 0xC00, 32):
        e = flash[i:i + 32]
        if e[:2] != b"\xaa\x50":
            break
        typ, sub, off, size = e[2], e[3], *struct.unpack("<II", e[4:12])
        label = e[12:28].split(b"\0")[0].decode(errors="replace")
        if typ == 0:
            out.append((label, off, size))
    return out


def image_layout(img):
    """ESP32 app image -> (segments [(data_start, length)], checksum_pos, hash_appended)"""
    if img[0] != 0xE9:
        raise ValueError("no ESP32 image (magic)")
    nseg, hash_app = img[1], img[23]
    pos, segs = 24, []
    for _ in range(nseg):
        addr, ln = struct.unpack("<II", img[pos:pos + 8])
        segs.append((pos + 8, ln))
        pos += 8 + ln
    while pos % 16 != 15:
        pos += 1
    return segs, pos, hash_app == 1


def checksum(img, segs):
    c = 0xEF
    for s, ln in segs:
        for b in img[s:s + ln]:
            c ^= b
    return c


def verify(img):
    segs, cpos, has_hash = image_layout(img)
    ok_c = img[cpos] == checksum(img, segs)
    ok_h = (not has_hash) or hashlib.sha256(bytes(img[:cpos + 1])).digest() == bytes(img[cpos + 1:cpos + 33])
    return ok_c, ok_h, segs, cpos, has_hash


def find_zero(img, segs, expect):
    hits = []
    for s, ln in segs:
        for i in range(s, s + ln - 4 * N + 1, 4):
            v = struct.unpack("<6i", img[i:i + 4 * N])
            if all(min(abs(v[k] - e), abs(v[k] - (e - 4096)), abs(v[k] - (e + 4096))) <= TOL
                   for k, e in enumerate(expect)):
                hits.append((i, list(v)))
    return hits


def main():
    m = {}
    try:
        m = json.load(open(fw.MAP_JSON))
    except (OSError, ValueError):
        pass
    def vec(key):
        v = [int(round(float(x))) for x in m.get(key, [0] * N)][:N] + [0] * N
        return v[:N]
    new_shift, done_shift = vec("enc_shift"), vec("enc_shift_patched")
    shift = [new_shift[k] + done_shift[k] for k in range(N)]       # always patched from the ORIGINAL backup
    if not any(new_shift):
        sys.exit("[PATCH] no (new) enc_shift in servo_map.json: nothing to write into the sketch")
    if not os.path.exists(BK):
        sys.exit(f"[PATCH] no backup {BK}: host/esp_flash.sh backup (with the LAB sketch on the board) first")
    flash = bytearray(open(BK, "rb").read())
    done = 0
    for label, off, size in parts(flash):
        img = flash[off:off + size]
        if img[0] != 0xE9:
            continue
        ok_c, ok_h, segs, cpos, has_hash = verify(img)
        if not (ok_c and ok_h):
            print(f"[PATCH] {label} @0x{off:x}: image check failed before patching (checksum {ok_c}, sha {ok_h}) - skipped")
            continue
        hits = find_zero(img, segs, fw.ZERO_SKETCH_BUILT)
        if not hits:
            print(f"[PATCH] {label} @0x{off:x}: zero_offset[] not found")
            continue
        if len(hits) > 1:
            sys.exit(f"[PATCH] {label}: {len(hits)} candidate arrays - not sure which, nothing changed")
        i, old = hits[0]
        new = [(old[k] + shift[k]) % 4096 if shift[k] else old[k] for k in range(N)]
        img[i:i + 4 * N] = struct.pack("<6i", *new)
        img[cpos] = checksum(img, segs)
        if has_hash:
            img[cpos + 1:cpos + 33] = hashlib.sha256(bytes(img[:cpos + 1])).digest()
        ok_c, ok_h, *_ = verify(img)
        if not (ok_c and ok_h):
            sys.exit("[PATCH] check after patching failed - nothing written")
        flash[off:off + size] = img
        print(f"[PATCH] {label} @0x{off:x}: zero_offset {old} -> {new}")
        done += 1
    if not done:
        sys.exit("[PATCH] nothing patched - lab_patched.bin NOT written")
    open(OUT, "wb").write(flash)
    m["enc_shift"] = [0] * N                          # the sketch has it now
    m["enc_shift_patched"] = shift
    m["zero_sketch"] = new
    json.dump(m, open(fw.MAP_JSON, "w"), indent=1)
    print(f"[PATCH] wrote {OUT}; enc_shift in servo_map.json set to 0 (the sketch carries it now)")
    print("[PATCH] next:  host/esp_flash.sh patched   then switch the servo DC power off / on")


if __name__ == "__main__":
    main()
