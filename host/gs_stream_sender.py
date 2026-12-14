"""Send the GelSight Mini from THIS computer (e.g. a Windows laptop) to the comparison GUI on the Jetson.

    python gs_stream_sender.py                 # waits on port 8485, finds the GelSight by its 3280x2464 frame
    python gs_stream_sender.py --port=8485 --cam=1 --quality=90 --no-preview

On the Jetson:  ./run.sh --script=compare_gui.py --gs-remote=<this computer's IP>:8485 ...
Frames are cropped and resized like gsdevice.py (1/7 border off -> 320 x 240) and sent as JPEG with a
4-byte big-endian length (the same format as the GelSight GUI's remote stream). Needs: pip install opencv-python
"""
import socket
import struct
import sys
import time

import cv2


def opt(name, default, typ=str):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return typ(a.split("=", 1)[1])
    return default


def crop_mini(img):
    bx, by = int(img.shape[0] / 7), int(img.shape[1] / 7)
    img = img[bx + 2:img.shape[0] - bx, by:img.shape[1] - by]
    return cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)


def open_cam(index=None):
    api = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    for i in ([index] if index is not None else range(6)):
        c = cv2.VideoCapture(i, api)
        c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        c.set(cv2.CAP_PROP_FRAME_WIDTH, 3280)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, 2464)
        ok, f = c.read()
        if ok and f is not None and (f.shape[1] >= 3000 or index is not None):
            print(f"[SENDER] GelSight on camera {i}, {f.shape[1]}x{f.shape[0]}", flush=True)
            return c
        c.release()
    return None


def local_ips():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main():
    port, q = opt("port", 8485, int), opt("quality", 90, int)
    cam_i = opt("cam", None, int)
    preview = "--no-preview" not in sys.argv
    cap = open_cam(cam_i)
    if cap is None:
        sys.exit("[SENDER] GelSight Mini not found (try --cam=0 / 1 / 2)")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("", port))
    srv.listen(1)
    srv.settimeout(0.2)
    print(f"[SENDER] waiting on {local_ips()}:{port}  ->  on the Jetson: --gs-remote={local_ips()}:{port}", flush=True)
    conn, n, t0, sent = None, 0, time.time(), 0
    try:
        while True:
            if conn is None:
                try:
                    conn, addr = srv.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    print(f"[SENDER] connected: {addr[0]}", flush=True)
                    sent, t0 = 0, time.time()
                except socket.timeout:
                    pass
            ok, f = cap.read()
            if not ok or f is None:
                print("[SENDER] camera read failed - reopening", flush=True)
                cap.release()
                time.sleep(1)
                cap = open_cam(cam_i)
                if cap is None:
                    time.sleep(1)
                    cap = open_cam(cam_i)
                continue
            n += 1
            img = crop_mini(f)
            if conn is not None:
                ok_, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
                try:
                    conn.sendall(struct.pack(">L", len(buf)) + buf.tobytes())
                    sent += 1
                except OSError:
                    print("[SENDER] the Jetson disconnected - waiting again", flush=True)
                    conn.close()
                    conn = None
            if n % 50 == 0:
                print(f"[SENDER] sent {sent / max(time.time() - t0, 1e-3):.1f} fps"
                      + ("" if conn else "  (no receiver)"), flush=True)
            if preview:
                cv2.imshow("GelSight Mini (sender)", img)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        if conn:
            conn.close()
        srv.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
