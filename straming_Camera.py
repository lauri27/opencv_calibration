# multicam_3cams_snapshot.py
import cv2
import time
import threading
import os
from datetime import datetime
import numpy as np
import platform

# ================== USER CONFIG ==================
CAM_INDEXES = [0, 1, 2]          # ganti sesuai index kamera di komputermu
REQ_SIZE   = (1280, 720)        # (width, height) -> contoh: (1280, 720). Biarkan (None,None) untuk default
OUTPUT_DIR = "snapshots_3cams"  # folder simpan hasil
PREVIEW_CELL = (8000, 6000)        # ukuran tiap sel saat mosaic preview
WINDOW_NAME = "MultiCam Preview (3 cams) - [s]=snapshot  [q]=quit"
# =================================================

def pick_backend():
    sys = platform.system().lower()
    if sys == "windows":
        return cv2.CAP_DSHOW  # lebih stabil di Windows
    elif sys == "linux":
        return cv2.CAP_V4L2
    else:
        return 0

class CameraWorker(threading.Thread):
    def __init__(self, cam_id, req_size=(None, None), backend=0):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.req_size = req_size
        self.backend = backend
        self.cap = None
        self.frame = None
        self.running = threading.Event()
        self.running.set()
        self.lock = threading.Lock()
        self.ok = False
        self.last_ts = 0.0
        self.fps = 0.0

    def open(self):
        self.cap = cv2.VideoCapture(self.cam_id, self.backend)
        if not self.cap.isOpened():
            return False
        w, h = self.req_size
        if w and h:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        # (opsional) set FPS/exposure di sini jika perlu
        return True

    def run(self):
        if not self.open():
            print(f"[ERR] Gagal membuka kamera index {self.cam_id}")
            self.ok = False
            return
        self.ok = True
        t_prev = time.time()
        while self.running.is_set():
            ok, frm = self.cap.read()
            t_now = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            # hitung fps sederhana
            dt = t_now - t_prev
            if dt > 0:
                self.fps = 1.0 / dt
            t_prev = t_now
            with self.lock:
                self.frame = frm
                self.last_ts = t_now
        # cleanup
        self.cap.release()

    def get_latest(self):
        with self.lock:
            return (None if self.frame is None else self.frame.copy(),
                    self.last_ts,
                    self.fps)

    def stop(self):
        self.running.clear()

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def put_text_bottom_left(img, text):
    if img is None:
        return img
    out = img.copy()
    cv2.putText(out, text, (10, out.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
    return out

def make_mosaic(frames, cell_wh):
    """frames: list of BGR images or None; cell_wh=(w,h) target size per cell.
       Layout 2x2: [0,1; 2, info]"""
    w, h = cell_wh
    cells = []
    for i in range(3):
        f = frames[i]
        if f is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            txt = f"Cam{i} (no frame)"
            cv2.putText(canvas, txt, (20, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)
        else:
            canvas = cv2.resize(f, (w, h))
        cells.append(canvas)

    # panel info
    info = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(info, "Press [s] to SNAPSHOT all, [q] to QUIT",
                (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    top = np.hstack([cells[0], cells[1]])
    bottom = np.hstack([cells[2], info])
    mosaic = np.vstack([top, bottom])
    return mosaic

def timestamp_str():
    # contoh: 20251008_093012_123
    now = datetime.now()
    return now.strftime("%Y%m%d_%H%M%S_") + f"{int(now.microsecond/1000):03d}"

def main():
    ensure_dir(OUTPUT_DIR)
    backend = pick_backend()

    # start workers
    workers = [CameraWorker(cam_id=i, req_size=REQ_SIZE, backend=backend) for i in CAM_INDEXES]
    for w in workers:
        w.start()

    # tunggu sedikit agar frame pertama muncul
    time.sleep(0.5)

    print("[INFO] Tekan 's' untuk snapshot serentak, 'q' untuk keluar.")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            frames = []
            for idx, w in enumerate(workers):
                frm, ts, fps = w.get_latest()
                # overlay kecil untuk identitas kamera & fps
                if frm is not None:
                    label = f"Cam{CAM_INDEXES[idx]} | {frm.shape[1]}x{frm.shape[0]} | {fps:4.1f} FPS"
                    frm = put_text_bottom_left(frm, label)
                frames.append(frm)

            mosaic = make_mosaic(frames, PREVIEW_CELL)
            cv2.imshow(WINDOW_NAME, mosaic)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                # snapshot serentak
                ts = timestamp_str()
                saved = 0
                for idx, w in enumerate(workers):
                    frm, _, _ = w.get_latest()
                    if frm is None:
                        print(f"[WARN] Snapshot Cam{CAM_INDEXES[idx]} dilewati (belum ada frame).")
                        continue
                    fn = os.path.join(OUTPUT_DIR, f"{ts}_cam{CAM_INDEXES[idx]}.jpg")
                    cv2.imwrite(fn, frm)
                    print(f"[SAVE] {fn}")
                    saved += 1
                if saved == 0:
                    print("[WARN] Tidak ada frame yang tersimpan (coba lagi setelah preview muncul).")
                else:
                    print(f"[OK] Snapshot serentak ({saved} file).")

            elif key == ord('q'):
                break
    finally:
        for w in workers:
            w.stop()
        for w in workers:
            w.join()
        cv2.destroyAllWindows()
        print("[CLEAN] Selesai.")

if __name__ == "__main__":
    main()
