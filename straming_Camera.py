import cv2
import time
import threading
import platform
import numpy as np
import os
import glob

# ================== USER CONFIG ==================
REQ_W, REQ_H = 2592, 1944    # Request full 8K resolution
DISPLAY_CELL = (400, 300)    # Preview size per camera in mosaic
SHOW_GRID = True
WINDOW_NAME = "MultiCam"

TARGET_FPS = 15
VIDEO_DIR = "records"
VIDEO_EXT = ".mp4"
VIDEO_CODEC = "mp4v"
# =================================================

def pick_backend():
    sys = platform.system().lower()
    if sys == "windows":
        return cv2.CAP_DSHOW
    elif sys == "linux":
        return cv2.CAP_V4L2
    else:
        return 0

def set_fourcc(cap, fourcc_str):
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    return int(cap.get(cv2.CAP_PROP_FOURCC)) == fourcc

def _probe_source(src, backend, req_w, req_h, try_mjpg=True, timeout=2.0):
    cap = cv2.VideoCapture(src, backend) if isinstance(src, int) and backend else cv2.VideoCapture(src)
    if not cap.isOpened():
        return (False, 0, 0, "open_fail")

    note = []
    if try_mjpg:
        if set_fourcc(cap, "MJPG"):
            note.append("MJPG")
        else:
            note.append("default_fmt")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  req_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    t0 = time.time()
    ok_read = False
    while time.time() - t0 < timeout:
        ok, frame = cap.read()
        if ok and frame is not None:
            ok_read = True
            break
        time.sleep(0.02)

    cap.release()
    if not ok_read:
        return (False, got_w, got_h, "no_frames")

    return (True, got_w, got_h, "+".join(note))

def discover_cameras(target_count=4, req_w=REQ_W, req_h=REQ_H, max_index=20):
    backend = pick_backend()
    sys = platform.system().lower()
    candidates = []

    if sys == "linux":
        by_id = sorted(glob.glob("/dev/v4l/by-id/*"))
        candidates.extend(by_id)
        devs = [f"/dev/video{i}" for i in range(max_index+1)]
        for d in devs:
            if d not in candidates and os.path.exists(d):
                candidates.append(d)
    else:
        candidates = list(range(0, max_index + 1))

    found = []
    print(f"[DISCOVER] Probing up to {len(candidates)} candidates for {req_w}x{req_h}...")
    for src in candidates:
        ok, got_w, got_h, note = _probe_source(src, backend, req_w, req_h)
        if ok:
            if got_w == req_w and got_h == req_h:
                print(f"[DISCOVER] OK {src}: {got_w}x{got_h} ({note})")
                found.append(src)
            else:
                if got_w >= 7000 and got_h >= 5000:
                    print(f"[DISCOVER] WARN {src}: got {got_w}x{got_h} (requested {req_w}x{req_h}) -> keeping")
                    found.append(src)
                else:
                    print(f"[DISCOVER] SKIP {src}: got {got_w}x{got_h} (too small)")
        if len(found) >= target_count:
            break

    if not found:
        print("[DISCOVER] No suitable cameras found.")
    else:
        print(f"[DISCOVER] Selected sources: {found}")
    return found[:target_count]

class CameraReader:
    def __init__(self, src, name, width, height, backend):
        self.src = src
        self.name = name
        self.req_w = width
        self.req_h = height
        self.backend = backend

        self.cap = None
        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.ok = False

        # For FPS measurement
        self.frame_count = 0
        self.t0 = time.time()
        self.measured_fps = 0.0

    def open(self):
        if isinstance(self.src, int) and self.backend:
            self.cap = cv2.VideoCapture(self.src, self.backend)
        else:
            self.cap = cv2.VideoCapture(self.src)

        if not self.cap.isOpened():
            print(f"[{self.name}] ERROR: cannot open source: {self.src}")
            return False

        if set_fourcc(self.cap, "MJPG"):
            print(f"[{self.name}] Using MJPG")
        else:
            print(f"[{self.name}] Using default format (no MJPG support)")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.req_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_h)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        got_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[{self.name}] Resolution: {got_w}x{got_h}")

        self.ok = True
        return True

    def start(self):
        if not self.ok and not self.open():
            return False
        self.thread = threading.Thread(target=self._reader, daemon=True, name=f"{self.name}-reader")
        self.thread.start()
        return True

    def _reader(self):
        print(f"[{self.name}] reader thread started: "
              f"name={threading.current_thread().name}, ident={threading.get_ident()}")
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                print(f"[{self.name}] WARN: read() failed; retrying...")
                time.sleep(0.01)
                continue

            with self.lock:
                self.frame = frame
                self.frame_count += 1

            now = time.time()
            if now - self.t0 >= 2.0:
                self.measured_fps = self.frame_count / (now - self.t0)
                print(f"[{self.name}] ~{self.measured_fps:.1f} FPS")
                self.frame_count = 0
                self.t0 = now

    def get_frame(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

# def make_grid(frames, cell_size, recording=False):
#     w, h = cell_size
#     cells = []
#     for f in frames:
#         if f is None:
#             cells.append(np.zeros((h, w, 3), dtype=np.uint8))
#         else:
#             cells.append(cv2.resize(f, (w, h)))
#     while len(cells) < 4:
#         cells.append(np.zeros((h, w, 3), dtype=np.uint8))
#     top = np.hstack([cells[0], cells[1]])
#     bot = np.hstack([cells[2], cells[3]])
#     grid = np.vstack([top, bot])
#
#     if recording:
#         cv2.putText(grid, "REC",
#                     (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
#         # red dot will blink
#         t = int(time.time() * 2) % 2  # blink
#         if t == 1:
#             cv2.circle(grid, (90, 22), 8, (0, 0, 255), -1)
#     return grid

def make_grid(frames, cell_size, centers=None, recording=False):
    w, h = cell_size
    cells = []

    # Default centers if none are provided
    if centers is None:
        centers = [(w // 2, h // 2)] * len(frames)  # Default to center of each frame if no input

    for i, f in enumerate(frames):
        if f is None:
            cells.append(np.zeros((h, w, 3), dtype=np.uint8))
        else:
            # Use the provided center_x and center_y for each frame
            # center_x, center_y = centers[i]  # centers is a list of tuples (center_x, center_y)

            # Draw a full vertical line (centered, spanning the height of the image)
            # cv2.line(f, (center_x, 0), (center_x, f.shape[0]), (0, 255, 0), 2)
            # # Draw a full horizontal line (centered, spanning the width of the image)
            # cv2.line(f, (0, center_y), (f.shape[1], center_y), (0, 255, 0), 2)

            # Resize frame to match the cell size for grid layout
            cells.append(cv2.resize(f, (w, h)))

    while len(cells) < 4:
        cells.append(np.zeros((h, w, 3), dtype=np.uint8))

    # Create the grid layout by combining cells
    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    grid = np.vstack([top, bot])

    if recording:
        cv2.putText(grid, "REC",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        # red dot will blink
        t = int(time.time() * 2) % 2  # blink
        if t == 1:
            cv2.circle(grid, (90, 22), 8, (0, 0, 255), -1)

    return grid

def create_writer(path, w, h, fps, fourcc_str):
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"[REC] ERROR: cannot open writer for {path} with codec {fourcc_str}")
    return writer

def main():
    backend = pick_backend()
    SOURCES = discover_cameras(target_count=4, req_w=REQ_W, req_h=REQ_H, max_index=20)
    readers = []
    for i, src in enumerate(SOURCES):
        r = CameraReader(src, f"Cam{i}", REQ_W, REQ_H, backend)
        if not r.start():
            print(f"[Cam{i}] Failed to start.")
        readers.append(r)

    os.makedirs(VIDEO_DIR, exist_ok=True)

    shot_id = 0
    last_watch = time.time()

    # --- State record ---
    recording = False
    writers = [None, None, None, None]
    out_paths = [None, None, None, None]

    try:
        while True:
            frames = [r.get_frame() for r in readers]

            if SHOW_GRID:
                grid = make_grid(frames, DISPLAY_CELL, centers= [(1908,1483), (2018,1465), (1908,1483),(1908,1483) ], recording=recording)
                cv2.imshow(WINDOW_NAME, grid)
            else:
                for i, f in enumerate(frames):
                    if f is not None:
                        preview = cv2.resize(f, DISPLAY_CELL)
                        if recording:
                            cv2.putText(preview, "REC", (10, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
                        cv2.imshow(f"Cam{i}", preview)

            # read the recordet
            if recording:
                for i, frame in enumerate(frames):
                    if frame is not None and writers[i] is not None:
                        writers[i].write(frame)

            now = time.time()
            if now - last_watch >= 3.0:
                alive = [(r.name, r.thread.is_alive()) for r in readers if r.thread]
                print("Watchdog:", ", ".join(f"{n}={'OK' if ok else 'DEAD'}"
                                             for n, ok in alive))
                last_watch = now

            key = cv2.waitKey(1) & 0xFF

            # --- quit ---
            if key == ord('q'):
                break

            # --- snapshot (optional, space) ---
            if key == ord(' '):
                ts = time.strftime("%Y%m%d_%H%M%S")
                snap_dir = "captures"
                os.makedirs(snap_dir, exist_ok=True)
                for i, f in enumerate(frames):
                    if f is not None:
                        filename = os.path.join(snap_dir, f"cam{i}_{ts}_{shot_id}.jpg")
                        cv2.imwrite(filename, f)
                        print(f"[Cam{i}] Saved {filename}")
                shot_id += 1

            # --- start recording ---
            if key == ord('r') and not recording:
                ts = time.strftime("%Y%m%d_%H%M%S")
                print("[REC] Starting recording...")
                for i, f in enumerate(frames):
                    if f is None:
                        print(f"[REC] Cam{i} no frame yet, will wait and start as frames arrive.")
                        out_paths[i] = None
                        writers[i] = None
                        continue
                    h, w = f.shape[:2]
                    # path & writer every camera
                    fname = f"cam{i}_{ts}{VIDEO_EXT}"
                    path = os.path.join(VIDEO_DIR, fname)
                    writer = create_writer(path, w, h, TARGET_FPS, VIDEO_CODEC)
                    if writer is not None and writer.isOpened():
                        out_paths[i] = path
                        writers[i] = writer
                        print(f"[REC] Cam{i} -> {path} ({w}x{h}@{TARGET_FPS})")
                    else:
                        out_paths[i] = None
                        writers[i] = None
                        print(f"[REC] Cam{i} writer failed.")
                recording = True

            # --- stop recording ---
            if key == ord('s') and recording:
                print("[REC] Stopping recording...")
                # close every writer
                for i, w in enumerate(writers):
                    if w is not None:
                        w.release()
                        writers[i] = None

                for i, p in enumerate(out_paths):
                    if p:
                        print(f"[REC] Cam{i} saved: {p}")
                    out_paths[i] = None
                recording = False


            if recording:
                for i, (wrt, f) in enumerate(zip(writers, frames)):
                    if wrt is None and f is not None:

                        h, w = f.shape[:2]
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        fname = f"cam{i}_{ts}{VIDEO_EXT}"
                        path = os.path.join(VIDEO_DIR, fname)
                        writer = create_writer(path, w, h, TARGET_FPS, VIDEO_CODEC)
                        if writer is not None and writer.isOpened():
                            writers[i] = writer
                            out_paths[i] = path
                            print(f"[REC] Cam{i} late-start -> {path} ({w}x{h}@{TARGET_FPS})")

    finally:

        for w in writers:
            if w is not None:
                w.release()
        for r in readers:
            r.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
