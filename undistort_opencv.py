import cv2
import numpy as np
import json
import os
import csv

# =======================
# KONFIGURASI
# =======================
JSON_PATH   = "axis_m3068p.json"
IMAGE_PATH  = "axis_m3068p_1_2880x2880_+500mm_x-32.png"
OUTPUT_DIR  = "output_axis"
PATTERN_SIZE = (15, 15)          # (cols, rows)
YAW_DEG   = 90
PITCH_DEG = -90
ROLL_DEG  = 0
ZOOM      = 1.0
KEEP_CENTER = True

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =======================
# UNDISTORT (LOOK-AROUND)
# =======================
def undistort_look(img, K, D, yaw_deg=0, pitch_deg=0, roll_deg=0,
                   zoom=1.0, keep_center=True):
    """Return undistorted image + remap maps (map1, map2) for inverse mapping."""
    h, w = img.shape[:2]
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg])

    Ry = cv2.Rodrigues(np.array([0, yaw, 0], dtype=np.float64))[0]
    Rx = cv2.Rodrigues(np.array([pitch, 0, 0], dtype=np.float64))[0]
    Rz = cv2.Rodrigues(np.array([0, 0, 0 if roll is None else roll], dtype=np.float64))[0]
    R  = Rz @ Ry @ Rx

    Knew = K.copy().astype(np.float64)
    Knew[0,0] *= zoom
    Knew[1,1] *= zoom
    if keep_center:
        Knew[0,2] = w/2
        Knew[1,2] = h/2

    # Map tipe float agar sampling halus
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, R, Knew, (w, h), cv2.CV_32FC1
    )
    und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return und, map1, map2

# =======================
# DETEKSI CHESSBOARD
# =======================
def detect_chessboard_sb(img_bgr, pattern_size, normalize=True, exhaustive=True, accuracy=True):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    flags = 0
    if normalize:  flags |= cv2.CALIB_CB_NORMALIZE_IMAGE
    if exhaustive: flags |= cv2.CALIB_CB_EXHAUSTIVE
    if accuracy:   flags |= cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    return ok, corners

def draw_and_save(img_bgr, pattern_size, corners, out_path):
    vis = img_bgr.copy()
    cv2.drawChessboardCorners(vis, pattern_size, corners, True)
    cv2.imwrite(out_path, vis)

def save_csv(csv_path, headers, rows):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

# =======================
# REMAP TITIK KE FISHEYE
# =======================
def remap_points_und_to_fisheye(pts_und, map1, map2, w, h):
    """
    pts_und: Nx2 (u,v) pada gambar undistort
    map1,map2: peta (H,W) float -> koordinat sumber di fisheye
    return Nx2 (x_src, y_src) pada gambar fisheye
    """
    # Nearest-neighbor lookup di peta
    u = np.clip(np.round(pts_und[:,0]).astype(int), 0, w-1)
    v = np.clip(np.round(pts_und[:,1]).astype(int), 0, h-1)
    x_src = map1[v, u]
    y_src = map2[v, u]
    return np.stack([x_src, y_src], axis=1)

def draw_crosses(img, pts, size=10, thickness=2):
    vis = img.copy()
    for (x, y) in pts.astype(int):
        cv2.drawMarker(vis, (int(x), int(y)), (0,255,0),
                       markerType=cv2.MARKER_TILTED_CROSS,
                       markerSize=size, thickness=thickness, line_type=cv2.LINE_AA)
    return vis

# =======================
# MAIN
# =======================
def main():
    # Load param
    with open(JSON_PATH, "r") as f:
        j = json.load(f)
    K = np.array(j["K"], dtype=np.float64)
    D = np.array(j["D"], dtype=np.float64).reshape(4,1)

    # Baca gambar
    img_fish = cv2.imread(IMAGE_PATH)
    if img_fish is None:
        print(f"[ERROR] cannot read image: {IMAGE_PATH}")
        return
    h, w = img_fish.shape[:2]

    # 1) Undistort (center/atau look sesuai parameter)
    und, map1, map2 = undistort_look(img_fish, K, D,
                                     yaw_deg=YAW_DEG, pitch_deg=PITCH_DEG, roll_deg=ROLL_DEG,
                                     zoom=ZOOM, keep_center=KEEP_CENTER)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "und_look_side.jpg"), und)

    # 2) Deteksi chessboard pada undistorted
    ok, corners = detect_chessboard_sb(und, PATTERN_SIZE)
    name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
    if not ok:
        print("[FAIL] Chessboard tidak terdeteksi pada hasil undistort.")
        return

    # Simpan visualisasi & CSV (koordinat undistorted)
    out_img_und = os.path.join(OUTPUT_DIR, f"{name}_und_sb_vis_side.png")
    draw_and_save(und, PATTERN_SIZE, corners, out_img_und)

    pts_und = corners.reshape(-1, 2)
    rows_und = [[i, float(u), float(v)] for i,(u,v) in enumerate(pts_und)]
    save_csv(os.path.join(OUTPUT_DIR, f"{name}_und_points_side.csv"),
             ["point_id","u_und","v_und"], rows_und)

    # 3) Remap titik dari undistorted -> fisheye
    pts_fish = remap_points_und_to_fisheye(pts_und, map1, map2, w, h)

    # Simpan CSV koordinat di fisheye
    rows_fish = [[i, float(x), float(y)] for i,(x,y) in enumerate(pts_fish)]
    save_csv(os.path.join(OUTPUT_DIR, f"{name}_fish_points_side.csv"),
             ["point_id","x_fish","y_fish"], rows_fish)

    # 4) Gambar tanda X pada gambar fisheye dan simpan
    vis_fish = draw_crosses(img_fish, pts_fish, size=12, thickness=1)
    out_img_fish = os.path.join(OUTPUT_DIR, f"{name}_fish_with_X_side.png")
    cv2.imwrite(out_img_fish, vis_fish)

    print("[OK] Pipeline selesai:")
    print(f" -> Undistort look     : {os.path.join(OUTPUT_DIR, 'und_look_side.jpg')}")
    print(f" -> Overlay undistort  : {out_img_und}")
    print(f" -> CSV undistort pts  : {os.path.join(OUTPUT_DIR, f'{name}_und_points_side.csv')}")
    print(f" -> CSV fisheye pts    : {os.path.join(OUTPUT_DIR, f'{name}_fish_points_side.csv')}")
    print(f" -> Fisheye + X marks  : {out_img_fish}")

if __name__ == "__main__":
    main()
