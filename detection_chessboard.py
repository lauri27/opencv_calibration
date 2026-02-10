import cv2
import numpy as np
import os
import csv

# ==================== USER CONFIG ====================
image_path = "D:/hafiqi_work/Depth Measurement 7 steps_Axis-m3068p_1_2880x2880/7x7/axis_m3068p_1_2880x2880_position1_r_7x7corners_grid70mm - Copy.png"      # path gambar input
output_dir = "output_sb"
pattern_size = (7, 7)
use_exhaustive = True
# =====================================================

def detect_chessboard_sb(img_bgr, pattern_size, normalize=True, exhaustive=False, accuracy=True):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    flags = 0
    if normalize:
        flags |= cv2.CALIB_CB_NORMALIZE_IMAGE
    if exhaustive:
        flags |= cv2.CALIB_CB_EXHAUSTIVE
    if accuracy:
        flags |= cv2.CALIB_CB_ACCURACY

    ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    return ok, corners

def draw_and_save(img_bgr, pattern_size, corners, out_path):
    vis = img_bgr.copy()
    cv2.drawChessboardCorners(vis, pattern_size, corners, True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, vis)

def save_csv(csv_path, image_path, pattern_size, corners):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    cols, rows = pattern_size
    pts = corners.reshape(-1, 2)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_id", "u", "v", "col_idx", "row_idx"])
        for idx, (u, v) in enumerate(pts):
            row_idx = idx // cols
            col_idx = idx % cols
            w.writerow([ idx, float(u), float(v), col_idx, row_idx])

def main():
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] can not read image {image_path}")
        return

    ok, corners = detect_chessboard_sb(img, pattern_size, exhaustive=use_exhaustive)
    name = os.path.splitext(os.path.basename(image_path))[0]

    if ok:
        out_img = os.path.join(output_dir, f"{name}_sb_vis.png")
        out_csv = os.path.join(output_dir, f"{name}_sb_points.csv")

        draw_and_save(img, pattern_size, corners, out_img)
        save_csv(out_csv, image_path, pattern_size, corners)

        print(f"[OK] {image_path}")
        print(f" -> image result : {out_img}")
        print(f" -> CSV result   : {out_csv}")
    else:
        print(f"[FAIL] chessboard can not detected in {image_path}")

if __name__ == "__main__":
    main()
