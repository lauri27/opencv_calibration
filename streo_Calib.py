# stereo_fisheye_extrinsic_cam01.py
# Kalibrasi ekstrinsik (R,T) cam0-cam1 dengan nama file: YYYYmmdd_HHMMSS_mmm_camX.jpg
# Folder terpisah: cam_1 (cam0) dan cam_2 (cam1)

import os, glob, re, json
import numpy as np
import cv2

# ============== USER CONFIG (EDIT INI) ==============
CAM_A_JSON = r"D:\hafiqi_work\opencv_calib\fit0892_1.json"   # intrinsik cam0
CAM_B_JSON = r"D:\hafiqi_work\opencv_calib\fit0892_2.json"   # intrinsik cam1
DIR_A      = r"snapshots_3cams/cam_1"  # berisi ..._cam0.jpg
DIR_B      = r"snapshots_3cams/cam_2"  # berisi ..._cam1.jpg
OUT_JSON   = r"D:\hafiqi_work\opencv_calib\extrinsic_cam0_cam1.json"
# ====================================================

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP")

def load_intrinsics(json_path):
    with open(json_path, "r") as f:
        d = json.load(f)
    K = np.array(d["K"], dtype=np.float64)
    # D fisheye idealnya (4,) atau (4,1). Kita paksa (4,1).
    D = np.array(d["D"], dtype=np.float64).reshape(-1, 1)
    img_size = tuple(map(int, d["image_size"]))  # [w, h]
    patt = tuple(map(int, d["checkerboard_inner_corners"]))  # (cols, rows)
    sq = float(d["square_size"])
    return K, D, img_size, patt, sq

def list_images(d):
    files = []
    for e in SUPPORTED_EXTS:
        files.extend(glob.glob(os.path.join(d, f"*{e}")))
    return sorted(files)

def stem_key_cam(path):
    """
    Ambil prefix timestamp tanpa suffix _camX.
    '20251008_144749_823_cam0.jpg' -> '20251008_144749_823'
    """
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return re.sub(r"_cam\d+$", "", stem)

def list_pairs_by_timestamp(dirA, dirB):
    A_files = list_images(dirA)
    B_files = list_images(dirB)
    print(f"[DBG] {dirA}: {len(A_files)} file (contoh: {[os.path.basename(x) for x in A_files[:3]]})")
    print(f"[DBG] {dirB}: {len(B_files)} file (contoh: {[os.path.basename(x) for x in B_files[:3]]})")

    A_map = {stem_key_cam(p): p for p in A_files}
    B_map = {stem_key_cam(p): p for p in B_files}
    keys = sorted(set(A_map.keys()) & set(B_map.keys()))
    pairs = [(A_map[k], B_map[k]) for k in keys]

    print(f"[INFO] {len(pairs)} pasangan cocok berdasarkan prefix timestamp.")
    if pairs:
        print("      contoh pasangan:")
        print("       A:", os.path.basename(pairs[0][0]))
        print("       B:", os.path.basename(pairs[0][1]))
    return pairs

def detect_corners(gray, pattern_size):
    flags = cv2.CALIB_CB_FAST_CHECK  # cepat; jika sering miss, buang flag ini
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok:
        return False, None
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-6)
    corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), term)
    return True, corners

def build_objp(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((rows*cols, 1, 3), np.float64)
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    objp[:, 0, 0] = xs.flatten() * square_size
    objp[:, 0, 1] = ys.flatten() * square_size
    return objp

def to_f64_points_list(pts_list, exp_dim):
    out = []
    for P in pts_list:
        P = np.asarray(P, dtype=np.float64)
        # pastikan (N,1,exp_dim)
        if P.ndim == 2 and P.shape[1] == exp_dim:
            P = P.reshape(-1, 1, exp_dim)
        elif P.ndim == 3 and P.shape[1] == 1 and P.shape[2] == exp_dim:
            pass
        else:
            raise ValueError(f"Shape points salah: {P.shape}, harus (N,1,{exp_dim})")
        out.append(np.ascontiguousarray(P))
    return out

def main():
    # 1) load intrinsik
    K1, D1, sz1, patt1, sq1 = load_intrinsics(CAM_A_JSON)
    K2, D2, sz2, patt2, sq2 = load_intrinsics(CAM_B_JSON)
    if sz1 != sz2: raise ValueError(f"image_size beda: {sz1} vs {sz2}")
    if patt1 != patt2: raise ValueError(f"pattern beda: {patt1} vs {patt2}")
    if abs(sq1 - sq2) > 1e-9: raise ValueError(f"square_size beda: {sq1} vs {sq2}")

    image_size = (int(sz1[0]), int(sz1[1]))   # (w,h)
    pattern_size = patt1
    square_size = sq1

    # 2) buat pasangan berdasarkan prefix timestamp
    pairs = list_pairs_by_timestamp(DIR_A, DIR_B)
    if not pairs:
        raise RuntimeError("Tidak ada pasangan timestamp yang cocok. Cek nama file atau folder.")

    # 3) deteksi corner pada pasangan valid
    objpoints, imgA, imgB = [], [], []
    objp_template = build_objp(pattern_size, square_size)

    used = 0
    for i, (pa, pb) in enumerate(pairs, 1):
        gA = cv2.imread(pa, cv2.IMREAD_GRAYSCALE)
        gB = cv2.imread(pb, cv2.IMREAD_GRAYSCALE)
        if gA is None or gB is None:
            print(f"[Skip] gagal baca {pa} / {pb}")
            continue
        hA, wA = gA.shape[:2]; hB, wB = gB.shape[:2]
        if (wA, hA) != image_size or (wB, hB) != image_size:
            print(f"[Skip] size mismatch {pa}/{pb}: {(wA,hA)} {(wB,hB)} != {image_size}")
            continue

        okA, cA = detect_corners(gA, pattern_size)
        okB, cB = detect_corners(gB, pattern_size)
        if not (okA and okB):
            print(f"[Skip] corners tidak ditemukan: {os.path.basename(pa)}, {os.path.basename(pb)}")
            continue

        objpoints.append(objp_template.copy())
        imgA.append(cA)
        imgB.append(cB)
        used += 1

    if used < 3:
        raise RuntimeError(f"Pasangan valid terlalu sedikit: {used} (≥3 minimal, disarankan ≥15–20)")

    print(f"✅ {used} pasangan valid untuk stereoCalibrate")

    # 4) NORMALISASI dtype/shape → WAJIB float64
    K1 = np.asarray(K1, dtype=np.float64)
    K2 = np.asarray(K2, dtype=np.float64)
    D1 = np.asarray(D1, dtype=np.float64).reshape(-1, 1)
    D2 = np.asarray(D2, dtype=np.float64).reshape(-1, 1)
    objpoints = to_f64_points_list(objpoints, 3)
    imgA      = to_f64_points_list(imgA, 2)
    imgB      = to_f64_points_list(imgB, 2)

    # 5) stereoCalibrate (fisheye)
    flags = cv2.fisheye.CALIB_FIX_INTRINSIC
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms, K1o, D1o, K2o, D2o, R, T = cv2.fisheye.stereoCalibrate(
        objpoints, imgA, imgB,
        K1, D1, K2, D2,
        image_size,
        None, None,
        flags=flags,
        criteria=criteria
    )

    print(f"\n[OK] fisheye.stereoCalibrate RMS: {rms:.6f}")
    print("R:\n", R)
    print("T:\n", T.ravel())

    # 6) simpan JSON
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    out = {
        "pair": [os.path.basename(CAM_A_JSON), os.path.basename(CAM_B_JSON)],
        "image_size": list(image_size),
        "checkerboard_inner_corners": list(pattern_size),
        "square_size": float(square_size),
        "num_views_used": used,
        "rms_stereo": float(rms),
        "R": np.asarray(R, dtype=float).tolist(),
        "T": np.asarray(T, dtype=float).reshape(-1).tolist(),
        "notes": "OpenCV fisheye stereo extrinsic (R,T) berdasarkan pairing prefix timestamp"
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}")

if __name__ == "__main__":
    main()
