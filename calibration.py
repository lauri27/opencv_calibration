# calibration.py
# OpenCV fisheye calibration (robust) + smart detector ala py-OCamCalib
# + auto-orient grid + auto-prune + greedy grow (add-back)

import sys, glob, json
from pathlib import Path
import cv2
import numpy as np

# =======================
# KONFIGURASI
# =======================
CHECKERBOARD            = (6, 6)        # (cols, rows) = jumlah inner-corners
SQUARE_SIZE             = 25.0          # satuan bebas (mm), yang penting konsisten
IMAGE_DIR               = r"D:/hafiqi_work/opencv_calib/captures"
IMAGE_EXT               = "png"
MODEL_NAME              = "etaniya_vr220"

# Seleksi & init
MIN_VIEWS_FOR_INIT      = 16            # minimal view "sehat"
INIT_PICK               = 16            # subset awal untuk Stage-1
AREA_RATIO_MIN          = 0.02          # batas minimum luas bbox / luas frame
HOMOGRAPHY_COND_MAX     = 1e5           # semakin kecil semakin ketat
SAVE_JSON_ONLY_IF_VIEWS = 15            # jangan simpan kalau kept < ini

# Debug / Output tambahan
SAVE_DEBUG_ORDER_IMAGES = True
MAX_DEBUG_ORDER_SAVES   = 3
SAVE_REPROJ_OVERLAYS    = False         # set True untuk simpan _reproj_*.png
ACCEPT_INCREASE         = 0.0          # grow: toleransi kenaikan RMS maksimal 5%

# =======================
# UTIL & HELPER
# =======================
def mgrid_objp(cols, rows, square_size):
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size
    return objp

def area_ratio_bbox(pts, w, h):
    x = pts[:, 0]; y = pts[:, 1]
    bb_area = (x.max() - x.min()) * (y.max() - y.min())
    return float(bb_area) / float(w*h) if w*h > 0 else 0.0

def homography_cond(pts, cols, rows):
    idx = [0, cols-1, (rows-1)*cols, rows*cols-1]
    if pts.shape[0] < cols*rows: return np.inf
    src = np.array([[0,0],[cols-1,0],[0,rows-1],[cols-1,rows-1]], np.float32)
    dst = pts[idx, :].astype(np.float32)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None: return np.inf
    _, S, _ = np.linalg.svd(H)
    return np.inf if S[-1] <= 1e-12 else float(S[0]/S[-1])

def pose_score(pts):
    wspan = pts[:,0].ptp(); hspan = pts[:,1].ptp()
    area_like = wspan * hspan
    m = pts.mean(0, keepdims=True)
    _, S, _ = np.linalg.svd(pts - m, full_matrices=False)
    aspect = S[0] / (S[1] + 1e-9)  # besar -> "garis" -> buruk
    return 0.6*area_like + 0.4*(1.0/aspect)

def to_fisheye_shapes(objpoints_list, imgpoints_list):
    obj = [o.reshape(-1,1,3).astype(np.float32) for o in objpoints_list]
    img = [i.reshape(-1,1,2).astype(np.float32) for i in imgpoints_list]
    return obj, img

def calibrate_fisheye(objpoints_list, imgpoints_list, dim, flags, K_init=None, D_init=None):
    obj, img = to_fisheye_shapes(objpoints_list, imgpoints_list)
    if K_init is None:
        K = np.zeros((3,3), dtype=np.float64)
        D = np.zeros((4,1), dtype=np.float64)
    else:
        K = K_init.copy()
        D = D_init.copy()
    rvecs = [np.zeros((1,1,3), dtype=np.float64) for _ in range(len(obj))]
    tvecs = [np.zeros((1,1,3), dtype=np.float64) for _ in range(len(obj))]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-8)
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objectPoints=obj, imagePoints=img, image_size=dim,
        K=K, D=D, rvecs=rvecs, tvecs=tvecs,
        flags=flags, criteria=criteria
    )
    return rms, K, D, rvecs, tvecs

def pinhole_check(objpoints_list, imgpoints_list, dim):
    obj = [o.reshape(-1,1,3).astype(np.float32) for o in objpoints_list]
    img = [i.reshape(-1,1,2).astype(np.float32) for i in imgpoints_list]
    return cv2.calibrateCamera(obj, img, dim, None, None)[0]

# ---------- Auto-orient (8 mapping kemungkinan) ----------
def generate_grid_mappings(cols, rows):
    mappers = []
    for tpose in [False, True]:
        for flip_r in [False, True]:
            for flip_c in [False, True]:
                def mapper_factory(tpose=tpose, flip_r=flip_r, flip_c=flip_c):
                    def mapper(idx):
                        r = idx // cols; c = idx % cols
                        if tpose:
                            r, c = c, r
                            R, C = cols, rows
                        else:
                            R, C = rows, cols
                        if flip_r: r = (R-1) - r
                        if flip_c: c = (C-1) - c
                        return r * C + c
                    return mapper
                mappers.append(mapper_factory())
    return mappers

def remap_corners_order(pts, cols, rows, mapper):
    N = cols*rows
    out = np.zeros_like(pts)
    for i in range(N):
        j = mapper(i)
        out[j] = pts[i]
    return out

def choose_best_mapping_pinhole(objp, pts_list, cols, rows, dim, max_samples=6):
    mappers = generate_grid_mappings(cols, rows)
    take = min(max_samples, len(pts_list))
    subs = pts_list[:take]
    best = (float('inf'), None)
    for mp in mappers:
        remapped = [remap_corners_order(p, cols, rows, mp) for p in subs]
        rms = pinhole_check([objp]*take, remapped, dim)
        if rms < best[0]:
            best = (rms, mp)
    return best  # (rms_min, mapper)

# ---------- Detektor “smart” ala py-OCamCalib ----------
def detect_corners_smart(img_files, cols, rows, max_height=520, save_debug=True, max_debug=3):
    detections = []
    dbg_saved = 0
    N = cols * rows
    blocks = list(range(21, 41, 4))   # 21,25,29,33,37,41
    biases = list(range(-10, 31, 5))  # -10,-5,0,5,...,30

    print("Start corners extraction (smart)…")
    for fp in img_files:
        img = cv2.imread(fp, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[SKIP] read fail: {Path(fp).name}"); continue
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ratio = W / float(H)
        newW, newH = int(round(ratio*max_height)), int(max_height)
        img_small  = cv2.resize(img, (newW, newH), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
        r_w, r_h   = W/float(newW), H/float(newH)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_small_eq = clahe.apply(gray_small)

        found = False; best = None
        for blk in blocks:
            blk = (blk//2)*2 + 1
            for bias in biases:
                bw = cv2.adaptiveThreshold(gray_small_eq, 255,
                    cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blk, bias)
                ret, corners = cv2.findChessboardCornersSB(bw, (cols, rows),
                                                           flags=cv2.CALIB_CB_EXHAUSTIVE)
                if not ret:
                    ret, corners = cv2.findChessboardCornersSB(bw, (cols, rows), flags=0)
                if ret and corners is not None and corners.shape[0] == N:
                    pts = corners.reshape(-1,2).astype(np.float32)
                    pts[:,0] *= r_w; pts[:,1] *= r_h
                    pts_ref = pts.reshape(1,-1,2)
                    cv2.cornerSubPix(gray, pts_ref, (5,5), (-1,-1),
                                     (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,40,0.001))
                    best = pts_ref.reshape(-1,2).astype(np.float32)
                    found = True
                    break
            if found: break

        if found:
            detections.append({"file": fp, "img_size": (W,H), "image_points": best})
            if save_debug and dbg_saved < max_debug:
                vis = img.copy()
                for k in [0, cols-1, (rows-1)*cols, rows*cols-1]:
                    x,y = map(int, best[k])
                    cv2.circle(vis,(x,y),10,(0,255,0),2)
                    cv2.putText(vis,str(k),(x+6,y-6), cv2.FONT_HERSHEY_SIMPLEX,1.0,(0,255,0),2)
                cv2.imwrite(f"_smart_debug_{Path(fp).stem}.png", vis)
                dbg_saved += 1
        else:
            print(f"[SKIP] no chessboard found (smart): {Path(fp).name}")

    print(f"Extracted chessboard corners with success = {len(detections)}/{len(img_files)}")
    return detections

# =======================
# MAIN
# =======================
def main():
    cols, rows = CHECKERBOARD
    assert cols >= 3 and rows >= 3

    img_files = sorted(glob.glob(str(Path(IMAGE_DIR) / f"*.{IMAGE_EXT}")))
    if not img_files:
        print("Tidak ada gambar."); sys.exit(1)

    # --- Deteksi sudut (smart) ---
    detections = detect_corners_smart(img_files, cols, rows, max_height=520,
                                      save_debug=SAVE_DEBUG_ORDER_IMAGES, max_debug=MAX_DEBUG_ORDER_SAVES)
    if len(detections) < MIN_VIEWS_FOR_INIT:
        print(f"Valid views: {len(detections)} / {len(img_files)}")
        print("❌ View valid terlalu sedikit untuk memulai."); sys.exit(2)

    imgpoints_all_raw, files_all = [], []
    W = H = None
    for det in detections:
        files_all.append(det["file"])
        imgpoints_all_raw.append(det["image_points"].copy())
        W,H = det["img_size"]
    DIM = (W,H)

    objp = mgrid_objp(cols, rows, SQUARE_SIZE)

    # --- Auto-orient (pinhole RMS) ---
    rms_min, mapper = choose_best_mapping_pinhole(objp, imgpoints_all_raw, cols, rows, DIM, max_samples=6)
    print(f"[Auto-Orient] mapping pinhole terbaik RMS ≈ {rms_min:.2f}")
    imgpoints_all = [remap_corners_order(p, cols, rows, mapper) for p in imgpoints_all_raw]

    # --- Filter kualitas view ---
    objpoints_all, imgpoints_filt, files_filt = [], [], []
    scores_all, areas_all, conds_all = [], [], []
    for fp, pts in zip(files_all, imgpoints_all):
        ar = area_ratio_bbox(pts, W, H)
        if ar < AREA_RATIO_MIN:
            print(f"[SKIP] too small pattern: {Path(fp).name}"); continue
        condH = homography_cond(pts, cols, rows)
        if not np.isfinite(condH) or condH > HOMOGRAPHY_COND_MAX:
            print(f"[SKIP] homography ill-conditioned ({condH:.2e}): {Path(fp).name}"); continue
        objpoints_all.append(objp.copy())
        imgpoints_filt.append(pts.copy())
        files_filt.append(fp)
        scores_all.append(float(pose_score(pts)))
        areas_all.append(float(ar)); conds_all.append(float(condH))

    print(f"Valid views: {len(files_filt)} / {len(img_files)}")
    if len(files_filt) < MIN_VIEWS_FOR_INIT:
        print("❌ View valid terlalu sedikit setelah filter."); sys.exit(2)

    # --- Stage-1: init (subset terbaik) ---
    idx_sorted = np.argsort(scores_all)[::-1]
    pick = idx_sorted[:min(INIT_PICK, len(idx_sorted))]
    obj_sub = [objpoints_all[i] for i in pick]
    img_sub = [imgpoints_filt[i] for i in pick]

    try:
        rms1, K1, D1, r1, t1 = calibrate_fisheye(obj_sub, img_sub, DIM,
                                                 flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
        print(f"[Stage-1] init from {len(pick)} poses → RMS={rms1:.4f}")
    except cv2.error as e:
        print("[Stage-1 OpenCV ERROR]", e); sys.exit(2)



    # --- Stage-2: kalibrasi dengan USE_INTRINSIC_GUESS pada subset (stabilkan) ---
    keep = np.zeros(len(files_filt), dtype=bool); keep[pick] = True
    # if keep.sum() < MIN_VIEWS_FOR_INIT:
    #     print("❌ Abort: view tersisa < MIN_VIEWS_FOR_INIT sebelum Stage-2."); sys.exit(2)
    # --- sebelum Stage-2, pastikan jumlah keep >= MIN_VIEWS_FOR_INIT ---
    if keep.sum() < MIN_VIEWS_FOR_INIT:
        need = MIN_VIEWS_FOR_INIT - keep.sum()
        # urutan kandidat terbaik sudah di idx_sorted (skor pose menurun)
        add = [i for i in idx_sorted if not keep[i]][:need]
        for i in add:
            keep[i] = True
        print(f"[Auto-Bump] menambah {len(add)} view → keep={keep.sum()} untuk lewat guard Stage-2")



    def calibrate_with_mask(mask):
        obj_m = [objpoints_all[i] for i in range(len(mask)) if mask[i]]
        img_m = [imgpoints_filt[i] for i in range(len(mask)) if mask[i]]
        flags2 = (cv2.fisheye.CALIB_USE_INTRINSIC_GUESS |
                  cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
        return calibrate_fisheye(obj_m, img_m, DIM, flags2, K_init=K1, D_init=D1)

    try:
        last_ok = calibrate_with_mask(keep)
        print(f"[Stage-2] kept={keep.sum()} RMS={last_ok[0]:.4f}  ✓")
    except cv2.error as e:
        print("[Stage-2 OpenCV ERROR]", e); sys.exit(2)

    last_ok = calibrate_with_mask(keep)
    print(f"[Stage-2] kept={keep.sum()} RMS={last_ok[0]:.4f}  ✓")

    # --- Stage-3: Greedy grow (add-back) ---
    remaining = [i for i in range(len(files_filt)) if not keep[i]]
    cand_add  = sorted(remaining, key=lambda i: scores_all[i], reverse=True)

    def try_add_one(idx, base_keep, base_solution):
        new_keep = base_keep.copy(); new_keep[idx] = True
        try:
            sol = calibrate_with_mask(new_keep)
            return True, sol, new_keep
        except cv2.error:
            return False, base_solution, base_keep

    improved = True
    while improved and cand_add:
        improved = False
        best_pack = None
        rms_base  = last_ok[0]

        for i in cand_add:
            ok, sol_try, keep_try = try_add_one(i, keep, last_ok)
            if not ok: continue
            rms_new = sol_try[0]
            # terima jika membaik, atau memburuk <= ACCEPT_INCREASE
            if rms_new <= rms_base*(1.0 + ACCEPT_INCREASE):
                # pilih yang paling membaik
                if (best_pack is None) or (rms_new < best_pack[0][0]):
                    best_pack = (sol_try, keep_try, i)

        if best_pack is not None:
            last_ok, keep, added_idx = best_pack
            cand_add.remove(added_idx)
            print(f"[GROW] + {Path(files_filt[added_idx]).name} → kept={keep.sum()}  RMS={last_ok[0]:.3f}")
            improved = True

    # --- Hasil akhir ---
    final_rms, K, D, rvecs, tvecs = last_ok
    kept_indices = [i for i,k in enumerate(keep) if k]
    kept_files   = [Path(files_filt[i]).name for i in kept_indices]
    kept_full    = [files_filt[i] for i in kept_indices]

    if keep.sum() < SAVE_JSON_ONLY_IF_VIEWS:
        print(f"[Final] kept={keep.sum()} / {len(files_filt)}  RMS={final_rms:.4f}")
        print("❌ Hasil tidak disimpan: view sah terlalu sedikit."); sys.exit(2)

    print(f"[Final] kept={keep.sum()} / {len(files_filt)}  RMS={final_rms:.4f}")
    print("K =\n", K)
    print("D =", D.ravel().tolist())

    if SAVE_REPROJ_OVERLAYS:
        obj_m, img_m = to_fisheye_shapes([objpoints_all[i] for i in kept_indices],
                                         [imgpoints_filt[i] for i in kept_indices])
        for vi, (O,I) in enumerate(zip(obj_m, img_m)):
            rvec, tvec = rvecs[vi], tvecs[vi]
            proj = cv2.fisheye.projectPoints(O, rvec, tvec, K, D)[0].reshape(-1,2)
            vis = cv2.imread(kept_full[vi], cv2.IMREAD_COLOR)
            for (xg,yg),(xr,yr) in zip(I.reshape(-1,2), proj):
                cv2.drawMarker(vis,(int(xg),int(yg)), (0,255,0), cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.drawMarker(vis,(int(xr),int(yr)), (0,0,255), cv2.MARKER_CROSS, 14, 2)
            cv2.imwrite(f"_reproj_{vi:03d}.png", vis)

    out = {
        "model": "opencv_fisheye",
        "image_size": [int(W), int(H)],
        "board": {"cols": int(cols), "rows": int(rows), "square_size": float(SQUARE_SIZE)},
        "rms": float(final_rms),
        "K": K.tolist(),
        "D": D.ravel().tolist(),
        "kept_views": kept_files,
        "dropped_views": [Path(files_filt[i]).name for i in range(len(files_filt)) if i not in kept_indices]
    }
    out_path = f"{MODEL_NAME}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"✅ Saved JSON → {out_path}")

if __name__ == "__main__":
    main()
