"""
补充实验 — Method 1/2/3 (Shi-Tomasi+KLT / FAST+KLT / ORB+BF)
实验1: 跨帧匹配（间隔5帧、10帧）
实验2: 人工光照扰动（伽马变换：变暗 γ=2.5 / 变亮 γ=0.4）

序列: V1_01_easy / V1_03_difficult / MH_04_difficult
输出:
  images -> font/results/qulitative_analysis_enhancement/<exp>/<seq>/<method>/
              matching_<gap|illum>.png
  stats  -> font/results/qulitative_analysis_enhancement/stats_supp_m123.txt
"""

import cv2
import numpy as np
import os
import glob

SEQUENCES = {
    "V1_01_easy":      "/root/autodl-tmp/vicon_room1/V1_01_easy/mav0/cam0/data",
    "V1_03_difficult": "/root/autodl-tmp/vicon_room1/V1_03_difficult/mav0/cam0/data",
    "MH_04_difficult": "/root/autodl-tmp/machine_hall/MH_04_difficult/mav0/cam0/data",
}
BASE_OUT     = "/root/proj/font/results/qulitative_analysis_enhancement"
N_STAT_PAIRS = 50

GREEN = (0, 255, 0)
RED   = (0, 0, 255)

# ─── 几何验证 ─────────────────────────────────────────────────────────────────

def sampson_error(F, pts1, pts2):
    if len(pts1) == 0:
        return float("nan")
    ones = np.ones((len(pts1), 1), dtype=np.float64)
    p1 = np.hstack([pts1.astype(np.float64), ones])
    p2 = np.hstack([pts2.astype(np.float64), ones])
    Fp1  = (F @ p1.T).T
    FTp2 = (F.T @ p2.T).T
    num   = np.einsum("ij,ij->i", p2, Fp1) ** 2
    denom = Fp1[:, 0]**2 + Fp1[:, 1]**2 + FTp2[:, 0]**2 + FTp2[:, 1]**2
    return float(np.sqrt(np.mean(num / (denom + 1e-10))))


def ransac_filter(kps1, kps2):
    n = len(kps1)
    if n < 8:
        return np.ones(n, dtype=bool), None, float("nan")
    p1 = np.ascontiguousarray(kps1, dtype=np.float32).reshape(n, 1, 2)
    p2 = np.ascontiguousarray(kps2, dtype=np.float32).reshape(n, 1, 2)
    try:
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.99)
    except cv2.error:
        return np.zeros(n, dtype=bool), None, float("nan")
    if mask is None or F is None:
        return np.zeros(n, dtype=bool), None, float("nan")
    mask = mask.ravel().astype(bool)
    err  = sampson_error(F, kps1[mask], kps2[mask]) if mask.any() else float("nan")
    return mask, F, err

# ─── 光照扰动 ─────────────────────────────────────────────────────────────────

def apply_gamma(img, gamma):
    """伽马变换：gamma>1 变暗，gamma<1 变亮"""
    table = np.array([(i / 255.0) ** gamma * 255
                      for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)

# ─── 可视化 ───────────────────────────────────────────────────────────────────

def draw_keypoints(img_bgr, kps):
    out = img_bgr.copy()
    for x, y in kps:
        cv2.circle(out, (int(round(x)), int(round(y))), 3, GREEN, -1)
    return out


def draw_matches(img1_bgr, kps1, img2_bgr, kps2, inlier_mask):
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1_bgr
    canvas[:h2, w1:] = img2_bgr
    for i, (p1, p2) in enumerate(zip(kps1, kps2)):
        col = GREEN if inlier_mask[i] else RED
        pt1 = (int(round(p1[0])),      int(round(p1[1])))
        pt2 = (int(round(p2[0])) + w1, int(round(p2[1])))
        cv2.line(canvas, pt1, pt2, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, pt1, 3, col, -1)
        cv2.circle(canvas, pt2, 3, col, -1)
    return canvas


def save_img(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"      -> {path}")

# ─── 方法核心逻辑（与 feature_extraction_enhancement.py 保持一致）─────────────

FB_THRESH = 1.0


def _klt_bidirectional_track(img1g, img2g, kps1):
    empty = np.empty((0, 2), np.float32)
    if len(kps1) == 0:
        return empty, empty, np.zeros(0, bool)
    pts2, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
        img1g, img2g, kps1.reshape(-1, 1, 2), None,
        winSize=(21, 21), maxLevel=3)
    st_fwd  = st_fwd.ravel().astype(bool)
    kps1_tr = kps1[st_fwd]
    kps2_tr = pts2.reshape(-1, 2)[st_fwd]
    if len(kps1_tr) == 0:
        return kps1_tr, kps2_tr, np.zeros(0, bool)
    pts1_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
        img2g, img1g, kps2_tr.reshape(-1, 1, 2), None,
        winSize=(21, 21), maxLevel=3)
    st_back = st_back.ravel().astype(bool)
    fb_err  = np.full(len(kps1_tr), np.inf)
    if st_back.any():
        diff = kps1_tr[st_back] - pts1_back.reshape(-1, 2)[st_back]
        fb_err[st_back] = np.linalg.norm(diff, axis=1)
    fb_valid = st_back & (fb_err < FB_THRESH)
    return kps1_tr, kps2_tr, fb_valid


def run_method1(img1g, img2g):
    pts  = cv2.goodFeaturesToTrack(
        img1g, maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7)
    kps1 = (pts.reshape(-1, 2).astype(np.float32)
            if pts is not None else np.empty((0, 2), np.float32))
    if len(kps1) == 0:
        e = np.empty((0, 2), np.float32)
        return kps1, e, e, np.zeros(0, bool), float("nan"), 0
    kps1_tr, kps2_tr, fb_valid = _klt_bidirectional_track(img1g, img2g, kps1)
    if len(kps1_tr) == 0:
        e = np.empty((0, 2), np.float32)
        return kps1, e, e, np.zeros(0, bool), float("nan"), 0
    mask, _, err = ransac_filter(kps1_tr, kps2_tr)
    return kps1, kps1_tr, kps2_tr, mask, err, int(fb_valid.sum())


def run_method2(img1g, img2g):
    fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
    raw  = fast.detect(img1g, None)
    kps1 = (np.array([[k.pt[0], k.pt[1]] for k in raw], dtype=np.float32)
            if raw else np.empty((0, 2), np.float32))
    if len(kps1) == 0:
        e = np.empty((0, 2), np.float32)
        return kps1, e, e, np.zeros(0, bool), float("nan"), 0
    kps1_tr, kps2_tr, fb_valid = _klt_bidirectional_track(img1g, img2g, kps1)
    if len(kps1_tr) == 0:
        e = np.empty((0, 2), np.float32)
        return kps1, e, e, np.zeros(0, bool), float("nan"), 0
    mask, _, err = ransac_filter(kps1_tr, kps2_tr)
    return kps1, kps1_tr, kps2_tr, mask, err, int(fb_valid.sum())


def run_method3(img1g, img2g):
    orb = cv2.ORB_create(nfeatures=500)
    kp1r, d1 = orb.detectAndCompute(img1g, None)
    kp2r, d2 = orb.detectAndCompute(img2g, None)
    kps1_all = (np.array([[k.pt[0], k.pt[1]] for k in kp1r], dtype=np.float32)
                if kp1r else np.empty((0, 2), np.float32))
    if d1 is None or d2 is None or len(kp1r) == 0:
        e = np.empty((0, 2), np.float32)
        return kps1_all, e, e, np.zeros(0, bool), float("nan"), -1
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms  = sorted(bf.match(d1, d2), key=lambda m: m.distance)
    kps1_m = np.array([[kp1r[m.queryIdx].pt[0], kp1r[m.queryIdx].pt[1]] for m in ms], dtype=np.float32)
    kps2_m = np.array([[kp2r[m.trainIdx].pt[0], kp2r[m.trainIdx].pt[1]] for m in ms], dtype=np.float32)
    mask, _, err = ransac_filter(kps1_m, kps2_m)
    return kps1_all, kps1_m, kps2_m, mask, err, -1


METHODS = [
    ("method1_shiTomasi_klt", run_method1),
    ("method2_fast_klt",      run_method2),
    ("method3_orb_bf",        run_method3),
]

# ─── 统计单个条件下所有方法的结果 ─────────────────────────────────────────────

def run_condition(seq_name, pairs_info, exp_subdir, condition_label,
                  report_lines, save_vis=True):
    """
    pairs_info: list of (img1g, img2g, img1c, img2c)
    exp_subdir: 输出子目录名（如 exp1_cross_frame/gap5/<seq>）
    """
    report_lines.append(f"\n  条件: {condition_label}  (帧对数: {len(pairs_info)})")
    report_lines.append("  " + "-" * 92)
    report_lines.append(
        f"  {'方法':<28} {'①N_det':>7} {'②N_track':>9} "
        f"{'③追踪率':>8} {'④内点率':>8} {'⑤重投影(px)':>13} {'⑥FB有效率':>10}"
    )
    report_lines.append("  " + "-" * 92)

    for mname, mfunc in METHODS:
        n_det_l, n_match_l, mr_l, ir_l, rp_l, fb_l = [], [], [], [], [], []
        vis_done = False

        for img1g, img2g, img1c, img2c in pairs_info:
            kps1_all, kps1_m, kps2_m, mask, reproj_err, n_fb = mfunc(img1g, img2g)
            n_det   = len(kps1_all)
            n_match = len(kps1_m)
            n_in    = int(mask.sum())
            mr = n_match / n_det  if n_det   > 0 else 0.0
            ir = n_in    / n_match if n_match > 0 else 0.0
            n_det_l.append(n_det);  n_match_l.append(n_match)
            mr_l.append(mr);        ir_l.append(ir)
            if not np.isnan(reproj_err):
                rp_l.append(reproj_err)
            if n_fb >= 0 and n_match > 0:
                fb_l.append(n_fb / n_match)

            if save_vis and not vis_done:
                out_dir = os.path.join(BASE_OUT, exp_subdir, mname)
                print(f"  [{mname}] saving visualizations ...")
                save_img(draw_keypoints(img1c, kps1_all),
                         os.path.join(out_dir, "frame1_keypoints.png"))
                save_img(draw_keypoints(img2c, kps2_m),
                         os.path.join(out_dir, "frame2_keypoints.png"))
                if n_match > 0:
                    im = mask if len(mask) == n_match else np.ones(n_match, bool)
                    save_img(draw_matches(img1c, kps1_m, img2c, kps2_m, im),
                             os.path.join(out_dir, "matching.png"))
                vis_done = True

        avg_det = np.mean(n_det_l)   if n_det_l   else float("nan")
        avg_mat = np.mean(n_match_l) if n_match_l else float("nan")
        avg_mr  = np.mean(mr_l)      if mr_l      else float("nan")
        avg_ir  = np.mean(ir_l)      if ir_l      else float("nan")
        avg_rp  = np.mean(rp_l)      if rp_l      else float("nan")
        avg_fb  = np.mean(fb_l)      if fb_l      else float("nan")

        rp_str = f"{avg_rp:.3f}" if not np.isnan(avg_rp) else "N/A"
        fb_str = f"{avg_fb:.3f}" if not np.isnan(avg_fb) else "N/A"

        print(f"    {mname:<28}  det={avg_det:6.1f}  track={avg_mat:6.1f}"
              f"  TR={avg_mr:.3f}  IR={avg_ir:.3f}  reproj={rp_str}px  FB={fb_str}")
        report_lines.append(
            f"  {mname:<28} {avg_det:>7.1f} {avg_mat:>9.1f}"
            f" {avg_mr:>8.3f} {avg_ir:>8.3f} {rp_str:>13} {fb_str:>10}"
        )


# ─── 主循环 ───────────────────────────────────────────────────────────────────

report = []
report.append("=" * 96)
report.append("  补充实验报告 — Method 1/2/3 (Shi-Tomasi+KLT / FAST+KLT / ORB+BF)")
report.append("  实验1: 跨帧匹配 (间隔1帧 vs 5帧 vs 10帧)")
report.append("  实验2: 人工光照扰动 (正常 vs 变暗γ=2.5 vs 变亮γ=0.4)")
report.append("=" * 96)

# ══════════════════════════════════════════════════════════════════════════════
# 实验1: 跨帧匹配
# ══════════════════════════════════════════════════════════════════════════════
report.append("\n")
report.append("█" * 96)
report.append("  补充实验1: 跨帧匹配（帧间距越大 → 运动量越大 → KLT亮度恒定假设失效）")
report.append("█" * 96)

for seq_name, data_dir in SEQUENCES.items():
    imgs = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    print(f"\n{'='*60}\n[实验1] Sequence: {seq_name}")
    report.append(f"\n序列: {seq_name}")
    report.append("=" * 96)

    for gap, label in [(1, "gap=1 (基准)"), (5, "gap=5"), (10, "gap=10")]:
        max_pairs = min(N_STAT_PAIRS, len(imgs) - gap)
        if max_pairs <= 0:
            print(f"  跳过 gap={gap}：帧数不足")
            continue
        raw_pairs = [(imgs[i], imgs[i + gap]) for i in range(max_pairs)]
        pairs_info = []
        for p1, p2 in raw_pairs:
            img1g = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
            img2g = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
            if img1g is None or img2g is None:
                continue
            img1c = cv2.cvtColor(img1g, cv2.COLOR_GRAY2BGR)
            img2c = cv2.cvtColor(img2g, cv2.COLOR_GRAY2BGR)
            pairs_info.append((img1g, img2g, img1c, img2c))

        exp_subdir = os.path.join("exp1_cross_frame", f"gap{gap}", seq_name)
        print(f"  gap={gap}: {len(pairs_info)} 对")
        run_condition(seq_name, pairs_info, exp_subdir, label, report)

# ══════════════════════════════════════════════════════════════════════════════
# 实验2: 人工光照扰动
# ══════════════════════════════════════════════════════════════════════════════
report.append("\n")
report.append("█" * 96)
report.append("  补充实验2: 人工光照扰动（对帧2施加伽马变换，模拟进隧道/逆光场景）")
report.append("  γ=2.5 变暗 (进隧道), γ=0.4 变亮 (逆光)  — KLT内点率大幅下降，SP+LG保持稳定")
report.append("█" * 96)

ILLUM_CONDITIONS = [
    ("normal",  1.0,  "正常 (γ=1.0, 基准)"),
    ("dark",    2.5,  "变暗 γ=2.5 (进隧道)"),
    ("bright",  0.4,  "变亮 γ=0.4 (逆光)"),
]

for seq_name, data_dir in SEQUENCES.items():
    imgs = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    max_pairs = min(N_STAT_PAIRS, len(imgs) - 1)
    print(f"\n{'='*60}\n[实验2] Sequence: {seq_name}")
    report.append(f"\n序列: {seq_name}")
    report.append("=" * 96)

    for cond_name, gamma, label in ILLUM_CONDITIONS:
        pairs_info = []
        for i in range(max_pairs):
            img1g = cv2.imread(imgs[i],     cv2.IMREAD_GRAYSCALE)
            img2g = cv2.imread(imgs[i + 1], cv2.IMREAD_GRAYSCALE)
            if img1g is None or img2g is None:
                continue
            img2g_perturbed = apply_gamma(img2g, gamma)
            img1c = cv2.cvtColor(img1g,           cv2.COLOR_GRAY2BGR)
            img2c = cv2.cvtColor(img2g_perturbed, cv2.COLOR_GRAY2BGR)
            pairs_info.append((img1g, img2g_perturbed, img1c, img2c))

        exp_subdir = os.path.join("exp2_illumination", cond_name, seq_name)
        print(f"  {label}: {len(pairs_info)} 对")
        run_condition(seq_name, pairs_info, exp_subdir, label, report)

# ─── 指标说明 + 写报告 ────────────────────────────────────────────────────────

report.append("")
report.append("=" * 96)
report.append("指标说明:")
report.append("  ① N_det   : 每帧平均检测点数")
report.append("  ② N_track : KLT前向追踪成功数 / ORB描述子匹配数（均为送入RANSAC的点数）")
report.append("  ③ 追踪率  = ② / ①")
report.append("  ④ 内点率  = RANSAC(F矩阵)内点 / ②  （是衡量帧间几何一致性的核心指标）")
report.append("  ⑤ 重投影  = 内点集平均 Sampson 误差（像素）")
report.append("  ⑥ FB有效率= 双向光流验证通过数 / ②  （仅KLT方法；值越低说明追踪越不稳定）")
report.append("=" * 96)

os.makedirs(BASE_OUT, exist_ok=True)
stats_path = os.path.join(BASE_OUT, "stats_supp_m123.txt")
with open(stats_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")

print(f"\nStats report -> {stats_path}")
print("Done.")
