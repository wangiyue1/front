"""
特征提取与匹配对比实验 - Method 1/2/3
序列: V1_01_easy / V1_03_difficult / MH_04_difficult
输出:
  images -> font/results/qualitative_analysis/<seq>/<method>/
              frame1_keypoints.png  (绿点标注帧1特征点)
              frame2_keypoints.png  (绿点标注帧2特征点)
              matching.png          (并排匹配图, 绿=内点, 红=外点)
  stats  -> font/results/qualitative_analysis/stats_report.txt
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
BASE_OUT    = "/root/proj/font/results/qualitative_analysis"
N_STAT_PAIRS = 50   # 统计用帧对数

GREEN = (0, 255, 0)
RED   = (0, 0, 255)

# ─── 几何验证 ─────────────────────────────────────────────────────────────────

def sampson_error(F, pts1, pts2):
    """均值 Sampson 距离（像素）"""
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
    """RANSAC + F矩阵，返回 (inlier_mask, F, reproj_error)"""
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

# ─── 可视化 ───────────────────────────────────────────────────────────────────

def draw_keypoints(img_bgr, kps):
    out = img_bgr.copy()
    for x, y in kps:
        cv2.circle(out, (int(round(x)), int(round(y))), 3, GREEN, -1)
    return out


def draw_matches(img1_bgr, kps1, img2_bgr, kps2, inlier_mask):
    """并排匹配图：绿色=内点, 红色=外点"""
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1]  = img1_bgr
    canvas[:h2, w1:]  = img2_bgr
    for i, (p1, p2) in enumerate(zip(kps1, kps2)):
        col = GREEN if inlier_mask[i] else RED
        pt1 = (int(round(p1[0])),       int(round(p1[1])))
        pt2 = (int(round(p2[0])) + w1,  int(round(p2[1])))
        cv2.line(canvas, pt1, pt2, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, pt1, 3, col, -1)
        cv2.circle(canvas, pt2, 3, col, -1)
    return canvas


def save_img(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
    print(f"      -> {path}")

# ─── 每种方法的核心逻辑 ───────────────────────────────────────────────────────

# 前向-后向误差阈值（像素）：超过此值判定为误追踪
FB_THRESH = 1.0

def _klt_bidirectional_track(img1g, img2g, kps1):
    """
    前向 + 双向验证 KLT 追踪。

    返回:
      kps1_tr  : 前向追踪成功的所有原始点 (N_fwd, 2) — 全部送入 RANSAC
      kps2_tr  : 对应帧2坐标            (N_fwd, 2)
      fb_valid : 通过双向误差验证的布尔掩码 (N_fwd,)
    """
    empty = np.empty((0, 2), np.float32)
    if len(kps1) == 0:
        return empty, empty, np.zeros(0, bool)

    # 前向追踪
    pts2, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
        img1g, img2g, kps1.reshape(-1, 1, 2), None,
        winSize=(21, 21), maxLevel=3)
    st_fwd = st_fwd.ravel().astype(bool)
    kps1_tr = kps1[st_fwd]
    kps2_tr = pts2.reshape(-1, 2)[st_fwd]

    if len(kps1_tr) == 0:
        return kps1_tr, kps2_tr, np.zeros(0, bool)

    # 后向追踪：把帧2中的追踪点投回帧1
    pts1_back, st_back, _ = cv2.calcOpticalFlowPyrLK(
        img2g, img1g, kps2_tr.reshape(-1, 1, 2), None,
        winSize=(21, 21), maxLevel=3)
    st_back = st_back.ravel().astype(bool)

    # 前向-后向重投影误差
    fb_err = np.full(len(kps1_tr), np.inf)
    if st_back.any():
        diff = kps1_tr[st_back] - pts1_back.reshape(-1, 2)[st_back]
        fb_err[st_back] = np.linalg.norm(diff, axis=1)

    # 双向验证掩码（后向追踪成功 且 误差 < 阈值）
    fb_valid = st_back & (fb_err < FB_THRESH)
    return kps1_tr, kps2_tr, fb_valid


def run_method1(img1g, img2g):
    """Method 1: Shi-Tomasi + KLT (双向光流验证)"""
    pts = cv2.goodFeaturesToTrack(
        img1g, maxCorners=500, qualityLevel=0.01, minDistance=7, blockSize=7)
    kps1 = (pts.reshape(-1, 2).astype(np.float32)
            if pts is not None else np.empty((0, 2), np.float32))
    if len(kps1) == 0:
        empty = np.empty((0, 2), np.float32)
        return kps1, empty, empty, np.zeros(0, bool), float("nan"), 0

    kps1_tr, kps2_tr, fb_valid = _klt_bidirectional_track(img1g, img2g, kps1)
    if len(kps1_tr) == 0:
        empty = np.empty((0, 2), np.float32)
        return kps1, empty, empty, np.zeros(0, bool), float("nan"), 0

    # RANSAC 对全部前向追踪点（含双向验证失败的），内点率更真实
    mask, _, err = ransac_filter(kps1_tr, kps2_tr)
    return kps1, kps1_tr, kps2_tr, mask, err, int(fb_valid.sum())


def run_method2(img1g, img2g):
    """Method 2: FAST + KLT (双向光流验证)"""
    fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
    raw  = fast.detect(img1g, None)
    kps1 = (np.array([[k.pt[0], k.pt[1]] for k in raw], dtype=np.float32)
            if raw else np.empty((0, 2), np.float32))
    if len(kps1) == 0:
        empty = np.empty((0, 2), np.float32)
        return kps1, empty, empty, np.zeros(0, bool), float("nan"), 0

    kps1_tr, kps2_tr, fb_valid = _klt_bidirectional_track(img1g, img2g, kps1)
    if len(kps1_tr) == 0:
        empty = np.empty((0, 2), np.float32)
        return kps1, empty, empty, np.zeros(0, bool), float("nan"), 0

    # RANSAC 对全部前向追踪点（含双向验证失败的），内点率更真实
    mask, _, err = ransac_filter(kps1_tr, kps2_tr)
    return kps1, kps1_tr, kps2_tr, mask, err, int(fb_valid.sum())


def run_method3(img1g, img2g):
    """Method 3: ORB + BFMatcher (描述子匹配，无需双向验证)"""
    orb = cv2.ORB_create(nfeatures=500)
    kp1r, d1 = orb.detectAndCompute(img1g, None)
    kp2r, d2 = orb.detectAndCompute(img2g, None)
    kps1_all = (np.array([[k.pt[0], k.pt[1]] for k in kp1r], dtype=np.float32)
                if kp1r else np.empty((0, 2), np.float32))
    if d1 is None or d2 is None or len(kp1r) == 0:
        empty = np.empty((0, 2), np.float32)
        return kps1_all, empty, empty, np.zeros(0, bool), float("nan"), -1

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = sorted(bf.match(d1, d2), key=lambda m: m.distance)
    kps1_m = np.array([[kp1r[m.queryIdx].pt[0], kp1r[m.queryIdx].pt[1]] for m in ms], dtype=np.float32)
    kps2_m = np.array([[kp2r[m.trainIdx].pt[0], kp2r[m.trainIdx].pt[1]] for m in ms], dtype=np.float32)
    mask, _, err = ransac_filter(kps1_m, kps2_m)
    # -1 表示该方法不使用双向验证，占位保持返回元组统一
    return kps1_all, kps1_m, kps2_m, mask, err, -1


METHODS = [
    ("method1_shiTomasi_klt", run_method1),
    ("method2_fast_klt",      run_method2),
    ("method3_orb_bf",        run_method3),
]

# ─── 主循环 ───────────────────────────────────────────────────────────────────
report = []
report.append("=" * 76)
report.append("  特征提取与匹配对比实验 — 定性分析统计报告")
report.append("  序列梯度: V1_01_easy (简单) / V1_03_difficult (困难) / MH_04_difficult (困难)")
report.append("=" * 76)

for seq_name, data_dir in SEQUENCES.items():
    imgs  = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    pairs = [(imgs[i], imgs[i + 1]) for i in range(min(N_STAT_PAIRS, len(imgs) - 1))]
    print(f"\n{'='*60}\nSequence: {seq_name}  ({len(pairs)} pairs)")

    report.append(f"\n序列: {seq_name}  (统计帧对数: {len(pairs)})")
    report.append("-" * 90)
    report.append(f"  {'方法':<28} {'①N_det':>7} {'②N_track':>9} "
                  f"{'③追踪率':>8} {'④内点率':>8} {'⑤重投影误差(px)':>16} {'⑥FB有效率':>10}")
    report.append("  " + "-" * 88)

    for mname, mfunc in METHODS:
        n_det_l, n_match_l, mr_l, ir_l, rp_l, fb_l = [], [], [], [], [], []
        vis_done = False

        for pi, (p1, p2) in enumerate(pairs):
            img1g = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
            img2g = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
            if img1g is None or img2g is None:
                continue

            kps1_all, kps1_m, kps2_m, mask, reproj_err, n_fb = mfunc(img1g, img2g)

            n_det   = len(kps1_all)
            n_match = len(kps1_m)
            n_in    = int(mask.sum())
            mr = n_match / n_det if n_det > 0 else 0.0
            ir = n_in / n_match  if n_match > 0 else 0.0

            n_det_l.append(n_det);  n_match_l.append(n_match)
            mr_l.append(mr);        ir_l.append(ir)
            if not np.isnan(reproj_err):
                rp_l.append(reproj_err)
            # n_fb >= 0 表示 KLT 方法，-1 表示描述子方法（不统计）
            if n_fb >= 0 and n_match > 0:
                fb_l.append(n_fb / n_match)

            # 第一帧对可视化
            if not vis_done:
                out_dir = os.path.join(BASE_OUT, seq_name, mname)
                img1c   = cv2.cvtColor(img1g, cv2.COLOR_GRAY2BGR)
                img2c   = cv2.cvtColor(img2g, cv2.COLOR_GRAY2BGR)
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

        fb_str = f"{avg_fb:.3f}" if not np.isnan(avg_fb) else "N/A"
        rp_str = f"{avg_rp:.3f}" if not np.isnan(avg_rp) else "N/A"

        print(f"  {mname:<28}  det={avg_det:6.1f}  track={avg_mat:6.1f}"
              f"  TR={avg_mr:.3f}  IR={avg_ir:.3f}  reproj={rp_str}px"
              f"  FB={fb_str}")

        report.append(
            f"  {mname:<28} {avg_det:>7.1f} {avg_mat:>9.1f}"
            f" {avg_mr:>8.3f} {avg_ir:>8.3f} {rp_str:>16} {fb_str:>10}"
        )

report.append("")
report.append("=" * 90)
report.append("指标说明:")
report.append("  ① N_det   : 每帧平均检测点数")
report.append("  ② N_track : KLT前向追踪成功数 / ORB描述子匹配数（均为送入RANSAC的点数）")
report.append("  ③ 追踪率  = ② / ①  （KLT该值偏高属正常，不应与描述子匹配率直接比较）")
report.append("  ④ 内点率  = RANSAC(F矩阵)内点 / ②  （KLT含双向验证失败点，更真实）")
report.append("  ⑤ 重投影  = 内点集平均 Sampson 误差（像素）")
report.append("  ⑥ FB有效率= 双向光流验证通过数 / ②  （仅KLT方法，衡量追踪稳定性）")
report.append("             ORB方法显示 N/A（描述子方法不适用双向验证）")
report.append("=" * 90)

stats_path = os.path.join(BASE_OUT, "stats_report.txt")
os.makedirs(BASE_OUT, exist_ok=True)
with open(stats_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")

print(f"\nStats report -> {stats_path}")
print("Done.")
