"""
补充实验 — Method 4: SuperPoint + LightGlue
实验1: 跨帧匹配（间隔5帧、10帧）
实验2: 人工光照扰动（伽马变换：变暗 γ=2.5 / 变亮 γ=0.4）

序列: V1_01_easy / V1_03_difficult / MH_04_difficult
输出:
  images -> font/results/qulitative_analysis_enhancement/<exp>/<seq>/method4_superpoint_lightglue/
              matching.png
  stats  -> font/results/qulitative_analysis_enhancement/stats_supp_m4.txt
"""

import cv2
import numpy as np
import os
import glob
import torch
from lightglue import SuperPoint, LightGlue
from lightglue.utils import numpy_image_to_torch, rbd

# ─── Config ──────────────────────────────────────────────────────────────────

SEQUENCES = {
    "V1_01_easy":      "/root/autodl-tmp/vicon_room1/V1_01_easy/mav0/cam0/data",
    "V1_03_difficult": "/root/autodl-tmp/vicon_room1/V1_03_difficult/mav0/cam0/data",
    "MH_04_difficult": "/root/autodl-tmp/machine_hall/MH_04_difficult/mav0/cam0/data",
}
BASE_OUT     = "/root/proj/font/results/qulitative_analysis_enhancement"
METHOD_DIR   = "method4_superpoint_lightglue"
N_STAT_PAIRS = 50
MAX_KPS      = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

GREEN = (0, 255, 0)
RED   = (0, 0, 255)

# ─── 模型初始化（全局只加载一次）─────────────────────────────────────────────
print("Loading SuperPoint + LightGlue ...")
extractor = SuperPoint(max_num_keypoints=MAX_KPS).eval().to(DEVICE)
matcher   = LightGlue(features="superpoint").eval().to(DEVICE)
print("Models ready.\n")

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

# ─── SuperPoint + LightGlue 推理 ─────────────────────────────────────────────

def run_superpoint_lightglue(img1_gray, img2_gray):
    def to_tensor(gray):
        t = numpy_image_to_torch(gray)
        return t.unsqueeze(0).to(DEVICE)

    t1 = to_tensor(img1_gray)
    t2 = to_tensor(img2_gray)
    with torch.no_grad():
        feat1 = extractor({"image": t1})
        feat2 = extractor({"image": t2})
        matches_out = matcher({"image0": {**feat1, "image": t1},
                               "image1": {**feat2, "image": t2}})
    feat1       = rbd(feat1)
    feat2       = rbd(feat2)
    matches_out = rbd(matches_out)

    kps1_all  = feat1["keypoints"].cpu().numpy()
    kps2_all  = feat2["keypoints"].cpu().numpy()
    match_idx = matches_out["matches"].cpu().numpy()

    if len(match_idx) == 0:
        empty = np.empty((0, 2), dtype=np.float32)
        return kps1_all, empty, empty, np.zeros(0, bool), float("nan")

    kps1_m = kps1_all[match_idx[:, 0]]
    kps2_m = kps2_all[match_idx[:, 1]]
    mask, _, err = ransac_filter(kps1_m, kps2_m)
    return kps1_all, kps1_m, kps2_m, mask, err

# ─── 统计单个条件 ─────────────────────────────────────────────────────────────

def run_condition(seq_name, pairs_info, exp_subdir, condition_label,
                  report_lines, save_vis=True):
    """
    pairs_info: list of (img1g, img2g, img1c, img2c)
    exp_subdir: 输出子目录（相对于 BASE_OUT）
    """
    report_lines.append(f"\n  条件: {condition_label}  (帧对数: {len(pairs_info)})")
    report_lines.append("  " + "-" * 80)
    report_lines.append(
        f"  {'方法':<36} {'①N_det':>7} {'②N_match':>9} "
        f"{'③匹配率':>8} {'④内点率':>8} {'⑤重投影(px)':>13}"
    )
    report_lines.append("  " + "-" * 80)

    n_det_l, n_match_l, mr_l, ir_l, rp_l = [], [], [], [], []
    vis_done = False

    for pi, (img1g, img2g, img1c, img2c) in enumerate(pairs_info):
        kps1_all, kps1_m, kps2_m, mask, reproj_err = \
            run_superpoint_lightglue(img1g, img2g)
        n_det   = len(kps1_all)
        n_match = len(kps1_m)
        n_in    = int(mask.sum())
        mr = n_match / n_det  if n_det   > 0 else 0.0
        ir = n_in    / n_match if n_match > 0 else 0.0
        n_det_l.append(n_det);  n_match_l.append(n_match)
        mr_l.append(mr);        ir_l.append(ir)
        if not np.isnan(reproj_err):
            rp_l.append(reproj_err)

        if save_vis and not vis_done:
            out_dir = os.path.join(BASE_OUT, exp_subdir, METHOD_DIR)
            print(f"  [{METHOD_DIR}] saving visualizations ...")
            save_img(draw_keypoints(img1c, kps1_all),
                     os.path.join(out_dir, "frame1_keypoints.png"))
            save_img(draw_keypoints(img2c, kps2_m),
                     os.path.join(out_dir, "frame2_keypoints.png"))
            if n_match > 0:
                im = mask if len(mask) == n_match else np.ones(n_match, bool)
                save_img(draw_matches(img1c, kps1_m, img2c, kps2_m, im),
                         os.path.join(out_dir, "matching.png"))
            vis_done = True

        if (pi + 1) % 10 == 0:
            print(f"    [{seq_name}] {pi+1}/{len(pairs_info)} pairs ...")

    avg_det = np.mean(n_det_l)   if n_det_l   else float("nan")
    avg_mat = np.mean(n_match_l) if n_match_l else float("nan")
    avg_mr  = np.mean(mr_l)      if mr_l      else float("nan")
    avg_ir  = np.mean(ir_l)      if ir_l      else float("nan")
    avg_rp  = np.mean(rp_l)      if rp_l      else float("nan")
    rp_str  = f"{avg_rp:.3f}" if not np.isnan(avg_rp) else "N/A"

    mname = "method4_superpoint_lightglue"
    print(f"    {mname:<36}  det={avg_det:6.1f}  match={avg_mat:6.1f}"
          f"  MR={avg_mr:.3f}  IR={avg_ir:.3f}  reproj={rp_str}px")
    report_lines.append(
        f"  {mname:<36} {avg_det:>7.1f} {avg_mat:>9.1f}"
        f" {avg_mr:>8.3f} {avg_ir:>8.3f} {rp_str:>13}"
    )

# ─── 主循环 ───────────────────────────────────────────────────────────────────

report = []
report.append("=" * 96)
report.append("  补充实验报告 — Method 4: SuperPoint + LightGlue")
report.append("  实验1: 跨帧匹配 (间隔1帧 vs 5帧 vs 10帧)")
report.append("  实验2: 人工光照扰动 (正常 vs 变暗γ=2.5 vs 变亮γ=0.4)")
report.append("=" * 96)

# ══════════════════════════════════════════════════════════════════════════════
# 实验1: 跨帧匹配
# ══════════════════════════════════════════════════════════════════════════════
report.append("\n")
report.append("█" * 96)
report.append("  补充实验1: 跨帧匹配（帧间距越大 → 运动越大 → SP+LG相对KLT优势更明显）")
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
        pairs_info = []
        for i in range(max_pairs):
            img1g = cv2.imread(imgs[i],         cv2.IMREAD_GRAYSCALE)
            img2g = cv2.imread(imgs[i + gap],   cv2.IMREAD_GRAYSCALE)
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
report.append("  γ=2.5 变暗 (进隧道), γ=0.4 变亮 (逆光)  — SP+LG 因学习特征保持稳定")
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
report.append("  ① N_det   : SuperPoint 每帧平均检测点数")
report.append("  ② N_match : LightGlue 帧间匹配点数")
report.append("  ③ 匹配率  = ②/①")
report.append("  ④ 内点率  = RANSAC(F矩阵)内点 / ②  （核心指标）")
report.append("  ⑤ 重投影  = 内点集平均 Sampson 误差（像素）")
report.append("=" * 96)

os.makedirs(BASE_OUT, exist_ok=True)
stats_path = os.path.join(BASE_OUT, "stats_supp_m4.txt")
with open(stats_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report) + "\n")

print(f"\nStats report -> {stats_path}")
print("Done.")
