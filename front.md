# 特征提取与匹配算法对比实验设计

## 1 实验目标

本实验旨在对比四种特征提取与匹配方法在视觉 SLAM / VIO 系统中的性能，包括传统方法和深度学习方法，重点评估以下方面：

### 定性分析
**对每对图像帧:**
1. 检测特征点 → 记录 N_det
2. 匹配特征点 → 记录 N_match, 匹配率
3. RANSAC + F矩阵 → 记录内点率, 重投影误差
4. 可视化：在图像上画出匹配点对（绿色=内点，红色=外点）

**选3个序列形成梯度对比:**
选3个序列：V1_01 / MH_04 / V1_03
对4种方法每个序列统计：
  ① 每帧平均检测点数
  ② 帧间匹配点数
  ③ 匹配率 = 匹配数/检测数
  ④ 内点率（RANSAC后）
  ⑤ 平均重投影误差（像素）
  ⑥ 可视化匹配图（至少各序列各方法一张）



### 定量分析
1. **检测稳定性**：在不同视角或不同光照下重复检测到同一物理点的能力。
2. **匹配精度**：匹配点对的几何一致性和重投影误差。
3. **计算效率**：每帧图像的检测与匹配耗时。
4. **退化场景鲁棒性**：低纹理、运动模糊和暗光环境下特征点保留率。

对比方法如下：

| 方法 | 特征检测 | 特征匹配 |
|------|-----------|-----------|
| Method 1 | Shi-Tomasi | KLT Optical Flow |
| Method 2 | FAST | KLT Optical Flow |
| Method 3 | ORB | BFMatcher |
| Method 4 | SuperPoint | LightGlue |

---

## 2 实验步骤

### Step 1 数据集准备
- 选用 HPatches 数据集进行标准特征评测（提供 Ground Truth Homography）。
- 选用 EuRoC MAV 或 TUM RGB-D 数据集进行系统级 SLAM / VIO 测试。
- 从数据集中提取连续帧 `(I_t, I_{t+1})`。

### Step 2 特征检测
- **Shi-Tomasi**: `cv2.goodFeaturesToTrack()`
- **FAST**: `cv2.FastFeatureDetector_create()`
- **ORB**: `cv2.ORB_create()`
- **SuperPoint**: 使用 GitHub 上预训练模型生成特征点与描述子

### Step 3 特征匹配
- **Shi-Tomasi / FAST**: KLT 光流 `cv2.calcOpticalFlowPyrLK()`
- **ORB**: BFMatcher `cv2.BFMatcher()`
- **SuperPoint**: LightGlue 匹配器

### Step 4 几何验证
- 使用 RANSAC 估计单应矩阵：
  ```python
  H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)