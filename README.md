# lidar_intensity_image_loop — LiDAR Intensity-Image Loop Closure

**用「面片强度图 + 视觉位置识别」做点云回环检索（LiDAR intensity-image loop closure）**

**输入一帧点云 → 面片强度图 → DINOv2 + VLAD 描述子 → 与库帧比对返回 top-k。**

CBD_Building_02 上的检索结果（逐帧全局检索，真值 ±2 m）：

| 方法 | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Recall@50 | Recall@100 |
|---|---|---|---|---|---|---|
| **本文方法**（面片强度图 + DINOv2/VLAD） | **0.905** | **0.984** | **0.993** | **0.997** | **0.999** | **1.000** |
| Scan Context（俯仰×方位 20×60, max z） | 0.377 | 0.736 | 0.893 | 0.956 | 0.991 | 0.998 |

曲线：`out/recall_n.png`（数据 `out/recall_n.json`）。
单帧检索速度 **~80 ms/帧**（含面片强度图 55 ms + DINOv2 12 ms + 与全库比对 1 ms），库 58 MB。

---

## 1. 动机：Scan Context 在这类数据上精度下降

传感器是 **Livox Avia（方位 70° × 俯仰 77°，有限 FOV）**，场景是**长走廊**，轨迹是"沿走廊走 65 m 再原路返回"。
SC 在这里受到三重制约：

1. **走廊沿轴向自相似，而 SC 的描述子对这一维不敏感。**
   SC 按 `(径向环 × 方位扇区)` 分箱，每个 bin 只保留一个 **max-z**；走廊横截面处处相同 →
   每个 bin 的高度剖面几乎一样 → 沿走廊轴向的位置信息被压掉。
2. **径向分箱与俯仰维不匹配。** 雷达俯仰 77°，垂直结构丰富；SC 的环按距离分，
   俯仰维直接取 max。把环改成俯仰角后 SC 的 R@10 从 0.917 → 1.000。
3. **半径参数极敏感。** 场景只有 6×11 m，SC 默认 `max_radius = 80`，20 环中 8 环为空；
   `max_radius = 20` 时 R@1 = 0.64，`: 30` 掉到 0.28。

所以本文换路线：**把点云的反射强度按扫描角拼成图像，用图像 VPR 描述子做检索**。

## 2. 方法原理

```
一帧点云 (雷达系, ~23k 点)
  │
  ├─① 面片提取      0.5 m 体素分组 -> 点数 ≥ 5 -> 协方差特征分解
  │                 -> 平面判据 λmin < 0.01 且 λmin/λmid < 0.1
  │                 -> 面片 = {中心, 法向(朝传感器), 强度均值, 点数}
  │
  ├─② 面片强度图    按扫描角分箱 (方位 0.25° × 俯仰 0.25° /px) -> 278×286, 9 通道:
  │                 ch0 面片强度(距离²/入射角校正)  ch1 面片强度(原始)  ch2 逐点强度
  │                 ch3-5 面片法向  ch6 距离  ch7 mask  ch8 面片计数
  │                 (面片点填 bin, 面片中心 splat 1 px 补空洞)
  │
  └─③ 描述子 + 检索  输入 = ch1 灰度复制 3 通道, resize 280×280
                     -> 冻结 DINOv2 ViT-S/14, 取 layer-9 的 400 个 patch token (丢 CLS)
                     -> token 做 L2 归一化 (只保留方向)
                     -> 域内 VLAD: 码本 K=64, 用**建库帧**的 token 跑 k-means++/Lloyd
                        (无监督, 查询帧不参与)
                     -> 簇内 L2 + 全局 L2 -> PCA 512 -> 与所有库帧算余弦相似度 -> top-k
```


## 3. 环境

| 项 | 说明 |
|---|---|
| 需要 torch 的步骤 | 建库、单帧检索 → 用 `/home/ps/miniconda3/envs/cudi/bin/python`（torch 2.7.1+cu128，RTX 5060 Ti 16 GB；无 GPU 也能跑，慢） |
| 只用 numpy 的步骤 | `scripts/eval_recall.py`（另加 matplotlib 画图）→ 系统 `python3` 即可 |
| DINOv2 权重 | `/home/ps/SLAM/models/dinov2_vits14_pretrain.pth`（88 MB，来自 `dl.fbaipublicfiles.com`；GitHub/HF 不可达，所以模型代码自己写在 `lidar_intensity_image_loop/dino.py`，22.1 M 参数，可取任意中间层） |
| 缺失依赖的替代 | 没装 sklearn → k-means/PCA 用 numpy 手写 |
| ROS / livox driver | **均不需要**：sqlite3 直接读 `.db3` + 手写 CDR 解码 livox `CustomMsg` |
| 数据 | `/home/ps/SLAM/FAST-LIVO2-dataset/CBD_Building_02/CBD_Building_02.db3`（2340 帧 / 233.9 s / 10 Hz） |
| 轨迹 | `data/CBD_Building_02_fl2.txt`（FAST-LIVO2 输出，2321 位姿；**只用于评测真值**，检索本身不用） |

## 4. 如何运行

库文件（`out/db/db.npz`，58 MB）**没有放进仓库**（见 `.gitignore`），用下面 ① 的命令约 2.5 分钟可重建；
本机已经有的话可以直接跳到 ② 和 ③。

```bash
cd /home/ps/SLAM/lidar_intensity_image_loop
PY=/home/ps/miniconda3/envs/cudi/bin/python          # 需要 torch 的步骤用它
BAG=/home/ps/SLAM/FAST-LIVO2-dataset/CBD_Building_02/CBD_Building_02.db3

# ① 建库 (约 2.5 分钟; --ref-frac 0.6286 = 只建去程前 1471 帧)
$PY -m lidar_intensity_image_loop build-db --bag $BAG --traj data/CBD_Building_02_fl2.txt \
    --out out/db --ref-frac 0.6286

# ② 单帧检索: 一帧点云 -> top-k 库帧 (同时打印 SC 的 top-k 作对照)
$PY -m lidar_intensity_image_loop query --db out/db --bag $BAG --frame 800 --topk 5
# 输出示例 (frame 800):
#       ours: 库帧 (相似度)  与查询帧位置差                | SC: 库帧 (距离)  位置差
#    1  #  802 +0.515    0.20 m                | # 1375 0.026   50.58 m
#    2  #  804 +0.323    0.37 m                | # 1047 0.026   22.13 m
#    ...

# ③ Recall@N 评测 (ours vs SC, 约 30 秒) -> out/recall_n.png + .json
python3 scripts/eval_recall.py --db out/db --out out/recall_n
```

**在线用（不走 bag，给点云数组即可）**：

```python
from lidar_intensity_image_loop.retrieve import Retriever
rl = Retriever('out/db')                     # 载库 + DINOv2 (GPU 可用)
ours, sc = rl.retrieve(xyz_lidar_frame, refl, topk=5)   # (N,3) float32, (N,) float32
for db_idx, sim in ours:                     # ours: (库帧下标, 余弦相似度)
    print(db_idx, sim, rl.db.frame_idx[db_idx], rl.db.poses_t[db_idx])
```


## 5. 目录

```
lidar_intensity_image_loop/
  lidar_intensity_image_loop/                库 (python 包)
    config.py               定版配置 (每一项都有实验依据, 见 §2 表)
    bagio.py                .db3 读取 + livox CustomMsg CDR 解码 + 轨迹/四元数工具
    patch.py                面片提取 + 面片强度图 (9 通道)
    sc.py                   SC 描述子(俯仰x方位) + 距离 (FFT 循环相关, 一次算全部移位)
    dino.py                 自写 DINOv2 ViT-S/14 + k-means++ VLAD + PCA (只依赖 torch)
    database.py             建库/存库/载库 (位姿 + SC 描述子 + VPR 描述子 + 码本/PCA)
    retrieve.py             Retriever: 面片强度图 -> 描述子 -> top-k 检索
    cli.py                  命令行: build-db / query
  scripts/eval_recall.py    Recall@N 评测 + 曲线 (numpy + matplotlib, 不需要 torch)
  data/CBD_Building_02_fl2.txt   参考轨迹 (只用于评测真值)
  out/
    db/db.npz, db_meta.json 建好的库 (58 MB)
    recall_n.png / .json    Recall@N 曲线与数据
```

