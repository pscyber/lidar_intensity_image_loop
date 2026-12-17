"""定版配置 (只保留最优配置, 每一项目都有实验依据).

参数来源 (CBD_Building_02 去程口径, 逐帧全局检索, 真值 +-2 m):
  面片强度图  az/el 0.25 deg/px, voxel 0.5 m, λmin<0.01 & λmin/λmid<0.1
              (提高分辨率反而变差: az 0.125° 时每格占用从 19.8% 降到 11.0%)
  VPR 输入    ch1 = 面片强度原始值 (灰度复制 3 通道)   (校正后的 ch0 略差)
  VPR 编码    DINOv2 ViT-S/14 layer 9 patch token -> token L2 归一化
              -> 域内 VLAD (K=64) -> PCA 512        (K 32->64 +1.2pp; token 归一化 +0.4pp)
  SC          (俯仰 x 方位) 20x60, bin = max z       (扇区铺满 360 deg; 环用俯仰而非半径)
  检索        逐帧全局检索 (余弦相似度 / SC 距离), 真值 +-2 m, 排除 |dt|<0.15 s
  注: 本工程只做检索; 几何验证/位姿/可视化已按需求移除
"""
from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass
class Cfg:
    # ---------------- 面片 (patch) ----------------
    voxel: float = 0.5            # 面片体素边长 (m)
    min_pts: int = 5              # 体素内最少点数
    plane_thresh: float = 0.01    # lambda_min 阈值 (方差量纲)
    plane_ratio: float = 0.1      # lambda_min/lambda_mid 阈值 (抗共线退化)

    # ---------------- 面片强度图 ----------------
    az_res: float = 0.25          # 方位分辨率 (deg/px)
    el_res: float = 0.25          # 俯仰分辨率 (deg/px)
    splat: int = 1                # 面片中心圆盘半径 (px)
    min_range: float = 0.5        # 点云量程过滤 (m)
    max_range: float = 30.0
    fov_percentile: Tuple[float, float] = (0.5, 99.5)   # FOV 自动探测分位
    fov_probe_frames: int = 7

    # ---------------- Scan Context (俯仰 x 方位) ----------------
    sc_ring: int = 20             # 俯仰方向箱数
    sc_sector: int = 60           # 方位方向箱数
    sc_max_range: float = 30.0    # 半径截断 (m)
    sc_bin: str = 'height'        # height = max z (SC 原版 bin 值)

    # ---------------- VPR (DINOv2 + VLAD) ----------------
    dino_weights: str = '/home/ps/SLAM/models/dinov2_vits14_pretrain.pth'
    dino_layer: int = 9           # 取第几层 block 的 patch token (0-based)
    dino_size: int = 280          # 网络输入边长 (14 的倍数 -> 20x20 = 400 patch token)
    vpr_channels: Tuple[int, int, int] = (1, 1, 1)   # 9 通道里取哪 3 个当 RGB (1=面片强度原始值)
    vlad_k: int = 64              # VLAD 码本大小
    vlad_iters: int = 30          # k-means 迭代次数
    pca_dim: int = 512            # PCA 维度

    # ---------------- 检索 ----------------
    topk_candidates: int = 10     # 单帧 query 输出的候选数

    # ---------------- 评测口径 ----------------
    gt_dist: float = 2.0          # 真值: 位置差 (m)
    gt_yaw: float = 180.0         # 真值: 朝向差 (deg); 180 = 不限
    gt_dt: float = 20.0           # 时间间隔下限 (s)
    ref_frac: float = 0.6286      # 建库用 bag 的前多少比例 = 去程 (1471/2340 帧)

    def to_dict(self):
        d = asdict(self)
        d['vpr_channels'] = list(self.vpr_channels)
        d['fov_percentile'] = list(self.fov_percentile)
        return d

    @staticmethod
    def from_dict(d):
        """从 db_meta.json 恢复 (忽略多余字段 -> 老库也能加载)"""
        keep = {k: v for k, v in d.items() if k in Cfg.__dataclass_fields__}
        for k in ('vpr_channels', 'fov_percentile'):
            if k in keep and isinstance(keep[k], list):
                keep[k] = tuple(keep[k])
        return Cfg(**keep)
