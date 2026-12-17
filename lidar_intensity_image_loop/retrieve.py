"""检索: 一帧点云 -> 面片强度图 -> 描述子 -> 与库帧比对取 top-k

    Retriever(db_dir).retrieve(xyz, refl)  ->
        {'vpr': [(db_idx, sim), ...], 'sc': [(db_idx, sc_dist), ...]}

vpr = 本文方法 (面片强度图 -> DINOv2 ViT-S/14 L9 + 域内 VLAD(K=64) + PCA512 -> 余弦相似度)
sc  = 对照 (Scan Context, 俯仰 x 方位 20x60, max z -> SC 距离, 越小越好)
"""
from typing import List, Optional, Tuple

import numpy as np
import torch

from . import patch, sc as scmod, dino
from .config import Cfg
from .database import Database, load_db


class Retriever:
    def __init__(self, db_dir: str, device: Optional[str] = None):
        self.db: Database = load_db(db_dir)
        self.cfg: Cfg = Cfg.from_dict(self.db.cfg)
        self.grid = self.db.angular_grid()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.vpr = dino.VprExtractor(self.cfg.dino_weights, self.cfg.dino_layer,
                                     self.cfg.dino_size, self.db.codebook,
                                     self.db.pca_mu, self.db.pca_comps, device=self.device)
        self._sc_prep = scmod.prepare_db(self.db.sc)      # SC 库侧归一化/FFT 缓存

    # ---------------- 单帧 -> 描述子 ----------------
    def image(self, xyz: np.ndarray, refl: np.ndarray):
        """面片强度图 (9 通道, 归一化); 点太少返回 None"""
        s = patch.Scan(xyz, refl)
        img, _ = patch.encode_scan(s, self.grid, self.cfg)
        return None if img is None else patch.normalize_channels(img)

    def vpr_descriptor(self, nrm: np.ndarray) -> np.ndarray:
        ch = list(self.cfg.vpr_channels)
        x = torch.from_numpy(np.stack([nrm[c] for c in ch])[None]).clamp(0, 1)
        return self.vpr.descriptors(x)[0]

    def sc_descriptor(self, xyz: np.ndarray, refl: np.ndarray) -> np.ndarray:
        return scmod.sc_descriptor(xyz, refl, self.grid, self.cfg)

    # ---------------- 检索 ----------------
    def exclude_mask(self, stamp: float, exclude_dt: float = 0.15,
                     frame_idx: Optional[int] = None) -> Optional[np.ndarray]:
        """屏蔽与查询时间差 < exclude_dt 的库帧 (库和查询同源, 不屏蔽会检索到自己)"""
        if exclude_dt is None:
            return None
        m = np.abs(self.db.stamps - stamp) < exclude_dt
        if frame_idx is not None:
            j = np.where(self.db.frame_idx == frame_idx)[0]
            if len(j):
                m[j[0]] = True
        return m

    def retrieve(self, xyz: np.ndarray, refl: np.ndarray, topk: int = 5,
                 exclude_mask: Optional[np.ndarray] = None
                 ) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
        """返回 (ours 的 top-k, SC 的 top-k); 每项是 (库帧下标, 分数)"""
        excl = np.zeros(self.db.N, bool) if exclude_mask is None else exclude_mask

        nrm = self.image(xyz, refl)
        if nrm is None:
            raise RuntimeError('scan too sparse for patch image')
        sim = self.db.vpr @ self.vpr_descriptor(nrm)           # 余弦相似度, 越大越好
        sim = np.where(excl, -np.inf, sim)
        o_v = np.argsort(-sim)[:topk]

        dist = scmod.sc_distance_prepared(self.sc_descriptor(xyz, refl)[None], self._sc_prep)[0]
        dist = np.where(excl, np.inf, dist)
        o_s = np.argsort(dist)[:topk]

        return ([(int(j), float(sim[j])) for j in o_v],
                [(int(j), float(dist[j])) for j in o_s])

    def pose_distance(self, db_idx: int, query_frame_idx: int) -> Optional[float]:
        """检索到的库帧与查询帧的真实位置差 (m); 查询帧也在库里时用它的位姿做参考"""
        j = np.where(self.db.frame_idx == query_frame_idx)[0]
        if not len(j):
            return None
        return float(np.linalg.norm(self.db.poses_t[db_idx] - self.db.poses_t[j[0]]))
