"""地图库 (database): 从 bag + 轨迹建库, 之后单帧查询只做检索+验证.

库内容 (每个关键帧):
    pose (世界系), SLAM 的 scan-context 描述子(俯仰x方位), VPR 描述子(DINOv2+VLAD+PCA),
    世界系降采样点云 + 法向 (给 ICP 和地图显示用)
码本 (VLAD k-means) 和 PCA 只在库帧上拟合, 查询帧不参与 -> 检索指标不虚高.
"""
import json
import os
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch

from . import bagio, patch, sc as scmod, dino
from .config import Cfg


@dataclass
class Database:
    cfg: dict
    grid: dict
    poses_t: np.ndarray          # (N,3) 世界系平移 (仅用于评测真值; 检索不用)
    poses_q: np.ndarray          # (N,4) xyzw
    stamps: np.ndarray           # (N,) 帧时间戳
    frame_idx: np.ndarray        # (N,) bag 里的帧序号
    sc: np.ndarray               # (N,R,C) SC 描述子 (对照)
    vpr: np.ndarray              # (N,D) VPR 描述子 (L2 归一化)
    codebook: np.ndarray         # (K,384) VLAD 码本
    pca_mu: np.ndarray
    pca_comps: np.ndarray
    meta: dict

    @property
    def N(self):
        return len(self.stamps)

    def angular_grid(self) -> patch.AngularGrid:
        return patch.AngularGrid.from_dict(self.grid)


def save_db(db: Database, path: str):
    os.makedirs(path, exist_ok=True)
    np.savez(os.path.join(path, 'db.npz'),
             poses_t=db.poses_t, poses_q=db.poses_q, stamps=db.stamps,
             frame_idx=db.frame_idx, sc=db.sc, vpr=db.vpr,
             codebook=db.codebook, pca_mu=db.pca_mu, pca_comps=db.pca_comps)
    with open(os.path.join(path, 'db_meta.json'), 'w') as f:
        json.dump(dict(cfg=db.cfg, grid=db.grid, meta=db.meta), f, indent=2, ensure_ascii=False)
    print(f'[db] saved -> {path} ({db.N} keyframes, '
          f'{os.path.getsize(os.path.join(path, "db.npz"))/1e6:.0f} MB)')


def load_db(path: str) -> Database:
    z = np.load(os.path.join(path, 'db.npz'))
    meta = json.load(open(os.path.join(path, 'db_meta.json')))
    return Database(cfg=meta['cfg'], grid=meta['grid'], meta=meta['meta'],
                    poses_t=z['poses_t'], poses_q=z['poses_q'], stamps=z['stamps'],
                    frame_idx=z['frame_idx'], sc=z['sc'], vpr=z['vpr'],
                    codebook=z['codebook'], pca_mu=z['pca_mu'], pca_comps=z['pca_comps'])


def build_db(bag: str, traj: str, out_dir: str, cfg: Cfg = None, stride: int = 1,
             log=print) -> Database:
    """从 bag + 轨迹建库 (只用前 ref_frac 比例的帧; 后面的帧留给查询/评测)."""
    cfg = cfg or Cfg()
    n_total = bagio.count_frames(bag)
    stamps_all = bagio.frame_stamps(bag, stride)
    n_frames = len(stamps_all)
    n_ref = min(n_frames, int(round(n_frames * cfg.ref_frac)))
    log(f'[db] bag 共 {n_total} 帧, stride={stride} -> {n_frames} 帧; '
        f'取前 {n_ref} 帧建库 (后 {n_frames-n_ref} 帧留给查询)')

    # --- 位姿对齐 (轨迹时间基可能与 bag 不同)
    traj_t, traj_P, traj_q = bagio.load_traj(traj)
    # 轨迹时间基可能与 bag 不同 -> 用两端估一个常偏移, 之后全部按 stamp 查位姿
    off = 0.5 * ((stamps_all[0] - traj_t[0]) + (stamps_all[-1] - traj_t[-1]))
    tt = traj_t + off

    def pose_at(stamp):
        i = int(np.clip(np.searchsorted(tt, stamp), 1, len(tt) - 1))
        if abs(tt[i - 1] - stamp) < abs(tt[i] - stamp):
            i -= 1
        return i if abs(tt[i] - stamp) <= 0.25 else -1

    def pose_lookup(fi):
        if fi < 0 or fi >= len(stamps_all):
            return None
        i = pose_at(stamps_all[fi])
        if i < 0:
            return None
        T = np.eye(4); T[:3, :3] = bagio.quat_to_R(traj_q[i]); T[:3, 3] = traj_P[i]
        return T

    n_ok = sum(1 for st_ in stamps_all if pose_at(st_) >= 0)
    log(f'[db] 轨迹对齐: 时间偏移 {off:.1f}s, {n_ok}/{n_frames} 帧匹配上位姿')
    ref_last_stamp = float(stamps_all[n_ref - 1]) if n_ref < n_frames else float('inf')
    # ^ 库帧最后时间戳 (划分 ref/query); ref_frac=1 时全序列入册 -> inf

    # --- 探测 FOV -> 角度网格. 注意: 全程均匀取帧 (CBD_02 开头/结尾有大量 r=0 无效点,
    #     只覆盖上半俯仰; 若只探开头几帧, 网格会把后面的下半俯仰全切掉)
    probe_idx = np.unique(np.linspace(0, max(n_total - 1, 1),
                                      max(4, cfg.fov_probe_frames)).astype(int))
    probe = []
    for i in probe_idx:
        sc_ = bagio.read_scan(bag, int(i), cfg.min_range, cfg.max_range)
        if sc_ is not None and len(sc_.xyz):
            probe.append(sc_.xyz)
    grid = patch.grid_from_scans(probe, cfg)
    log(f'[db] FOV 网格: az[{grid.az_min:.2f},{grid.az_max:.2f}] el[{grid.el_min:.2f},{grid.el_max:.2f}] '
        f'-> {grid.W}x{grid.H}')

    # --- 遍历帧, 处理 ref 部分
    poses_t, poses_q, st, fidx = [], [], [], []
    scs, imgs = [], []
    for scan in bagio.iter_scans(bag, stride=stride, min_range=cfg.min_range,
                                 max_range=cfg.max_range):
        if scan.stamp > ref_last_stamp:                # 只处理建库帧 (按时间戳判断, 与 stride 无关)
            continue
        pi = pose_at(scan.stamp)
        if pi < 0:
            continue
        img, _ = patch.encode_scan(scan, grid, cfg)
        if img is None:
            continue
        nrm = patch.normalize_channels(img)
        d = scmod.sc_descriptor(scan.xyz, scan.refl, grid, cfg)

        t = traj_P[pi]
        scs.append(d); imgs.append(nrm)
        poses_t.append(t); poses_q.append(traj_q[pi]); st.append(scan.stamp); fidx.append(scan.idx)
        if len(st) % 100 == 0:
            log(f'[db]   {len(st)} keyframes ...')

    N = len(st)
    log(f'[db] 库帧 {N} 个')

    # --- VPR 描述子: DINOv2 patch token -> 域内 VLAD (码本只在库帧上聚) -> PCA
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = dino.load_dinov2(cfg.dino_weights, dev)
    ch = list(cfg.vpr_channels)
    imgs_t = torch.from_numpy(np.stack([np.stack([im[c] for c in ch], 0) for im in imgs])).clamp_(0, 1)

    feats = []
    with torch.no_grad():
        for i0 in range(0, len(imgs_t), 32):
            x = dino.preprocess(imgs_t[i0:i0 + 32].to(dev), cfg.dino_size)
            cap = model(x, out_layers=[cfg.dino_layer])[cfg.dino_layer]
            feats.append(cap[:, 1:].cpu().numpy())          # 丢 CLS
    T = np.concatenate(feats).astype(np.float32)
    T = T / (np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9)     # token L2 归一化 (只保留方向)
    log(f'[db] DINOv2 layer{cfg.dino_layer} token: {T.shape} (L2 归一化)')
    codebook = dino.kmeans(T.reshape(-1, T.shape[-1]), cfg.vlad_k, cfg.vlad_iters)
    V = np.stack([dino.vlad(t, codebook) for t in T]).astype(np.float32)
    mu, comps, evr = dino.fit_pca(V, cfg.pca_dim)
    vpr = dino.apply_pca(V, mu, comps)
    log(f'[db] VLAD K={cfg.vlad_k} -> {V.shape[1]} 维; PCA -> {vpr.shape[1]} 维 (explained {evr:.3f})')
    del model, imgs_t                      # 释放显存

    db = Database(cfg=cfg.to_dict(), grid=grid.to_dict(),
                  poses_t=np.array(poses_t, np.float32), poses_q=np.array(poses_q, np.float32),
                  stamps=np.array(st), frame_idx=np.array(fidx),
                  sc=np.stack(scs), vpr=vpr,
                  codebook=codebook.astype(np.float32), pca_mu=mu, pca_comps=comps,
                  meta=dict(bag=bag, traj=traj, stride=stride, n_frames=n_frames,
                            n_ref=n_ref, ref_last_stamp=ref_last_stamp,
                            traj_time_offset=off))
    save_db(db, out_dir)
    return db
