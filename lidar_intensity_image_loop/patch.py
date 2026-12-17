"""面片 (patch) 提取 + 面片强度图 (按扫描角的 az/el 分箱).

面片定义 (与 FAST-LIO2 / HBA 的体素面片一致):
  1. 雷达系按 voxel 做笛卡尔体素分组, 丢弃点数 < min_pts 的体素
  2. 每体素算均值 + 协方差 -> 特征分解
  3. 平面判据: λmin < plane_thresh 且 λmin/λmid < plane_ratio
  4. 面片 = {中心, 法向(朝传感器), 强度均值, 点数}

图像 (9 通道, 行=俯仰高->低, 列=方位递增):
  ch0 patch_inten_cal  面片强度 (I*r^2/cos 校正, 帧内分位归一化)
  ch1 patch_inten_raw  面片强度 (原始 reflectance 均值, 帧内归一化)
  ch2 point_inten      逐点强度 (每 bin 内所有点 reflectance 均值, 帧内归一化)
  ch3..5 nx,ny,nz      面片法向
  ch6 range            距离 / max_range
  ch7 mask             该 bin 是否有任意点
  ch8 patch_cnt        log1p(bin 里面片点计数)
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

CHANNELS = ['patch_inten_cal', 'patch_inten_raw', 'point_inten',
            'nx', 'ny', 'nz', 'range', 'mask', 'patch_cnt']


@dataclass
class Scan:
    """一帧点云 (雷达系)"""
    xyz: np.ndarray          # (N,3) float32
    refl: np.ndarray         # (N,)  float32
    idx: int = -1
    stamp: float = 0.0


@dataclass
class AngularGrid:
    az_min: float
    az_max: float
    el_min: float
    el_max: float
    az_res: float
    el_res: float
    wrap: bool = False

    @property
    def W(self):
        return int(round((self.az_max - self.az_min) / self.az_res))

    @property
    def H(self):
        return int(round((self.el_max - self.el_min) / self.el_res))

    def uv(self, az, el):
        a = np.mod(az - self.az_min, 360.0) if self.wrap else (az - self.az_min)
        u = np.floor(a / self.az_res).astype(np.int64)
        v = np.floor((self.el_max - el) / self.el_res).astype(np.int64)   # 俯仰高 -> 行号小
        ok = (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        return u, v, ok

    def to_dict(self):
        return dict(az_min=self.az_min, az_max=self.az_max, el_min=self.el_min,
                    el_max=self.el_max, az_res=self.az_res, el_res=self.el_res,
                    W=self.W, H=self.H, wrap=self.wrap)

    @staticmethod
    def from_dict(d):
        return AngularGrid(d['az_min'], d['az_max'], d['el_min'], d['el_max'],
                           d['az_res'], d['el_res'], d.get('wrap', False))


def probe_fov(xyz_list, cfg) -> Tuple[float, float, float, float]:
    """从若干帧点云估实际方位/俯仰 FOV (度), 向外取整到分辨率倍数."""
    azs, els = [], []
    for xyz in xyz_list:
        r = np.linalg.norm(xyz, axis=1)
        m = (r > cfg.min_range) & (r < cfg.max_range)
        p = xyz[m]
        if not len(p):
            continue
        azs.append(np.degrees(np.arctan2(p[:, 1], p[:, 0])))
        els.append(np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))))
    az = np.concatenate(azs); el = np.concatenate(els)
    lo, hi = cfg.fov_percentile
    az0, az1 = np.percentile(az, [lo, hi])
    el0, el1 = np.percentile(el, [lo, hi])
    az0 = np.floor(az0 / cfg.az_res) * cfg.az_res
    az1 = np.ceil(az1 / cfg.az_res) * cfg.az_res
    el0 = np.floor(el0 / cfg.el_res) * cfg.el_res
    el1 = np.ceil(el1 / cfg.el_res) * cfg.el_res
    wrap = (az1 - az0) > 300.0
    if wrap:                       # 360 度雷达
        az0, az1 = 0.0, 360.0
    return float(az0), float(az1), float(el0), float(el1)


def grid_from_scans(xyz_list, cfg) -> AngularGrid:
    az0, az1, el0, el1 = probe_fov(xyz_list, cfg)
    return AngularGrid(az0, az1, el0, el1, cfg.az_res, cfg.el_res, wrap=(az1 - az0) > 300.0)


def extract_patches(xyz: np.ndarray, refl: np.ndarray, cfg) -> Dict:
    """体素面片. 返回 center/normal/inten/npts/is_plane/p2patch/K."""
    key = np.floor(xyz / cfg.voxel).astype(np.int64)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    K = len(uniq)

    s1 = np.zeros((K, 3))
    np.add.at(s1, inv, xyz)
    s2 = np.zeros((K, 3, 3))
    np.add.at(s2, inv, xyz[:, :, None] * xyz[:, None, :])
    sint = np.zeros(K)
    np.add.at(sint, inv, refl)

    n = cnt.astype(np.float64)
    mean = s1 / n[:, None]
    cov = s2 / n[:, None, None] - mean[:, :, None] * mean[:, None, :]

    evals = np.zeros((K, 3)); evecs = np.zeros((K, 3, 3))
    valid = cnt >= cfg.min_pts
    if valid.any():
        evals[valid], evecs[valid] = np.linalg.eigh(cov[valid])

    is_plane = valid & (evals[:, 0] < cfg.plane_thresh) & (evals[:, 0] / (evals[:, 1] + 1e-12) < cfg.plane_ratio)
    normal = evecs[:, :, 0].copy()
    normal[np.einsum('ij,ij->i', normal, mean) > 0] *= -1.0     # 法向朝传感器
    return dict(center=mean, normal=normal, inten=sint / n, npts=cnt,
                is_plane=is_plane, p2patch=inv, K=K)


def encode_scan(scan, grid: AngularGrid, cfg):
    """一帧 Scan -> (img (9,H,W) float32, stats). 点太少返回 (None, stats)"""
    xyz, refl = scan.xyz, scan.refl
    r = np.linalg.norm(xyz, axis=1)
    m = (r > cfg.min_range) & (r < cfg.max_range)
    xyz, refl, r = xyz[m], refl[m], r[m]
    if len(xyz) < 50:
        return None, dict(n_pts=len(xyz), n_vox=0, n_patches=0, fill_patch=0.0, fill_pts=0.0)

    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    u, v, ok = grid.uv(az, el)

    img = np.zeros((len(CHANNELS), grid.H, grid.W), np.float32)
    cnt_pts = np.zeros((grid.H, grid.W), np.float32)
    np.add.at(img[2], (v[ok], u[ok]), refl[ok])
    np.add.at(cnt_pts, (v[ok], u[ok]), 1.0)
    has = cnt_pts > 0
    img[2][has] /= cnt_pts[has]
    img[7] = has.astype(np.float32)
    rr = np.zeros((grid.H, grid.W), np.float32)
    np.add.at(rr, (v[ok], u[ok]), r[ok])
    rr[has] /= cnt_pts[has]
    img[6] = rr / cfg.max_range

    pt = extract_patches(xyz, refl, cfg)
    is_plane = pt['is_plane']
    n_patch = int(is_plane.sum())
    pid = pt['p2patch']
    cen, nrm = pt['center'], pt['normal']
    rc = np.linalg.norm(cen, axis=1)
    cosi = np.abs(np.einsum('ij,ij->i', nrm, cen / np.maximum(rc, 1e-6)[:, None]))
    inten_cal = pt['inten'] * rc ** 2 / np.maximum(cosi, 0.1)
    inten_raw = pt['inten']

    sel = is_plane[pid] & ok
    cnt_p = np.zeros((grid.H, grid.W), np.float32)
    cnt_s = np.zeros((grid.H, grid.W), np.float32)
    if sel.any():
        vu, vv = v[sel], u[sel]
        np.add.at(img[0], (vu, vv), inten_cal[pid[sel]])
        np.add.at(img[1], (vu, vv), inten_raw[pid[sel]])
        for k in range(3):
            np.add.at(img[3 + k], (vu, vv), nrm[pid[sel], k])
        np.add.at(cnt_p, (vu, vv), 1.0)

    if cfg.splat > 0 and n_patch > 0:      # 面片中心圆盘, 补面片内部空洞
        c_az = np.degrees(np.arctan2(cen[is_plane, 1], cen[is_plane, 0]))
        c_el = np.degrees(np.arctan2(cen[is_plane, 2], np.hypot(cen[is_plane, 0], cen[is_plane, 1])))
        cu, cv_, cok = grid.uv(c_az, c_el)
        ic, ir = inten_cal[is_plane], inten_raw[is_plane]
        R = int(cfg.splat)
        for du in range(-R, R + 1):
            for dv in range(-R, R + 1):
                uu, vv = cu + du, cv_ + dv
                gm = cok & (uu >= 0) & (uu < grid.W) & (vv >= 0) & (vv < grid.H)
                if grid.wrap:
                    uu = np.mod(uu, grid.W)
                if not gm.any():
                    continue
                np.add.at(img[0], (vv[gm], uu[gm]), ic[gm])
                np.add.at(img[1], (vv[gm], uu[gm]), ir[gm])
                np.add.at(cnt_s, (vv[gm], uu[gm]), 1.0)

    both = (cnt_p + cnt_s) > 0
    for ch in (0, 1):
        img[ch][both] /= (cnt_p + cnt_s)[both]
    pos = cnt_p > 0
    for ch in (3, 4, 5):
        img[ch][pos] /= cnt_p[pos]
    img[8] = np.log1p(cnt_p)

    stats = dict(n_pts=int(len(xyz)), n_vox=int(pt['K']), n_patches=n_patch,
                 fill_patch=float(both.mean()), fill_pts=float(has.mean()))
    return img, stats


def normalize_channels(img: np.ndarray) -> np.ndarray:
    """ch0/ch1/ch2 帧内 2/98 分位归一化到 0..1 (其余通道保持原量纲)"""
    out = img.copy()
    for ch in (0, 1, 2):
        x = img[ch]
        m = np.isfinite(x) & (x > 0)
        if m.sum() < 10:
            continue
        lo, hi = np.percentile(x[m], [2, 98])
        if hi - lo < 1e-9:
            continue
        out[ch] = np.clip((x - lo) / (hi - lo), 0, 1)
        out[ch][~m] = 0.0
    return out


def to_view_bgr(nrm: np.ndarray) -> np.ndarray:
    """显示用彩色合成: R=面片强度(校正) G=逐点强度 B=mask"""
    img = np.zeros((nrm.shape[1], nrm.shape[2], 3), np.uint8)
    img[..., 2] = np.clip(nrm[0] * 255, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(nrm[2] * 255, 0, 255).astype(np.uint8)
    img[..., 0] = np.clip(nrm[7] * 120, 0, 255).astype(np.uint8)
    return img
