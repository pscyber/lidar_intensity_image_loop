"""Scan Context 描述子 (适配有限 FOV 传感器: 俯仰 x 方位) 与距离计算.

与 `fastlivo2_loops-main/SC-PGO` 的差异:
  - 分箱坐标轴: SC 原版是 (半径环 x 方位扇区); 这里**环改成俯仰角** —— 实验证明在
    70°x77° 的有限 FOV 雷达上这一步带来 R@5 0.890->0.991 / R@10 0.917->1.000
    (环=半径的原版最多 0.642 R@1; 原因: 原版每 bin 只留一个 max z, 把丰富的俯仰结构压掉了)
  - 扇区仍铺满 360°(不限制到 FOV): 限制反而变差 (0.642->0.477), 因为 distDirectSC 会跳过
    全零列, 空扇区是免费的, 而 6°/扇区 ±3 移位的粗对齐更鲁棒
  - 移位搜索: 这里做**全 60 移位**, 是 SC-PGO "vkey 粗对齐 + ±3 局部搜索" 的精确版
    (搜索集是超集 -> 距离只会更小, 检索只会更好)

距离定义 (与 SCManager::distDirectSC 一致):
    d(q, r) = 1 - mean_{列 c, 双方非零} cos( D_q[:,c], D_r[:,c+s] )     对 s 取最小
"""
import numpy as np


def sc_descriptor(xyz: np.ndarray, refl: np.ndarray, grid, cfg, mode=None):
    """一帧 -> (n_ring, n_sector) float32 描述子.

    bin = (俯仰箱, 方位箱), 值 = max z 或 max reflectivity (cfg.sc_bin)
    mode: 'height' | 'intensity'  (默认取 cfg.sc_bin)
    """
    mode = mode or cfg.sc_bin
    n_ring, n_sector = cfg.sc_ring, cfg.sc_sector
    desc = np.full((n_ring, n_sector), -np.inf, np.float32)

    r = np.linalg.norm(xyz, axis=1)
    m = r < cfg.sc_max_range
    p = xyz[m]
    if not len(p):
        return np.zeros((n_ring, n_sector), np.float32)

    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
    ok = (az >= grid.az_min) & (az <= grid.az_max) & (el >= grid.el_min) & (el <= grid.el_max)
    p, az, el, val = p[ok], az[ok], el[ok], (refl[m][ok] if mode == 'intensity' else p[ok, 2])

    ring = np.clip(np.ceil((el - grid.el_min) / (grid.el_max - grid.el_min) * n_ring), 1, n_ring).astype(int) - 1
    sect = np.clip(np.ceil((az - grid.az_min) / (grid.az_max - grid.az_min) * n_sector), 1, n_sector).astype(int) - 1
    np.maximum.at(desc, (ring, sect), val.astype(np.float32))
    desc[~np.isfinite(desc)] = 0.0
    return desc


def _column_normalize(D):
    """(N, R, C) -> 列 L2 归一化 + 每列非零标记"""
    n = np.linalg.norm(D, axis=1, keepdims=True)          # (N,1,C)
    nz = (n[:, 0, :] > 1e-9).astype(np.float32)           # (N,C)
    A = np.divide(D, n, out=np.zeros_like(D), where=n > 1e-9)
    return A, nz


def sc_distance(Dq: np.ndarray, Ddb: np.ndarray, batch: int = 64):
    """查询描述子 vs 数据库描述子, 返回 (nq, ndb) 距离 (越小越好).

    Dq: (nq, R, C), Ddb: (ndb, R, C).
    距离 = 1 - max_s [ Σ_{r,c} Â_q[r,c]·B̂_db[r,(c+s)%C] / (有效列数) ], 对全部 C 个循环移位取最优
    (= SCManager::distanceBtnScanContext 的精确版, 省掉 vkey ±3 的近似).

    实现: 沿方位轴(=列)做循环相关 -> 用 FFT 一次算出全部 C 个移位 (比 np.roll 逐个移位快很多).
    """
    nq, R, C = Dq.shape
    ndb = Ddb.shape[0]
    A, nzA = _column_normalize(Dq.astype(np.float32))
    B, nzB = _column_normalize(Ddb.astype(np.float32))
    FB = np.fft.rfft(B, axis=2)                    # (ndb, R, F)
    FnB = np.fft.rfft(nzB, axis=1)                 # (ndb, F)

    out = np.ones((nq, ndb), np.float32)
    for i0 in range(0, nq, batch):
        i1 = min(i0 + batch, nq)
        FA = np.fft.rfft(A[i0:i1], axis=2)         # (b, R, F)
        FC = np.einsum('irf,jrf->ijf', FA.conj(), FB)     # (b, ndb, F)
        num = np.fft.irfft(FC, n=C, axis=2)               # (b, ndb, C)  各移位的分子
        FnA = np.fft.rfft(nzA[i0:i1], axis=1)             # (b, F)
        cnt = np.fft.irfft(FnA.conj()[:, None, :] * FnB[None, :, :], n=C, axis=2)
        cnt = np.rint(cnt).astype(np.float32)             # 有效列数 (整数)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(cnt > 0.5, num / np.maximum(cnt, 1.0), -1.0)
        best = ratio.max(axis=2)                          # 最优移位
        out[i0:i1] = np.where(best > -0.5, 1.0 - best, 1.0)
    return np.clip(out, 0.0, 1.0)


def sc_distance_ref(Dq: np.ndarray, Ddb: np.ndarray):
    """参考实现 (逐个移位 np.roll), 只用于和 FFT 版数值互检"""
    nq, R, C = Dq.shape
    ndb = Ddb.shape[0]
    A, nzA = _column_normalize(Dq.astype(np.float32))
    B, nzB = _column_normalize(Ddb.astype(np.float32))
    A_f = A.reshape(nq, R * C); nzA_f = nzA.reshape(nq, C)
    best = np.ones((nq, ndb), np.float32)
    for s in range(C):
        Bs = np.roll(B, s, axis=2); nzBs = np.roll(nzB, s, axis=1)
        num = A_f @ Bs.reshape(ndb, R * C).T
        cnt = nzA_f @ nzBs.T
        d = np.ones_like(num)
        v = cnt > 0
        d[v] = 1.0 - num[v] / cnt[v]
        np.minimum(best, d, out=best)
    return np.clip(best, 0.0, 1.0)


def prepare_db(Ddb: np.ndarray):
    """预先算好库侧的归一化与 FFT (每条查询都要用, 缓存下来省时间)"""
    B, nzB = _column_normalize(Ddb.astype(np.float32))
    return dict(FB=np.fft.rfft(B, axis=2), FnB=np.fft.rfft(nzB, axis=1),
                n=int(Ddb.shape[0]), R=int(Ddb.shape[1]), C=int(Ddb.shape[2]))


def sc_distance_prepared(Dq: np.ndarray, prep: dict, batch: int = 64):
    """同 sc_distance, 但库侧用 prepare_db() 的缓存结果"""
    nq, R, C = Dq.shape
    ndb = prep['n']
    FB, FnB = prep['FB'], prep['FnB']
    A, nzA = _column_normalize(Dq.astype(np.float32))
    out = np.ones((nq, ndb), np.float32)
    for i0 in range(0, nq, batch):
        i1 = min(i0 + batch, nq)
        FA = np.fft.rfft(A[i0:i1], axis=2)
        FC = np.einsum('irf,jrf->ijf', FA.conj(), FB)
        num = np.fft.irfft(FC, n=C, axis=2)
        FnA = np.fft.rfft(nzA[i0:i1], axis=1)
        cnt = np.fft.irfft(FnA.conj()[:, None, :] * FnB[None, :, :], n=C, axis=2)
        cnt = np.rint(cnt).astype(np.float32)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(cnt > 0.5, num / np.maximum(cnt, 1.0), -1.0)
        best = ratio.max(axis=2)
        out[i0:i1] = np.where(best > -0.5, 1.0 - best, 1.0)
    return np.clip(out, 0.0, 1.0)
