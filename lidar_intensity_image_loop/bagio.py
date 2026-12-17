"""rosbag2 (.db3) 读取 + livox CustomMsg 手写 CDR 解码 + 轨迹读取.

本模块不依赖 ROS / livox_ros_driver: 直接用 sqlite3 打开 .db3, 按实测的 CDR 布局解出点云.

CDR 布局 (实测 CBD_Building_01/02, Retail_Street, HIT_Graffiti 一致):
    0..3    encapsulation (00 01 00 00)
    4..7    stamp.sec (int32)     8..11  stamp.nanosec (uint32)
    12..15  frame_id length       16..    frame_id (含结尾 '\\0')
    32..39  timebase (uint64)
    40..43  lidar_id (uint8) + rsvd[3]
    44..47  point_num (uint32)
    48..    points[]: 每点 20 字节 (u32 offset_time, f32 x,y,z, u8 refl,tag,line, pad)
                     最后一点不带尾部 pad -> 总长 = 48 + 20*N - 1
"""
import sqlite3
import struct
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

PT_DTYPE = np.dtype([('t', '<u4'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                     ('refl', 'u1'), ('tag', 'u1'), ('line', 'u1'), ('pad', 'u1')])


@dataclass
class Scan:
    """一帧点云: 雷达系 xyz + 反射强度 + 帧时间戳(秒) + 帧序号"""
    idx: int
    stamp: float
    xyz: np.ndarray      # (N,3) float32
    refl: np.ndarray     # (N,)  float32, 0..255


def open_bag(path: str):
    """返回 (sqlite 连接, lidar topic id, topic name, topic type)"""
    con = sqlite3.connect(path)
    for tid, name, typ in con.execute('SELECT id, name, type FROM topics'):
        if 'CustomMsg' in typ:
            return con, tid, name, typ
    raise RuntimeError(f'no livox CustomMsg topic in {path}')


def decode_custom_msg(data: bytes):
    """返回 (stamp_sec, points_recarray)."""
    if data[:2] != b'\x00\x01':
        raise ValueError('unexpected CDR encapsulation: %s' % data[:4].hex())
    sec = struct.unpack_from('<i', data, 4)[0]
    nsec = struct.unpack_from('<I', data, 8)[0]
    pnum = struct.unpack_from('<I', data, 44)[0]
    expect = 48 + 20 * pnum - 1
    if len(data) == expect:
        return sec + nsec * 1e-9, np.frombuffer(data, PT_DTYPE, count=pnum - 1, offset=48)
    if len(data) == 48 + 20 * pnum:            # 兼容最后一点也带 pad
        return sec + nsec * 1e-9, np.frombuffer(data, PT_DTYPE, count=pnum, offset=48)
    raise ValueError(f'CDR layout mismatch: len={len(data)} pnum={pnum} expect={expect}')


def iter_scans(bag_path: str, stride: int = 1, min_range: float = 0.0,
               max_range: float = 1e9, with_intensity: bool = True) -> Iterator[Scan]:
    """流式遍历 bag 里的每一帧点云 (按时间排序). 大 bag 不吃内存."""
    con, tid, _, _ = open_bag(bag_path)
    cur = con.execute('SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp', (tid,))
    for i, (_, data) in enumerate(cur):
        if i % stride:
            continue
        try:
            stamp, p = decode_custom_msg(data)
        except ValueError:
            continue
        xyz = np.stack([p['x'], p['y'], p['z']], 1).astype(np.float32)
        r = np.linalg.norm(xyz, axis=1)
        m = (r > min_range) & (r < max_range)
        xyz = xyz[m]
        refl = p['refl'][m].astype(np.float32) if with_intensity else np.zeros(len(xyz), np.float32)
        yield Scan(idx=i, stamp=stamp, xyz=xyz, refl=refl)


def count_frames(bag_path: str) -> int:
    con, tid, _, _ = open_bag(bag_path)
    return con.execute('SELECT count(*) FROM messages WHERE topic_id=?', (tid,)).fetchone()[0]


def frame_stamps(bag_path: str, stride: int = 1):
    """只取每帧时间戳 (给位姿对齐用, 不解点云)"""
    con, tid, _, _ = open_bag(bag_path)
    out = []
    for i, (ts, data) in enumerate(con.execute(
            'SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp', (tid,))):
        if i % stride:
            continue
        try:
            stamp, _ = decode_custom_msg(data)
        except ValueError:
            continue
        out.append(stamp)
    return np.array(out)


# ------------------------------------------------------------------ 轨迹
def load_traj(path: str):
    """读轨迹: 每行 time + 3 平移 + 4 四元数 (xyzw, 多余的列忽略).

    支持 TUM 格式 (8 列) 与 alidarState (26 列).
    返回 (t, P (N,3), quat (N,4) xyzw)
    """
    a = np.loadtxt(path)
    if a.ndim == 1:
        a = a[None]
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def align_traj_to_frames(traj_t: np.ndarray, frame_t: np.ndarray):
    """把轨迹位姿对齐到帧序号.

    轨迹时间基可能与点云不同 (如 LIVOM 输出用另一时钟), 先用两端对齐估一个常偏移,
    再按最近邻匹配. 返回 (每个帧对应的轨迹下标 或 -1, 估计的常偏移).
    """
    n = len(traj_t)
    off = float(frame_t[0] - traj_t[0])            # 起点对齐
    # 用两端的差值取平均, 更稳
    off2 = float(frame_t[-1] - traj_t[-1])
    off = 0.5 * (off + off2)
    tt = traj_t + off
    idx = np.searchsorted(tt, frame_t)
    idx = np.clip(idx, 1, n - 1)
    sel = np.where(np.abs(tt[idx - 1] - frame_t) < np.abs(tt[idx] - frame_t), idx - 1, idx)
    ok = np.abs(tt[sel] - frame_t) < 0.25          # 半个采样周期内算匹配上
    sel = np.where(ok, sel, -1)
    return sel, off


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """xyzw -> 3x3 旋转矩阵 (支持 (N,4))"""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 1:
        x, y, z, w = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def yaw_of(q: np.ndarray) -> np.ndarray:
    """四元数 -> 偏航角 (rad), 机体系 x 朝前"""
    q = np.asarray(q, dtype=np.float64)
    return np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


def read_scan(bag_path: str, frame_idx: int, min_range: float = 0.0, max_range: float = 1e9) -> Optional[Scan]:
    """按帧序号读一帧点云 (不分全表)"""
    con, tid, _, _ = open_bag(bag_path)
    row = con.execute('SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp '
                      'LIMIT 1 OFFSET ?', (tid, frame_idx)).fetchone()
    if row is None:
        return None
    _, data = row
    stamp, p = decode_custom_msg(data)
    xyz = np.stack([p['x'], p['y'], p['z']], 1).astype(np.float32)
    r = np.linalg.norm(xyz, axis=1)
    m = (r > min_range) & (r < max_range)
    return Scan(idx=frame_idx, stamp=stamp, xyz=xyz[m], refl=p['refl'][m].astype(np.float32))
