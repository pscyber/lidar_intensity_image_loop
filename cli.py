"""命令行入口: build-db / query

  # 建库 (只建去程: --ref-frac 0.6286 = 前 1471 帧)
  /home/ps/miniconda3/envs/cudi/bin/python -m lidar_intensity_image_loop build-db \\
      --bag <CBD_02.db3> --traj data/CBD_Building_02_fl2.txt --out out/db --ref-frac 0.6286

  # 单帧检索: 一帧点云 -> 面片强度图 -> 描述子 -> top-k 库帧 (含 SC 对照)
  /home/ps/miniconda3/envs/cudi/bin/python -m lidar_intensity_image_loop query \\
      --db out/db --bag <CBD_02.db3> --frame 800 --topk 5

评测 (Recall@N, ours vs SC) 在 scripts/eval_recall.py, 只用 numpy+matplotlib.
"""
import argparse
import json
import os

import numpy as np

from .config import Cfg
from . import bagio, database
from .retrieve import Retriever


def cmd_build_db(a):
    cfg = Cfg()
    for k, v in vars(a).items():                     # 允许命令行覆盖 cfg 字段
        if k in cfg.__dataclass_fields__ and v is not None:
            setattr(cfg, k, v)
    database.build_db(a.bag, a.traj, a.out, cfg, stride=a.stride)


def cmd_query(a):
    rl = Retriever(a.db, device=a.device)
    cfg = rl.cfg
    scan = bagio.read_scan(a.bag, a.frame, cfg.min_range, cfg.max_range)
    if scan is None:
        raise SystemExit(f'no frame {a.frame} in {a.bag}')
    excl = rl.exclude_mask(scan.stamp, a.exclude_dt, a.frame)
    vpr_res, sc_res = rl.retrieve(scan.xyz, scan.refl, topk=a.topk, exclude_mask=excl)

    print(f'frame #{a.frame}  stamp {scan.stamp:.3f}  pts {len(scan.xyz)}  '
          f'(排除 |dt|<{a.exclude_dt}s 的库帧)')
    print(f'{"":4s}  {"ours: 库帧 (相似度)  与查询帧位置差":44s} | {"SC: 库帧 (距离)  位置差":36s}')
    out = dict(frame=a.frame, stamp=scan.stamp, ours=[], sc=[])
    for k in range(a.topk):
        jv, sv = vpr_res[k]
        js, ds = sc_res[k]
        dv = rl.pose_distance(jv, a.frame)
        ds_ = rl.pose_distance(js, a.frame)
        fv = f'#{jv:5d} {sv:+.3f}  {dv:6.2f} m' if dv is not None else f'#{jv:5d} {sv:+.3f}'
        fs = f'#{js:5d} {ds:.3f}  {ds_:6.2f} m' if ds_ is not None else f'#{js:5d} {ds:.3f}'
        print(f'{k+1:4d}  {fv:44s} | {fs:36s}')
        out['ours'].append(dict(rank=k + 1, db_idx=jv, sim=sv,
                                frame=int(rl.db.frame_idx[jv]), dist_m=dv))
        out['sc'].append(dict(rank=k + 1, db_idx=js, sc_dist=ds,
                              frame=int(rl.db.frame_idx[js]), dist_m=ds_))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f'[out] {a.out}')


def main():
    ap = argparse.ArgumentParser(prog='lidar_intensity_image_loop', description='点云回环检索 (面片强度图 + DINOv2/VLAD)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build-db', help='从 bag + 轨迹建地图库')
    b.add_argument('--bag', required=True)
    b.add_argument('--traj', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--stride', type=int, default=1)
    b.add_argument('--ref-frac', type=float, default=None, help='用前多少比例的帧建库 (去程=0.6286)')
    b.set_defaults(func=cmd_build_db)

    q = sub.add_parser('query', help='单帧点云 -> 检索 top-k (含 SC 对照)')
    q.add_argument('--db', required=True)
    q.add_argument('--bag', required=True)
    q.add_argument('--frame', type=int, required=True)
    q.add_argument('--topk', type=int, default=5)
    q.add_argument('--exclude-dt', type=float, default=0.15)
    q.add_argument('--out', default='')
    q.add_argument('--device', default=None)
    q.set_defaults(func=cmd_query)

    a = ap.parse_args()
    a.func(a)


if __name__ == '__main__':
    main()
