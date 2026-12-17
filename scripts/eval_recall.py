#!/usr/bin/env python3
"""eval_recall.py -- Recall@N 评测: 本文方法 vs Scan Context (只用 numpy + matplotlib)

协议:
  query = ref = 库里的全部帧 (去程 1471 帧)
  真值  = 位置差 <= 2 m
  屏蔽  = 与查询时间差 < 0.15 s 的库帧 (同一趟相邻帧不算回环; 否则 top-1 必然是自己)
  本文方法 = 逐帧全局检索 (余弦相似度)      SC = 逐帧全局检索 (SC 距离)

用法:
  python3 scripts/eval_recall.py --db out/db --out out/recall_n
     -> 终端打印 R@1/5/10/20/50/100 + AUC, 并保存 out/recall_n.png / .json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lidar_intensity_image_loop import sc as scmod                       # noqa: E402


def recall_at_n(order, gt, ns):
    return np.array([float(np.mean([gt[i, order[i, :N]].any() for i in range(len(order))]))
                     for N in ns])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default='out/db')
    ap.add_argument('--out', default='out/recall_n')
    ap.add_argument('--gt-dist', type=float, default=2.0)
    ap.add_argument('--exclude-dt', type=float, default=0.15)
    ap.add_argument('--max-n', type=int, default=100)
    ap.add_argument('--no-plot', action='store_true')
    a = ap.parse_args()

    z = np.load(os.path.join(a.db, 'db.npz'))
    vpr, sc, P, stamps = z['vpr'], z['sc'], z['poses_t'], z['stamps']
    N = len(stamps)
    print(f'库 {N} 帧 | VPR {vpr.shape} | SC {sc.shape} | 真值 ±{a.gt_dist} m | '
          f'排除 |dt|<{a.exclude_dt} s')

    S_ours = vpr @ vpr.T                       # 余弦相似度, 越大越好
    D_sc = scmod.sc_distance(sc, sc)           # SC 距离, 越小越好

    dpos = np.linalg.norm(P[:, None] - P[None], axis=2)
    dt = np.abs(stamps[:, None] - stamps[None])
    valid = dt >= a.exclude_dt
    np.fill_diagonal(valid, False)
    gt = (dpos <= a.gt_dist) & valid
    ns = list(range(1, a.max_n + 1))
    print(f'有效 (query, 库帧) 对 {int(valid.sum()):,}; 正样本 {int(gt.sum()):,} '
          f'(每帧平均 {gt.sum(1).mean():.1f} 个真值伙伴)')

    res = {}
    for name, score in (('ours', S_ours), ('SC', -D_sc)):
        s = np.where(valid, score, -np.inf)
        order = np.argsort(-s, axis=1)
        rn = recall_at_n(order, gt, ns)
        # Recall@N 曲线下面积 (N=1..max_n 上对 N 归一化的梯形积分, 仅作单一标量参考)
        trap = getattr(np, 'trapezoid', None) or np.trapz
        auc = float(trap(rn, ns) / (a.max_n - 1))
        res[name] = dict(recall_at_n=rn, auc=auc)
        print(f'  [{name:4s}] ' + '  '.join(f'R@{k}={rn[k-1]:.3f}'
                                            for k in (1, 5, 10, 20, 50, 100) if k <= a.max_n))

    print(f'\n{"方法":10s} ' + ''.join(f'{"R@"+str(k):>8s}' for k in (1, 5, 10, 20, 50, 100)))
    for name, label in (('ours', '本文方法'), ('SC', 'Scan Context')):
        rn = res[name]['recall_at_n']
        print(f'{label:10s} ' + ''.join(f'{rn[k-1]:8.3f}' for k in (1, 5, 10, 20, 50, 100)))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    with open(a.out + '.json', 'w') as f:
        json.dump(dict(n_frames=N, gt_dist=a.gt_dist, exclude_dt=a.exclude_dt,
                       n_valid_pairs=int(valid.sum()), n_positives=int(gt.sum()),
                       recall_at_n={k: {str(n): round(float(v), 5)
                                        for n, v in zip(ns, res[k]['recall_at_n'])}
                                    for k in res}), f, indent=2)
    print(f'[out] {a.out}.json')

    if a.no_plot:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style = {'ours': ('tab:red', 'Ours (patch-intensity image + DINOv2/VLAD)'),
             'SC': ('tab:blue', 'Scan Context (elevation x azimuth, max z)')}
    for k in ('ours', 'SC'):
        c, lab = style[k]
        rn = res[k]['recall_at_n'] * 100
        ax.plot(ns, rn, color=c, lw=2, label=f'{lab}\nR@1 = {rn[0]:.1f}%')
    ax.set_xlabel('N  (top-N retrieved)')
    ax.set_ylabel('Recall@N  (%)')
    ax.set_title(f'Recall@N   CBD_Building_02 outbound, {N} queries, GT +-{a.gt_dist:g} m')
    ax.set_xlim(1, a.max_n)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out + '.png', dpi=150)
    print(f'[out] {a.out}.png')


if __name__ == '__main__':
    main()
