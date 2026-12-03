"""两个配置在同一批释放点上的 RIG_joint 配对差（按局聚类 bootstrap），用于消融表。

每个配置给多个种子的逐点 NLL 文件，逐点取平均后再比。第一个是基准，其余逐个与它比。

用法：
    python -m method.evaluation.paired_rig 基准=a_seed0.npz,a_seed1.npz 消融1=... [消融2=...]
"""
import sys
import numpy as np

from method.belief.fit_probe import PRIOR_JOINT


def load(spec):
    name, files = spec.split('=', 1)
    runs = [np.load(f) for f in files.split(',')]
    assert all((r['game'] == runs[0]['game']).all() for r in runs)
    return name, runs[0]['game'], np.mean([r['nll'] for r in runs], 0)


def diff(g, nb, nx):
    """nx 相对 nb 的 RIG_joint 差（正数 = nx 更好）与按局聚类 bootstrap 的 95% 区间。"""
    rng = np.random.default_rng(0)
    uniq, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv)
    s = np.bincount(inv, weights=nb - nx)
    boot = [s[i].sum() / cnt[i].sum() / PRIOR_JOINT for i in (rng.integers(0, len(uniq), len(uniq)) for _ in range(2000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (nb - nx).mean() / PRIOR_JOINT, lo, hi


def main():
    base, g, nb = load(sys.argv[1])
    print(f'{base}: RIG_joint {1 - nb.mean() / PRIOR_JOINT:.4f}（{len(np.unique(g))} 局）')
    for spec in sys.argv[2:]:
        name, g2, nx = load(spec)
        assert (g2 == g).all(), f'{name} 与基准的释放点不对应'
        d, lo, hi = diff(g, nb, nx)
        print(f'{name:10s} RIG_joint {1 - nx.mean() / PRIOR_JOINT:.4f}  相对{base} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')


if __name__ == '__main__':
    main()
