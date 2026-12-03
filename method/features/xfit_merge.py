"""信念端加深：把交叉拟合的 LoRA 编码器逐座位得分并入 SLB 的一元特征。

训练局（开发 600 + 扩充 584）上每局的得分来自没见过这局的那一折模型（两折交叉拟合，method/encoder/e2e_baseline.py --fold），
确认集上取两折模型 log-softmax 的平均。并到发言行为与结构特征（actsstruct）的 S 后面（27 → 32 维），
之后照常用 method/belief/fit_probe.py 训练（--acts 换成 actsstruct_e2e）。

    python -m method.features.xfit_merge results/04_encoder_e2e/e2e/xfit [e2e [actsstruct]]   # -> data/<base>_<tag>_{dev_600,extra_584,conf_1100}.npz
第三个参数换成消融用的发言行为文件（如 actsstruct_noclaim），得到对应消融加编码器得分的特征。
"""
import pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).parents[2]


def logsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def by_key(files):
    out = {}
    for f in files:
        d = np.load(f)
        for row, (g, t) in zip(logsm(d['logits']), d['index'][:, :2]):
            out.setdefault((int(g), int(t)), []).append(row)
    return out


def main():
    prefix = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'e2e'
    base = sys.argv[3] if len(sys.argv) > 3 else 'actsstruct'
    folds = sorted(HERE.glob(f'{prefix}_f[0-9].npz'))
    assert len(folds) >= 2, folds
    parts = {'dev_600': by_key([HERE / f'{f.with_suffix("")}_dev.npz' for f in folds]),
             'extra_584': by_key([HERE / f'{f.with_suffix("")}_extra.npz' for f in folds]),
             'conf_1100': by_key(folds)}
    for name, got in parts.items():
        a = np.load(HERE / f'data/{base}_{name}.npz')
        idx = a['index']
        n_src = {len(got[(int(g), int(t))]) for g, t in idx[:, :2]}
        assert n_src == ({len(folds)} if name == 'conf_1100' else {1}), (name, n_src)   # 训练局恰好来自一折
        E = np.stack([np.mean(got[(int(g), int(t))], 0) for g, t in idx[:, :2]]).astype(np.float32)
        np.savez_compressed(HERE / f'data/{base}_{tag}_{name}.npz', S=np.concatenate([a['S'], E], -1), P=a['P'], index=idx)
        print(name, E.shape)


if __name__ == '__main__':
    main()
