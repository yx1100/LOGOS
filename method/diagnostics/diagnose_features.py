"""R006 诊断：先确认 z_t 到底编码了什么，再判断是表征没信号还是拟合有问题。"""
import sys
import numpy as np
import torch

def split_by_game(games, frac=0.8, seed=7):
    uniq = np.unique(games); rng = np.random.default_rng(seed); rng.shuffle(uniq)
    tr = set(uniq[: int(len(uniq) * frac)].tolist())
    m = np.array([g in tr for g in games])
    return np.flatnonzero(m), np.flatnonzero(~m)

def logreg(X, y, tr, va, classes, epochs=200, lr=1e-2, wd=1e-3):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X = torch.tensor(X, dtype=torch.float32, device=dev)
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    y = torch.tensor(y, dtype=torch.long, device=dev)
    tr = torch.tensor(tr, device=dev); va = torch.tensor(va, device=dev)
    m = torch.nn.Linear(X.shape[1], classes).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    best = (1e9, 0.0)
    for ep in range(epochs):
        for i in range(0, len(tr), 1024):
            b = tr[i:i+1024]
            loss = torch.nn.functional.cross_entropy(m(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            lo = m(X[va]); v = torch.nn.functional.cross_entropy(lo, y[va]).item()
            acc = (lo.argmax(1) == y[va]).float().mean().item()
        if v < best[0]: best = (v, acc)
    return best

def main():
    d = np.load(sys.argv[1], allow_pickle=True)
    Z, idx = d['Z'].astype(np.float32), d['index']
    games, t = idx[:, 0].astype(np.int64), idx[:, 1].astype(np.int64)
    roster = idx[:, 2:].astype(np.int64)
    tr, va = split_by_game(games)
    print(f'points {len(Z)}  games {len(np.unique(games))}  hidden {Z.shape[1]}')

    # 1. 完整性检查：z 能不能预测「这是第几个释放点」的分桶。能，说明特征没坏。
    bucket = np.clip(t // 6, 0, 4)
    nll, acc = logreg(Z, bucket, tr, va, 5)
    print(f'sanity  release-point bucket (5 classes): acc {acc:.3f}  (chance ~0.2-0.4)')

    # 2. 每个座位是不是狼，9 个二分类合起来看整体准确率
    accs = []
    for s in range(9):
        _, a = logreg(Z, (roster[:, s] == 0).astype(np.int64), tr, va, 2)
        accs.append(a)
    print(f'seat-is-wolf binary: mean acc {np.mean(accs):.4f}  (base rate 0.667)  '
          f'per-seat {[round(a,3) for a in accs]}')

    # 3. 只用每局最后 3 个释放点，信号应该最强
    last = np.zeros(len(Z), bool)
    for g in np.unique(games):
        ii = np.flatnonzero(games == g)
        last[ii[-3:]] = True
    trl = np.array([i for i in tr if last[i]]); val = np.array([i for i in va if last[i]])
    accs = []
    for s in range(9):
        _, a = logreg(Z, (roster[:, s] == 0).astype(np.int64), trl, val, 2)
        accs.append(a)
    print(f'late points only ({len(trl)}+{len(val)}): seat-is-wolf mean acc {np.mean(accs):.4f}')

if __name__ == '__main__':
    main()
