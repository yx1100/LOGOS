"""座位寻址读出的诊断：共享读出头 + 座位嵌入，比对边界向量读出。

先只看「该座位是不是狼」的准确率，base rate 0.667。过不了这条就不用谈 RIG。
"""
import sys
import numpy as np, torch
from method.diagnostics.diagnose_features import split_by_game


def fit(X, Y, tr, va, seat_emb=True, epochs=120, lr=1e-3, wd=1e-2, hid=0):
    """X: (N, 9, H) 每个座位一条特征；Y: (N, 9) 是否为狼。读出头在座位之间共享。"""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X = torch.tensor(X, dtype=torch.float32, device=dev)
    mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
    X = (X - mu) / sd
    Y = torch.tensor(Y, dtype=torch.float32, device=dev)
    tr = torch.tensor(tr, device=dev); va = torch.tensor(va, device=dev)
    H = X.shape[2]

    torch.manual_seed(0)
    emb = torch.nn.Embedding(9, H).to(dev) if seat_emb else None
    if emb is not None:
        torch.nn.init.zeros_(emb.weight)
    head = (torch.nn.Linear(H, 1) if hid == 0 else torch.nn.Sequential(
        torch.nn.Linear(H, hid), torch.nn.GELU(), torch.nn.Dropout(0.2),
        torch.nn.Linear(hid, 1))).to(dev)
    params = list(head.parameters()) + (list(emb.parameters()) if emb is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    seats = torch.arange(9, device=dev)

    def fwd(b):
        x = X[b]
        if emb is not None:
            x = x + emb(seats)[None]
        return head(x).squeeze(-1)

    best = (0.0, 0.5)
    for _ in range(epochs):
        head.train()
        for i in range(0, len(tr), 512):
            b = tr[i:i + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(fwd(b), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            lo = fwd(va)
            acc = ((lo > 0).float() == Y[va]).float().mean().item()
            auc = roc_auc(lo.flatten(), Y[va].flatten())
        if auc > best[1]:
            best = (acc, auc)
    return best


def roc_auc(score, label):
    """准确率在 base rate 0.667 下会退化成「全猜不是狼」，用 AUC 才看得出有没有排序信号。"""
    order = torch.argsort(score)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float32)
    pos, neg = label.sum(), (1 - label).sum()
    if pos == 0 or neg == 0:
        return 0.5
    return ((ranks[label > 0].sum() - pos * (pos + 1) / 2) / (pos * neg)).item()


def main():
    d = np.load(sys.argv[1], allow_pickle=True)
    S, Z, idx = d['S'].astype(np.float32), d['Z'].astype(np.float32), d['index']
    games = idx[:, 0].astype(np.int64); roster = idx[:, 2:].astype(np.int64)
    Y = (roster == 0).astype(np.float32)
    tr, va = split_by_game(games)
    print(f'points {len(idx)}  games {len(np.unique(games))}  hidden {S.shape[2]}  base rate 0.667')

    # 边界向量读出是 (N, H)，要广播到九个座位；提及版的 Z 已经是 (N, 9, H)，直接用
    Zr = Z if Z.ndim == 3 else np.repeat(Z[:, None, :], 9, axis=1)
    # 提及版的 Z 是 own-only 那一半，不是边界向量，行名跟着数据形状走
    base = 'own-only' if Z.ndim == 3 else 'boundary'
    for name, X, hid in ((f'{base} linear', Zr, 0), (f'{base} mlp', Zr, 256),
                         ('seat    linear', S, 0), ('seat    mlp', S, 256)):
        acc, auc = fit(X, Y, tr, va, hid=hid)
        print(f'{name:14s} acc {acc:.4f}   AUC {auc:.4f}', flush=True)


if __name__ == '__main__':
    main()
