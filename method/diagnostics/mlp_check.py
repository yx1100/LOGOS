"""线性探针读不出身份，先确认是不是「线性」这一条限制造成的。"""
import sys
import numpy as np, torch
from method.diagnostics.diagnose_features import split_by_game

d = np.load(sys.argv[1], allow_pickle=True)
Z, idx = d['Z'].astype(np.float32), d['index']
games = idx[:, 0].astype(np.int64); roster = idx[:, 2:].astype(np.int64)
tr, va = split_by_game(games)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
X = torch.tensor(Z, device=dev); X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
Y = torch.tensor((roster == 0).astype(np.float32), device=dev)     # 9 个座位是否为狼
tr_t, va_t = torch.tensor(tr, device=dev), torch.tensor(va, device=dev)

for name, hid in (('linear', 0), ('mlp-256', 256), ('mlp-1024', 1024)):
    torch.manual_seed(0)
    m = (torch.nn.Linear(X.shape[1], 9) if hid == 0 else torch.nn.Sequential(
        torch.nn.Linear(X.shape[1], hid), torch.nn.GELU(),
        torch.nn.Dropout(0.2), torch.nn.Linear(hid, 9))).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    best = 0.0
    for ep in range(150):
        m.train()
        for i in range(0, len(tr_t), 1024):
            b = tr_t[i:i+1024]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            acc = ((m(X[va_t]) > 0).float() == Y[va_t]).float().mean().item()
        best = max(best, acc)
    print(f'{name:9s} seat-is-wolf acc {best:.4f}   (base rate 0.667)')
