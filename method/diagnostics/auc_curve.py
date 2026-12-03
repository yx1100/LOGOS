"""AUC 随释放点推进的曲线：信念该不该随信息积累而收敛，这条曲线直接回答。

训练用全部点，评估按「这一局进行到第几成」分桶。
"""
import sys
import numpy as np, torch
from method.diagnostics.diagnose_features import split_by_game
from method.diagnostics.fit_seat_probe import roc_auc


def main():
    d = np.load(sys.argv[1], allow_pickle=True)
    S, idx = d['S'].astype(np.float32), d['index']
    games = idx[:, 0].astype(np.int64); t = idx[:, 1].astype(np.int64)
    Y = (idx[:, 2:].astype(np.int64) == 0).astype(np.float32)
    tr, va = split_by_game(games)

    # 每个点在本局中的进度，0 到 1
    prog = np.zeros(len(t), dtype=np.float32)
    for g in np.unique(games):
        ii = np.flatnonzero(games == g)
        prog[ii] = np.arange(len(ii)) / max(len(ii) - 1, 1)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X = torch.tensor(S, device=dev)
    X = (X - X[tr].mean((0, 1))) / (X[tr].std((0, 1)) + 1e-6)
    Yt = torch.tensor(Y, device=dev)
    tr_t, va_t = torch.tensor(tr, device=dev), torch.tensor(va, device=dev)

    torch.manual_seed(0)
    emb = torch.nn.Embedding(9, X.shape[2]).to(dev); torch.nn.init.zeros_(emb.weight)
    head = torch.nn.Sequential(torch.nn.Linear(X.shape[2], 256), torch.nn.GELU(),
                               torch.nn.Dropout(0.2), torch.nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(list(head.parameters()) + list(emb.parameters()),
                            lr=1e-3, weight_decay=1e-2)
    seats = torch.arange(9, device=dev)
    fwd = lambda b: head(X[b] + emb(seats)[None]).squeeze(-1)

    best, state = 0.5, None
    for _ in range(120):
        head.train()
        for i in range(0, len(tr_t), 512):
            b = tr_t[i:i + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(fwd(b), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            a = roc_auc(fwd(va_t).flatten(), Yt[va_t].flatten())
        if a > best:
            best, state = a, ({k: v.clone() for k, v in head.state_dict().items()},
                              emb.weight.detach().clone())
    head.load_state_dict(state[0]); emb.weight.data = state[1]
    head.eval()

    print(f'overall val AUC {best:.4f}')
    print(f'{"progress":>12s} {"points":>8s} {"AUC":>8s}')
    with torch.no_grad():
        lo = fwd(va_t)
    pv = prog[va]
    for lo_e, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        m = (pv >= lo_e) & (pv < hi)
        if m.sum() < 20:
            continue
        mt = torch.tensor(np.flatnonzero(m), device=dev)
        print(f'{lo_e:.1f}-{hi:<6.1f} {int(m.sum()):8d} '
              f'{roc_auc(lo[mt].flatten(), Yt[va_t][mt].flatten()):8.4f}')
    last = np.array([np.flatnonzero(games[va] == g)[-1] for g in np.unique(games[va])])
    lt = torch.tensor(last, device=dev)
    print(f'{"final point":>12s} {len(last):8d} '
          f'{roc_auc(lo[lt].flatten(), Yt[va_t][lt].flatten()):8.4f}')


if __name__ == '__main__':
    main()
