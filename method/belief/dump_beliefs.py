"""把训练好的 SLB 在目标集上的后验落盘，供 E3 的决策通道当输入。

产出两种形式：逐座位边际 (N,9,5)，以及 top-20 合法世界与其概率。
后者才是我们定义的信念状态 b 本身；边际只是它的一个有损投影，C1b 已经证明
联合结构里有边际丢掉的东西。三个通道都用同一种呈现形式，避免格式差异混入比较。
  pair   带关系势能的完整模型（E1 主结果）
  marg   去掉交互项的同一模型（φ_marg 通道用）
  sup    同预算的逐座位独立分类器，不做合法世界归一化（监督对照通道用）

用法：
    python -m method.belief.dump_beliefs <train.npz> [train2.npz ...] --eval <eval.npz> [--pca 512]
"""
import argparse, pathlib
import numpy as np
import torch

from method.belief.fit_probe import legal_worlds, world_index, SLB, run

ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


class SeatSoftmax(torch.nn.Module):
    """同预算对照：九个座位各自 5 类 softmax，不枚举合法世界。"""

    def __init__(self, hidden):
        super().__init__()
        self.head = torch.nn.Linear(hidden, 5)
        self.seat_emb = torch.nn.Parameter(torch.zeros(9, hidden))

    def forward(self, z):
        return self.head(z + self.seat_emb)              # (B, 9, 5)


def load(paths, want_pair=True):
    Zs, idxs, Ps, off = [], [], [], 0
    for f in paths:
        d = np.load(f, allow_pickle=True)
        z, ix = d['S'].astype(np.float32), d['index'].astype(np.int64).copy()
        ix[:, 0] += off; off = ix[:, 0].max() + 1
        Zs.append(z); idxs.append(ix)
        if want_pair:
            Ps.append(d['P'].astype(np.float32))
    return (np.concatenate(Zs), np.concatenate(idxs),
            np.concatenate(Ps) if Ps else None)


def fit_and_dump(train, evalf, pca, dev):
    worlds = legal_worlds(); widx = world_index(worlds)
    W = torch.tensor(worlds, device=dev)
    Z, idx, P = load(train)
    Ze, idxe, Pe = load([evalf])
    y = idx[:, 2:]; games = idx[:, 0]

    out = {}
    for mode in ('pair', 'none'):
        # 训练循环与 fit_probe.run 相同，但轮数上限 40、不固定随机种子，和 E1 主结果不是同一次训练
        model, mu, sd, V, pmu, psd = train_model(Z, y, games, P, worlds, widx, mode, pca, dev)
        Zt = prep(Ze, mu, sd, V, dev)
        Pt = (torch.tensor(Pe, dtype=torch.float32, device=dev) - pmu) / psd
        name = 'pair' if mode == 'pair' else 'marg'
        m, ti, tp = marginals(model, Zt, Pt, W, worlds, dev)
        out[name] = m; out[name + '_topi'] = ti; out[name + '_topp'] = tp

    # 监督对照：同样的特征、同样的座位嵌入，但不走合法世界
    model, mu, sd, V, _, _ = train_seat_softmax(Z, y, games, worlds, pca, dev)
    Zt = prep(Ze, mu, sd, V, dev)
    with torch.no_grad():
        out['sup'] = torch.cat([torch.softmax(model(Zt[i:i + 2048]), -1).cpu()
                                for i in range(0, len(Zt), 2048)]).numpy()
    ti, tp = marginals_to_worlds(out['sup'], worlds, dev)
    out['sup_topi'] = ti; out['sup_topp'] = tp
    out['worlds'] = worlds.astype(np.int8)
    return out, idxe


def prep(Z, mu, sd, V, dev):
    Zt = (torch.tensor(Z, dtype=torch.float32, device=dev) - mu) / sd
    return Zt @ V if V is not None else Zt


def _split(games):
    uniq = np.unique(games); rng = np.random.default_rng(7); rng.shuffle(uniq)
    tr = set(uniq[: int(len(uniq) * .9)].tolist())
    m = np.array([g in tr for g in games])
    return np.flatnonzero(m), np.flatnonzero(~m)


def _standardise(Z, tr, pca, dev):
    Zt = torch.tensor(Z, dtype=torch.float32, device=dev)
    mu, sd = Zt[tr].mean((0, 1)), Zt[tr].std((0, 1)) + 1e-6
    Zt = (Zt - mu) / sd
    V = None
    if pca and pca < Zt.shape[2]:
        flat = Zt[tr].reshape(-1, Zt.shape[2])
        flat = flat[torch.randperm(len(flat), device=dev)[:20000]]
        _, _, V = torch.pca_lowrank(flat, q=pca, center=False)
        Zt = Zt @ V
    return Zt, mu, sd, V


def train_model(Z, y, games, P, worlds, widx, mode, pca, dev, epochs=40):
    tr, va = _split(games)
    Zt, mu, sd, V = _standardise(Z, tr, pca, dev)
    Pt = torch.tensor(P, dtype=torch.float32, device=dev)
    pmu, psd = Pt[tr].mean((0, 1)), Pt[tr].std((0, 1)) + 1e-6
    Pt = (Pt - pmu) / psd
    W = torch.tensor(worlds, device=dev)
    tgt = torch.tensor([widx[tuple(r)] for r in y.tolist()], device=dev)
    tr_t, va_t = torch.tensor(tr, device=dev), torch.tensor(va, device=dev)
    m = SLB(Zt.shape[2], 4, mode, Pt.shape[2]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        for i in range(0, len(tr_t), 512):
            b = tr_t[i:i + 512]
            loss = torch.nn.functional.cross_entropy(m.world_scores(Zt[b], W, P=Pt[b]), tgt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = torch.nn.functional.cross_entropy(m.world_scores(Zt[va_t], W, P=Pt[va_t]), tgt[va_t]).item()
        if v < best - 1e-4:
            best, state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    m.load_state_dict(state); m.eval()
    print(f'  {mode}: 早停时验证 world-NLL {best:.4f}')
    return m, mu, sd, V, pmu, psd


def train_seat_softmax(Z, y, games, worlds, pca, dev, epochs=40):
    tr, va = _split(games)
    Zt, mu, sd, V = _standardise(Z, tr, pca, dev)
    yt = torch.tensor(y, dtype=torch.long, device=dev)
    tr_t, va_t = torch.tensor(tr, device=dev), torch.tensor(va, device=dev)
    m = SeatSoftmax(Zt.shape[2]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        for i in range(0, len(tr_t), 512):
            b = tr_t[i:i + 512]
            loss = torch.nn.functional.cross_entropy(m(Zt[b]).reshape(-1, 5), yt[b].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = torch.nn.functional.cross_entropy(
                m(Zt[va_t]).reshape(-1, 5), yt[va_t].reshape(-1)).item()
        if v < best - 1e-4:
            best, state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    m.load_state_dict(state); m.eval()
    print(f'  sup: 早停时验证逐座位 NLL {best:.4f}')
    return m, mu, sd, V, None, None


def marginals(model, Zt, Pt, W, worlds, dev, chunk=1024, topk=20):
    onehot = torch.nn.functional.one_hot(W, 5).float()
    out, ti, tp = [], [], []
    with torch.no_grad():
        for i in range(0, len(Zt), chunk):
            s = model.world_scores(Zt[i:i + chunk], W, P=Pt[i:i + chunk])
            post = torch.softmax(s, -1)
            out.append(torch.einsum('bw,wjr->bjr', post, onehot).cpu())
            v, k = post.topk(topk, -1)
            ti.append(k.cpu()); tp.append(v.cpu())
    return (torch.cat(out).numpy(), torch.cat(ti).numpy().astype(np.int16),
            torch.cat(tp).numpy().astype(np.float16))


def marginals_to_worlds(marg, worlds, dev, chunk=1024, topk=20):
    """逐座位边际连乘后在合法世界上归一化，给监督对照一个同格式的「联合」。"""
    W = torch.tensor(worlds, device=dev)
    ti, tp = [], []
    with torch.no_grad():
        for i in range(0, len(marg), chunk):
            m = torch.tensor(marg[i:i + chunk], dtype=torch.float32, device=dev)
            seat = torch.arange(9, device=dev)
            lp = torch.log(m.clamp_min(1e-9))[:, seat[None, :], W].sum(-1)
            post = torch.softmax(lp, -1)
            v, k = post.topk(topk, -1)
            ti.append(k.cpu()); tp.append(v.cpu())
    return torch.cat(ti).numpy().astype(np.int16), torch.cat(tp).numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('train', nargs='+'); ap.add_argument('--eval', required=True)
    ap.add_argument('--pca', type=int, default=512)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    out, idxe = fit_and_dump(a.train, a.eval, a.pca, dev)
    p = pathlib.Path('data') / (pathlib.Path(a.eval).stem + '_beliefs.npz')
    np.savez_compressed(p, index=idxe.astype(np.int16), **out)
    for k, v in out.items():
        extra = f'  top-20 质量和 {v.sum(-1).mean():.3f}' if k.endswith('_topp') else ''
        print(f'{k}: {v.shape}{extra}')
    print(f'-> {p}')


if __name__ == '__main__':
    main()
