"""换信念模型后的决策基准（只用缓存的 plain 调用，不花钱）。

决策基准里存的信念来自 step2p64_prefc（第一自报身份规则加入前的主模型）。这里在同一批决策点上，
用别的检查点重新算视角后验与候选信念，重做「只信念」与融合（α 在校准集网格选）。
注入信念的条件（table、bse、pointer、dose）要重新调用大模型，这里不涉及。

    python -m method.decision.fusion_newbelief     # -> results/05_decision/fusion_newbelief.json
"""
import json, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.decision.dgi as dgi; import method.evaluation.eval_c1 as eval_c1

HERE = pathlib.Path(__file__).parents[2]
MODELS = {'full': ('results/03_ablation_sensitivity/step2p64/full_seed{}.pt', 'data/actsstruct_conf_1100.npz'),
          'full_e2e': ('results/03_ablation_sensitivity/step2p64/full_e2e_seed{}.pt', 'data/actsstruct_e2e_conf_1100.npz')}


def new_beliefs(rows, ckpt, acts_path, head=None):
    """决策点上的候选信念：公共后验（三种子平均）→ 决策者的座位视图 → 乘决策者硬掩码 → 候选上的目标身份概率。
    head 为座位视图软私有项（seat_view.SeatHead）的存盘路径；不给时座位视图只有硬掩码。"""
    feats = np.load(HERE / 'data/men08v3_conf_1100.npz'); acts = np.load(HERE / acts_path)
    idx = feats['index']; row = {(int(g), int(q)): i for i, (g, q) in enumerate(idx[:, :2])}
    keep = np.zeros(len(idx), bool)
    for r in rows:
        keep[row[(r['p']['gi'], r['p']['point'])]] = True
    at = {k: j for j, k in enumerate(np.flatnonzero(keep))}
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / ckpt.format(s), feats, acts, keep), -1) for s in range(3)) / 3
    if head is not None:
        from method.belief.seat_view import SeatHead, hard_mask
        sh = SeatHead().to(post.device); sh.load_state_dict(torch.load(HERE / head, map_location=post.device)); sh.eval()
        priv = np.load(HERE / 'data/priv_conf_1100.npz'); assert (priv['index'][:, :2] == idx[:, :2]).all()
        K = torch.tensor(priv['K'][keep], device=post.device); own = torch.tensor(priv['own'][keep].astype(np.int64), device=post.device)
    out = []
    for r in rows:
        p = r['p']; j = at[row[(p['gi'], p['point'])]]
        if head is None:
            q = post[j]
        else:
            s = p['seat'] - 1
            with torch.no_grad():
                q = torch.softmax(torch.log(post[j] + 1e-30) + hard_mask(K[j:j + 1], own[j:j + 1], eval_c1.W)[0, s]
                                  + sh.adjust(K[j:j + 1], eval_c1.W)[0, s], 0)
        q = q * dgi.mask(p, eval_c1.W)
        tab = (q[:, None, None] * eval_c1.ONEHOT).sum(0) / q.sum()
        tgt = tab[:, dgi.TARGET[p['kind']]].sum(1).cpu().numpy()
        b = np.array([tgt[c - 1] for c in p['cand']]); out.append(b / b.sum())
    return out


def main():
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs)
    beliefs = {'prefc_stored': [r['b'] for r in rows]}
    for name, (ck, ac) in MODELS.items():
        beliefs[name] = new_beliefs(rows, ck, ac)
    cal = np.array([r['part'] == 'gate' for r in rows]); te = ~cal
    games = [r['p']['game_id'] for r, t in zip(rows, te) if t]; ug = sorted(set(games)); gi = np.array([ug.index(x) for x in games])
    members = [np.flatnonzero(gi == g) for g in range(len(ug))]
    rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    ci = lambda x: [round(float(x.mean()), 4), *np.percentile([x[np.concatenate([members[g] for g in p])].mean() for p in picks], [2.5, 97.5]).round(4).tolist()]
    kinds = np.array([r['p']['kind'] for r in rows])[te]
    grid = np.linspace(0, 1, 21); out = {}; fus = {}
    for name, B in beliefs.items():
        hit = lambda a, sel: np.array([r['hit'][dgi.fuse(b, r['l'], a)] for r, b, s in zip(rows, B, sel) if s])
        a = float(grid[np.argmax([hit(x, cal).mean() for x in grid])])
        bel = np.array([r['hit'][np.argmax(b)] for r, b, t in zip(rows, B, te) if t]); fus[name] = hit(a, te)
        out[name] = {'alpha': a, 'belief': {'all': float(bel.mean()), **{k: float(bel[kinds == k].mean()) for k in dgi.KINDS}},
                     'fusion': {'all': float(fus[name].mean()), **{k: float(fus[name][kinds == k].mean()) for k in dgi.KINDS}}}
        print(name, a, round(bel.mean(), 4), round(fus[name].mean(), 4), flush=True)
    out['fusion_full_e2e_minus_prefc'] = ci(fus['full_e2e'] - fus['prefc_stored'])
    out['fusion_full_e2e_minus_full'] = ci(fus['full_e2e'] - fus['full'])
    (HERE / 'results/05_decision/fusion_newbelief.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k.startswith('fusion_')}))


if __name__ == '__main__':
    main()
