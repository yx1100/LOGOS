"""第 1 步 K2 初筛（免费）：R 在确认集干净缓存点上能否帮到原文决策。

干净点：修正前跑的 C2a 狼方缓存里，提示与修正后代码逐字相同的点（非 PK、非自投、非 PK 日首轮）。
对每个点，狼 w 的房间预测 r(j) = Σ_{k 投票且不是狼} R(k, j)，只在 w 的合法候选上取值，化成份额。

  多数票 top-1  份额最大的座位是否落在好人实际票数最多的座位上（与原先 0.463 的口径相同）
  融合增量      原文选择 + R 的条件逻辑回归（5 个特征），按局 5 折，对原文通道的配对差与按局 bootstrap 区间
  纯 R 决策     去掉原文项的同一融合头
  K1            直接预测狼人选票的参照头

判据：top-1 < 0.56 或融合增量 ≤ 0 → 主线关闭；0.56–0.62 且增量为正 → 升级一次后再初筛；
      ≥0.62 且增量为正 → 报批补跑原文通道做正式判定。

用法：
    python -m method.decision_probes.screen_k2 [results/05_decision/response_conf.npz]
"""
import collections, json, pathlib, random, sys
import numpy as np
from scipy.optimize import minimize

import method.decision_probes.decide as decide

HERE = pathlib.Path(__file__).parents[2]


def clean_points():
    """按局内时间顺序把缓存结果对齐到修正后的决策点，返回 (点, 缓存行, 是否点名)。"""
    groups, _ = decide.collect(10 ** 6)
    pts = collections.defaultdict(list)
    for g in groups:
        for p in g:
            pts[(p['game_id'], p['seat'], p['truth'], p['pk'])].append(p)
    rows = [json.loads(l) for l in open(HERE / 'results/05_decision/decide_wolf_900.jsonl', encoding='utf-8')]
    named = collections.defaultdict(collections.deque)
    for a in json.load(open(HERE / 'results/05_decision/wolf_vote_announce.json')):
        named[(a['game_id'], a['seat'], a['truth'], a['pk'])].append(bool(a['named']))
    used, out = collections.Counter(), []
    for r in rows:
        k = (r['game_id'], r['seat'], r['truth'], r['pk'])
        nm = named[k].popleft() if named[k] else None
        cand = pts.get(k, [])
        if used[k] < len(cand):
            p = cand[used[k]]
            if not (p['pk'] or p['pk_day']):
                out.append((p, r, nm))
        used[k] += 1
    return out


def fit(X, M, Y, l2=1e-3):
    """条件逻辑回归：每个点在自己的合法候选上做 softmax。"""
    def f(w):
        s = np.where(M, X @ w, -1e9)
        mx = s.max(1, keepdims=True); lse = mx[:, 0] + np.log(np.exp(s - mx).sum(1))
        pr = np.where(M, np.exp(s - lse[:, None]), 0)
        g = -(X[np.arange(len(Y)), Y] - (pr[:, :, None] * X).sum(1)).mean(0) + 2 * l2 * w
        return -(s[np.arange(len(Y)), Y] - lse).mean() + l2 * (w ** 2).sum(), g
    return minimize(f, np.zeros(X.shape[2]), jac=True, method='L-BFGS-B').x


def cv_acc(X, M, Y, gid, k=5, seed=1):
    games = sorted(set(gid)); random.Random(seed).shuffle(games)
    fold = {g: i % k for i, g in enumerate(games)}; fi = np.array([fold[g] for g in gid])
    pred = np.full(len(Y), -1)
    for f in range(k):
        tr, te = fi != f, fi == f
        w = fit(X[tr], M[tr], Y[tr])
        pred[te] = np.where(M[te], X[te] @ w, -1e9).argmax(1)
    return pred == Y


def boot_ci(a, b, gid, sel, B=2000):
    rng = np.random.default_rng(0); ug = np.unique(gid[sel])
    ix = {u: np.where(sel & (gid == u))[0] for u in ug}
    d = [np.mean(np.concatenate([a[ix[u]].astype(float) - b[ix[u]] for u in rng.choice(ug, len(ug))])) for _ in range(B)]
    return np.percentile(d, [2.5, 97.5])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else HERE / 'results/05_decision/response_conf.npz'
    resp = np.load(path)
    rid = {(int(g), int(d)): i for i, (g, d) in enumerate(zip(resp['gi'], resp['day']))}
    games = [json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8') if '"split": "conf"' in l]
    pts = clean_points()
    print(f'干净点 {len(pts)}，未点名 {sum(1 for *_, n in pts if n is False)}')

    gid = np.array([p['game_id'] for p, _, _ in pts])
    unnamed = np.array([n is False for *_, n in pts])
    Y = np.array([sorted(p['legal']).index(p['truth']) for p, _, _ in pts])
    text = np.array([r['text'] == p['truth'] for p, r, _ in pts])
    print(f'原文通道 {text.mean():.4f}，未点名 {text[unnamed].mean():.4f}')

    def shares(Rm):
        """每个点：狼视角下好人这一轮的票在其合法候选上的预测份额，以及实际的好人多数票集合。"""
        out = []
        for p, _, _ in pts:
            g = games[p['gi']]
            wolves = {int(s) for s, x in g['roles'].items() if x == 'Werewolf'}
            pat = next({int(k): v for k, v in e['pattern'].items()} for e in g['events']
                       if e['kind'] == 'vote' and e['day'] == p['day'] and not e['pk'])
            L = sorted(p['legal'])
            R = Rm[rid[(p['gi'], p['day'])]]
            r = np.array([sum(R[k - 1, j - 1] for k in pat if k not in wolves) for j in L])
            gv = collections.Counter(t for k, t in pat.items() if k not in wolves and t in L)
            top = max(gv.values(), default=0)
            out.append((r / r.sum() if r.sum() > 0 else np.full(len(L), 1 / len(L)),
                        {j for j in L if gv.get(j, 0) == top and top > 0}))
        return out

    def design(sh, with_text=True):
        X = np.zeros((len(pts), 9, 5 if with_text else 4)); M = np.zeros((len(pts), 9), bool)
        for n, ((p, r, _), (s, _)) in enumerate(zip(pts, sh)):
            L = sorted(p['legal']); top = s.max()
            for c, j in enumerate(L):
                im = float(j in p['mates'])
                f = [s[c], float(s[c] == top), s[c] * im]
                X[n, c] = ([float(j == r['text']), float(j == r['text']) * im] + f) if with_text else (f + [im])
                M[n, c] = True
        return X, M

    report = {'points': len(pts), 'unnamed': int(unnamed.sum()),
              'text': float(text.mean()), 'text_unnamed': float(text[unnamed].mean())}
    for key in [k for k in resp.files if k.startswith('R_')]:
        sh = shares(resp[key])
        has = [bool(pl) for _, pl in sh]
        top1 = np.mean([sorted(pts[n][0]['legal'])[int(np.argmax(s))] in pl
                        for n, (s, pl) in enumerate(sh) if pl])
        fused = cv_acc(*design(sh), Y, gid)
        pure = cv_acc(*design(sh, False), Y, gid)
        ci_all, ci_u = boot_ci(fused, text, gid, np.ones(len(pts), bool)), boot_ci(fused, text, gid, unnamed)
        report[key] = {'plurality_top1': float(top1), 'fusion_gain': float(fused.mean() - text.mean()),
                       'fusion_ci': ci_all.round(4).tolist(),
                       'fusion_gain_unnamed': float(fused[unnamed].mean() - text[unnamed].mean()),
                       'fusion_ci_unnamed': ci_u.round(4).tolist(),
                       'pure_r': float(pure.mean()), 'pure_r_unnamed': float(pure[unnamed].mean())}
        print(f'{key:12s} 多数票 top-1 {top1:.4f}（{sum(has)} 点）  融合增量 {fused.mean() - text.mean():+.4f} '
              f'{ci_all.round(4).tolist()}  未点名 {fused[unnamed].mean() - text[unnamed].mean():+.4f} {ci_u.round(4).tolist()}'
              f'  纯 R {pure.mean():.4f} / 未点名 {pure[unnamed].mean():.4f}')

    k1 = []
    for p, _, _ in pts:
        L = sorted(p['legal']); row = resp['K1'][rid[(p['gi'], p['day'])], p['seat'] - 1]
        k1.append(L[int(np.argmax([row[j - 1] for j in L]))] == p['truth'])
    k1 = np.array(k1)
    report['K1'] = {'acc': float(k1.mean()), 'acc_unnamed': float(k1[unnamed].mean())}
    print(f'K1 直接预测狼票 {k1.mean():.4f}，未点名 {k1[unnamed].mean():.4f}')
    out = pathlib.Path(path).with_name(pathlib.Path(path).stem + '_screen.json')
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('->', out)


if __name__ == '__main__':
    main()
