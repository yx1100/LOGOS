"""Five-fold cross-validated Auditing native-role rule belief on xgame.

Protocol
--------
* Outer folds: ``folds = [range(i, n_games, 5) for i in range(5)]`` -- exactly
  the split used by ``method/belief/xgame.py`` / ``grail_xgame.py``.
* Every hyperparameter is selected on the four training folds only, by an
  inner 4-fold split of those games (3 seeds for Avalon/Mafia, 1 for
  AvalonLogs).  The test fold never takes part in selection.
* Metrics are produced by ``xgame.evaluate`` on the out-of-fold posteriors.
* Public belief is the primary result.  A seat-view (private-information)
  evaluation is reported separately: each observer's belief is conditioned on
  own role, Merlin's evil knowledge / Percival's {Merlin,Morgana} pair / evil
  teammates (Avalon, AvalonLogs) or mafia teammates (Mafia).

No paid API is used; this is a pure NumPy rule engine on CPU.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'baselines'))
sys.path.insert(0, str(HERE))

import method.belief.xgame as xgame  # noqa: E402
import baselines.auditing.xgame.auditing_rules as ar  # noqa: E402

DATASETS = ('avalon', 'avalonlogs', 'mafia')


def load(dataset):
    games = [json.loads(l) for l in open(ROOT / f'data/xgame_{dataset}.jsonl', encoding='utf-8')]
    data = xgame.prepare(games, dataset, use_acts=dataset in ('avalon', 'mafia'))
    parsed = xgame.parsed_acts(dataset) if dataset in ('avalon', 'mafia') else {}
    return games, data, parsed


class Cache:
    """Per-game score components for one (scale, native_scale) group."""

    def __init__(self, dataset, data, parsed):
        self.dataset = dataset
        self.data = data
        self.parsed = parsed
        self.n = len(data)
        # fixed components
        self.off = [np.asarray(ar._np(d['off']), dtype=np.float32) for d in data]
        self.quest = {}
        if dataset != 'mafia':
            for q in (0.6, 0.75, 0.9):
                self.quest[q] = [ar.quest_loglik(d, q) for d in data]
        self.night = ([ar.night_loglik(d) for d in data] if dataset == 'mafia'
                      else [np.zeros((len(d['U']), len(d['W'])), np.float32) for d in data])
        self.true = [int(d['t']) for d in data]
        self.nw = [len(d['W']) for d in data]
        self._groups = {}

    def group(self, scale, native, flags=()):
        key = (float(scale), float(native), tuple(flags))
        if key in self._groups:
            return self._groups[key]
        S = []
        for d in self.data:
            b = ar.belief_series(d['g'], self.dataset,
                                 self.parsed.get(d['g']['game_id'], {}),
                                 'v1', scale, native, **dict(flags))
            logb = np.log(np.clip(b, 1e-12, None)).astype(np.float32)
            W = np.asarray(ar._np(d['W']))
            T, n, R = logb.shape
            s = np.zeros((T, len(W)), dtype=np.float32)
            for j in range(n):
                s += logb[:, j, :][:, W[:, j]]
            S.append(s)
        self._groups[key] = S
        return S

    def scores(self, i, cfg, S):
        s = cfg['alpha'] * S[i]
        if cfg['rule']:
            s = s + cfg['rule'] * self.off[i]
        if cfg.get('quest'):
            s = s + cfg['quest'] * self.quest[cfg.get('q', 0.7)][i]
        if cfg.get('night'):
            s = s + cfg['night'] * self.night[i]
        return s

    def rig_indices(self, cfg, S, idx):
        tot = 0.0
        npts = 0
        for i in idx:
            s = self.scores(i, cfg, S)
            m = s.max(1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(s - m).sum(1))
            nll = lse - s[np.arange(len(s)), self.true[i]]
            rig = 1.0 - nll / math.log(self.nw[i])
            tot += float(rig.sum())
            npts += len(rig)
        return tot / max(npts, 1)


def inner_splits(train_idx, seeds):
    out = []
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(len(train_idx))
        order = [train_idx[p] for p in perm]
        for k in range(4):
            out.append(order[k::4])
    return out


def select(dataset, cache, train_idx, log):
    """Staged coordinate search on the training folds only."""
    seeds = [0, 1, 2] if dataset != 'avalonlogs' else [0]
    splits = inner_splits(train_idx, seeds)

    def score_cfg(cfg, S):
        return float(np.mean([cache.rig_indices(cfg, S, v) for v in splits]))

    # ---- stage 1: base belief temperature / rule strength ----
    if dataset == 'avalon':
        base_grid = [dict(scale=s, native=v, alpha=a, rule=0.0, quest=0.0, night=0.0)
                     for s in (1.0, 1.5) for v in (0.1, 0.3, 0.5) for a in (0.5, 0.8, 1.0)]
    elif dataset == 'avalonlogs':
        base_grid = [dict(scale=1.0, native=v, alpha=a, rule=1.0, quest=0.0, night=0.0)
                     for v in (0.1, 0.2, 0.3, 0.5, 1.0) for a in (0.5, 0.75, 1.0)]
    else:
        base_grid = [dict(scale=s, native=1.0, alpha=a, rule=0.0, quest=0.0, night=0.0)
                     for s in (0.5, 1.0, 1.5) for a in (0.5, 0.8, 1.0)]
    best = None
    groups = {}
    for cfg in base_grid:
        key = (cfg['scale'], cfg['native'])
        S = cache.group(*key)
        r = score_cfg(cfg, S)
        if best is None or r > best[1]:
            best = (cfg, r)
    base = dict(best[0])
    log.append(f'  stage1 {best[1]:+.4f} {base}')

    # ---- stage 2: rule / quest / night weights ----
    if dataset == 'avalon':
        grid2 = [dict(base, rule=0.0, quest=q, q=qq)
                 for q in (0.0, 0.05, 0.1, 0.2)
                 for qq in (0.6, 0.75, 0.9)]
    elif dataset == 'avalonlogs':
        grid2 = [dict(base, rule=r, quest=q, q=qq)
                 for r in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0) for q in (0.0, 0.01)
                 for qq in (0.6, 0.9)]
    else:
        grid2 = [dict(base, rule=0.0, night=nw)
                 for nw in (0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0)]
    S = cache.group(base['scale'], base['native'])
    best2 = None
    for cfg in grid2:
        r = score_cfg(cfg, S)
        if best2 is None or r > best2[1]:
            best2 = (cfg, r)
    cfg = dict(best2[0])
    log.append(f'  stage2 {best2[1]:+.4f} {cfg}')

    # ---- stage 3: re-tune base around the chosen rule weights ----
    grid3 = []
    for s in ((1.0, 1.5) if dataset == 'avalon' else (1.0,)):
        for v in ((0.1, 0.3, 0.5) if dataset == 'avalon' else
                  ((0.1, 0.2, 0.3, 0.5, 1.0) if dataset == 'avalonlogs' else (1.0,))):
            for a in (0.5, 0.8, 1.0):
                grid3.append(dict(cfg, scale=s, native=v, alpha=a))
    best3 = None
    for c in grid3:
        S2 = cache.group(c['scale'], c['native'])
        r = score_cfg(c, S2)
        if best3 is None or r > best3[1]:
            best3 = (c, r)
    log.append(f'  stage3 {best3[1]:+.4f} {best3[0]}')
    return best3[0], best3[1]


def posterior_from_scores(s):
    s = s - s.max(1, keepdims=True)
    p = np.exp(s)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


def seat_view(cache, dataset, cfg, S):
    """Seat-view NLL/RIG with hard private information (public score + masks)."""
    role_sets = [d['g']['role_set'] for d in cache.data]
    nlls, rigs, own_p, world_ok = [], [], [], []
    NEG = -1e9
    for i, d in enumerate(cache.data):
        W = np.asarray(ar._np(d['W']))
        g = d['g']
        role_set = g['role_set']
        ridx = {r: k for k, r in enumerate(role_set)}
        truth = np.array([ridx[g['roles'][str(s)]] for s in range(1, g['n'] + 1)])
        evil_ids = [ridx[r] for r in ar.EVIL[dataset] if r in ridx]
        score = cache.scores(i, cfg, S)
        final_t = len(score) - 1
        true_world = d['t']
        for o in range(g['n']):
            mask = W[:, o] == truth[o]
            role_o = role_set[truth[o]]
            if dataset in ('avalon', 'avalonlogs'):
                if role_o == 'merlin':
                    for e in range(g['n']):
                        if e != o and truth[e] in [ridx[x] for x in ar.EVIL[dataset]]:
                            mask &= np.isin(W[:, e], evil_ids)
                elif role_o == 'percival':
                    merlin_seat = int(np.where(truth == ridx['merlin'])[0][0])
                    morgana_seat = int(np.where(truth == ridx['morgana'])[0][0])
                    ms, gs = merlin_seat, morgana_seat
                    ok = (((W[:, ms] == ridx['merlin']) & (W[:, gs] == ridx['morgana'])) |
                          ((W[:, ms] == ridx['morgana']) & (W[:, gs] == ridx['merlin'])))
                    mask &= ok
                elif role_o in ('morgana', 'assassin', 'minion'):
                    for e in range(g['n']):
                        if e != o and truth[e] in [ridx[x] for x in ar.EVIL[dataset]]:
                            mask &= np.isin(W[:, e], evil_ids)
            elif dataset == 'mafia':
                if role_o == 'mafia':
                    for e in range(g['n']):
                        if e != o and truth[e] == ridx['mafia']:
                            mask &= W[:, e] == ridx['mafia']
            ss = score + np.where(mask[None, :], 0.0, NEG)
            mx = ss.max(1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(ss - mx).sum(1))
            nll = lse - ss[:, true_world]
            nlls.extend(nll.tolist())
            rigs.extend((1.0 - nll / math.log(len(W))).tolist())
            # own-role marginal at the final point
            p = posterior_from_scores(ss[final_t:final_t + 1])[0]
            own_p.append(float(p @ (W[:, o] == truth[o]).astype(np.float32)))
            world_ok.append(float(np.argmax(ss[final_t]) == true_world))
    out = {
        'n_seat_views': len(nlls),
        'nll_seat': float(np.mean(nlls)),
        'rig_seat': float(np.mean(rigs)),
        'final_own_role_prob': float(np.mean(own_p)),
        'final_map_world_acc_seat': float(np.mean(world_ok)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='+', choices=DATASETS)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    all_res = {}
    for dataset in a.datasets:
        t0 = time.time()
        games, data, parsed = load(dataset)
        R = len(games[0]['role_set'])
        cache = Cache(dataset, data, parsed)
        folds = [list(range(i, len(data), 5)) for i in range(5)]
        posts = {}
        fold_metrics, chosen = [], []
        log = [f'=== {dataset}: {len(data)} games, {sum(len(d["U"]) for d in data)} points ===']
        for fi, test_idx in enumerate(folds):
            train_idx = [i for i in range(len(data)) if i not in set(test_idx)]
            cfg, inner_rig = select(dataset, cache, train_idx, log)
            S = cache.group(cfg['scale'], cfg['native'])
            tp = {}
            for i in test_idx:
                tp[i] = torch.tensor(posterior_from_scores(cache.scores(i, cfg, S)))
            m = xgame.evaluate(lambda d: tp[d['i']], [data[i] for i in test_idx], R)
            fold_metrics.append(m)
            chosen.append({'fold': fi, 'test_games': [data[i]['g']['game_id'] for i in test_idx],
                           'config': cfg, 'inner_rig': float(inner_rig),
                           'rig': m['rig'], 'round_marginal_acc': m['round_marginal_acc'],
                           'round_map_acc': m['round_map_acc'],
                           'game_marginal_acc': m['game_marginal_acc'],
                           'game_map_acc': m['game_map_acc'],
                           'final_map_acc': m['final_map_acc']})
            posts.update(tp)
            log.append(f' fold {fi}: RIG {m["rig"]:+.4f} cfg {cfg}')
        m_all = xgame.evaluate(lambda d: posts[d['i']], data, R)
        # baselines on the same points
        uni = {i: torch.full((len(data[i]['U']), len(data[i]['W'])), 1.0 / len(data[i]['W']))
               for i in range(len(data))}
        m_uni = xgame.evaluate(lambda d: uni[d['i']], data, R)
        csp = {i: xgame.csp_post(data[i], dataset, {}) for i in range(len(data))}
        m_csp = xgame.evaluate(lambda d: csp[d['i']], data, R)
        csp_parse = {i: xgame.csp_post(data[i], dataset,
                                       parsed.get(data[i]['g']['game_id'], {}))
                     for i in range(len(data))}
        m_csp_parse = xgame.evaluate(lambda d: csp_parse[d['i']], data, R)
        # seat view: one group build per fold, then its test games
        seat_nll, seat_rig, seat_own, seat_map = [], [], [], []
        for fi, test_idx in enumerate(folds):
            cfg_i = chosen[fi]['config']
            S = cache.group(cfg_i['scale'], cfg_i['native'])
            for i in test_idx:
                sub = seat_view_single(cache, dataset, cfg_i, S, i)
                seat_nll.extend(sub['nll']); seat_rig.extend(sub['rig'])
                seat_own.append(sub['own']); seat_map.append(sub['world'])
        seat = {'n_seat_views': len(seat_nll), 'nll_seat': float(np.mean(seat_nll)),
                'rig_seat': float(np.mean(seat_rig)),
                'final_own_role_prob': float(np.mean(seat_own)),
                'final_map_world_acc_seat': float(np.mean(seat_map))}
        res = {
            'dataset': dataset,
            'n_games': len(games),
            'n_points': int(sum(len(d['U']) for d in data)),
            'n_worlds': sorted(set(len(d['W']) for d in data)),
            'role_set': games[0]['role_set'],
            'quota': games[0]['quota'],
            'folds': chosen,
            'mean': {k: float(np.mean([f[k] for f in fold_metrics])) for k in
                     ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc',
                      'game_map_acc', 'final_map_acc')},
            'std': {k: float(np.std([f[k] for f in fold_metrics])) for k in
                    ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc',
                     'game_map_acc', 'final_map_acc')},
            'oof': m_all,
            'baselines': {'uniform': m_uni, 'csp_strict': m_csp,
                          'csp_same_parse': m_csp_parse},
            'seat_view': seat,
            'elapsed_sec': round(time.time() - t0, 1),
        }
        # paired bootstrap for rig/marg/map on OOF per-game lists
        res['diff_vs_csp'] = {'rig': xgame.boot(m_all['per_game'], m_csp['per_game'])['rig'],
                              'marg': xgame.boot(m_all['per_game'], m_csp['per_game'])['marg'],
                              'map': xgame.boot(m_all['per_game'], m_csp['per_game'])['map']}
        all_res[dataset] = res
        print('\n'.join(log), flush=True)
        print(f'{dataset}: OOF RIG {m_all["rig"]:+.4f} (fold mean {res["mean"]["rig"]:+.4f} '
              f'± {res["std"]["rig"]:.4f}); MAP {m_all["round_map_acc"]:.3f}; '
              f'final {m_all["final_map_acc"]:.3f}; seat RIG {seat["rig_seat"]:+.4f}', flush=True)
    out = pathlib.Path(a.out) if a.out else HERE / 'result_raw.json'
    out.write_text(json.dumps(all_res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('saved', out)


def seat_view_single(cache, dataset, cfg, S, i):
    d = cache.data[i]
    W = np.asarray(ar._np(d['W']))
    g = d['g']
    role_set = g['role_set']
    ridx = {r: k for k, r in enumerate(role_set)}
    truth = np.array([ridx[g['roles'][str(s)]] for s in range(1, g['n'] + 1)])
    evil_ids = [ridx[r] for r in ar.EVIL[dataset] if r in ridx]
    score = cache.scores(i, cfg, S)
    final_t = len(score) - 1
    true_world = d['t']
    NEG = -1e9
    nlls, rigs, own, world = [], [], [], []
    for o in range(g['n']):
        mask = W[:, o] == truth[o]
        role_o = role_set[truth[o]]
        if dataset in ('avalon', 'avalonlogs'):
            if role_o == 'merlin':
                for e in range(g['n']):
                    if e != o and truth[e] in [ridx[x] for x in ar.EVIL[dataset]]:
                        mask &= np.isin(W[:, e], evil_ids)
            elif role_o == 'percival':
                merlin_seat = int(np.where(truth == ridx['merlin'])[0][0])
                morgana_seat = int(np.where(truth == ridx['morgana'])[0][0])
                ms, gs = merlin_seat, morgana_seat
                ok = (((W[:, ms] == ridx['merlin']) & (W[:, gs] == ridx['morgana'])) |
                      ((W[:, ms] == ridx['morgana']) & (W[:, gs] == ridx['merlin'])))
                mask &= ok
            elif role_o in ('morgana', 'assassin', 'minion'):
                for e in range(g['n']):
                    if e != o and truth[e] in [ridx[x] for x in ar.EVIL[dataset]]:
                        mask &= np.isin(W[:, e], evil_ids)
        elif dataset == 'mafia':
            if role_o == 'mafia':
                for e in range(g['n']):
                    if e != o and truth[e] == ridx['mafia']:
                        mask &= W[:, e] == ridx['mafia']
        ss = score + np.where(mask[None, :], 0.0, NEG)
        mx = ss.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(ss - mx).sum(1))
        nll = lse - ss[:, true_world]
        nlls.extend(nll.tolist())
        rigs.extend((1.0 - nll / math.log(len(W))).tolist())
        p = posterior_from_scores(ss[final_t:final_t + 1])[0]
        own.append(float(p @ (W[:, o] == truth[o]).astype(np.float32)))
        world.append(float(np.argmax(ss[final_t]) == true_world))
    return {'nll': nlls, 'rig': rigs, 'own': float(np.mean(own)), 'world': float(np.mean(world))}


if __name__ == '__main__':
    main()
