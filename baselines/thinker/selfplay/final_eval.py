"""Final evaluation: BC vs PPO self-play on the real-corpus decision benchmark and in the simulator.

Selection uses gate points only (raw score hit - 0.05 * NLL, the BC training criterion); eval points are
scored once for the pre-declared candidates (BC, gate-best checkpoint, last-cycle checkpoint).

Usage: python -m baselines.thinker.selfplay.final_eval --variant legacy --run legacy_main \
         --out results/09_baselines/head_to_head/thinker_ppo_legacy.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import re

import numpy as np
import torch

from baselines.thinker.selfplay.config import VARIANTS, load_cfg
from baselines.thinker.selfplay.model import new_model
from baselines.thinker.selfplay.real_eval import predict, score
from baselines.thinker.selfplay.rollout import play_batch
from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.run_thinker import apply_temp, tune_temperatures
from baselines.thinker.werewolf.thinker_common import ROLE_ID, TARGET, evaluate

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE / 'cache'


def load_models(wolf_path, good_path, cfg, variant):
    out = {}
    for fac, p in (('wolf', wolf_path), ('good', good_path)):
        m = new_model(cfg['model']['hidden'], cfg['model']['speech_hidden'], 0.0, variant['dist_mode'])
        m.load_state_dict(torch.load(p, map_location='cpu'))
        out[fac] = m.eval()
    return out


def per_point(preds, points, games, temps=None):
    hits, nlls = [], []
    for p, q in zip(points, preds):
        q = np.asarray(q, float)
        if temps:
            q = apply_temp(q, temps[p['kind']])
        cand = [int(c) for c in p['cand']]
        roles = {int(s): ROLE_ID[x] for s, x in games[p['gi']]['roles'].items()}
        mask = np.array([roles[c] in TARGET[p['kind']] for c in cand], bool)
        q = np.clip(q, 1e-12, None)
        q = q / q.sum()
        hits.append(float(mask[int(np.argmax(q))]))
        nlls.append(float(-np.log(max(q[mask].sum(), 1e-12))))
    return np.array(hits), np.array(nlls)


def boot_ci(x, gis, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(gis)
    groups = {g: np.flatnonzero(gis == g) for g in uniq}
    vals = []
    for _ in range(n):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        vals.append(x[np.concatenate([groups[g] for g in take])].mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def eval_candidate(models, gate, ev):
    """gate / ev: (arrays, points, games).  Temperatures tuned on gate only."""
    pg = predict(models, gate[0])
    pe = predict(models, ev[0])
    raw = {'gate': evaluate(pg, gate[1], gate[2]), 'eval': evaluate(pe, ev[1], ev[2])}
    temps = tune_temperatures(pg, gate[1], gate[2])
    tpg = [apply_temp(q, temps[p['kind']]['temperature']) for q, p in zip(pg, gate[1])]
    tpe = [apply_temp(q, temps[p['kind']]['temperature']) for q, p in zip(pe, ev[1])]
    tuned = {'gate': evaluate(tpg, gate[1], gate[2]), 'eval': evaluate(tpe, ev[1], ev[2])}
    return {'raw': raw, 'tuned': tuned, 'temperature': temps, 'preds_eval_tuned': tpe}


def arena(pool, cfg_r, pairs, n_games, seed0):
    """pairs: {name: (wolf_path, good_path)}.  Same seeds (hence same role assignments) for every pair."""
    res = {}
    per = 25
    for name, (wp, gp) in pairs.items():
        tasks = [{'seeds': list(range(seed0 + k * per, seed0 + (k + 1) * per)), 'wolf_path': wp, 'good_path': gp,
                  'record': (False, False), 'cfg': cfg_r} for k in range(n_games // per)]
        outs = pool.map(play_batch, tasks, chunksize=1)
        w = np.array([r['winner'] == 'wolf' for o in outs for r in o[1]], float)
        nights = np.mean([r['nights'] for o in outs for r in o[1]])
        res[name] = {'n': len(w), 'wolf_win': float(w.mean()),
                     'wolf_win_se': float(np.sqrt(w.mean() * (1 - w.mean()) / len(w))), 'nights': float(nights),
                     '_w': w}
    return res


def list_checkpoints(run):
    cks = {}
    for f in (run / 'w').glob('c*_m*_*.pt'):
        m = re.match(r'c(\d+)_m(\d+)_(wolf|good)\.pt', f.name)
        cks.setdefault((int(m.group(1)), int(m.group(2))), {})[m.group(3)] = str(f)
    return {k: v for k, v in cks.items() if len(v) == 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='legacy')
    ap.add_argument('--run', default='legacy_main')
    ap.add_argument('--out', required=True)
    ap.add_argument('--arena-games', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--pick', default=None, help='override: "cycle:member" for the gate-best candidate')
    a = ap.parse_args()
    torch.set_num_threads(12)
    cfg = load_cfg()
    variant = VARIANTS[a.variant]
    run = HERE / 'runs' / a.run
    gate_arr = dict(np.load(ROOT / 'baselines/thinker/werewolf/cache/gate_rule.npz'))
    eval_arr = dict(np.load(ROOT / 'baselines/thinker/werewolf/cache/eval_rule.npz'))
    if variant['fix_alive'] or variant['claims']:
        gate_arr = dict(np.load(CACHE / f'gate_{a.variant}.npz'))
        eval_arr = dict(np.load(CACHE / f'eval_{a.variant}.npz'))
    gp, ggames = get_points('gate')
    ep, egames = get_points('eval')
    gate, ev = (gate_arr, gp, ggames), (eval_arr, ep, egames)
    bc_paths = {f: str(CACHE / f'init_{a.variant}_{f}.pt') for f in ('wolf', 'good')}
    bc = load_models(bc_paths['wolf'], bc_paths['good'], cfg, variant)
    out = {'variant': a.variant, 'run': a.run}
    # ---- gate scan over saved checkpoints ----
    cks = list_checkpoints(run)
    scan = []
    for (cyc, mi), p in sorted(cks.items()):
        ms = load_models(p['wolf'], p['good'], cfg, variant)
        m = evaluate(predict(ms, gate_arr), gp, ggames)
        scan.append({'cycle': cyc, 'member': mi, 'gate_hit': m['hit'], 'gate_nll': m['target_nll'], 'score': score(m)})
        print('scan', scan[-1], flush=True)
    out['gate_scan'] = scan
    last_cyc = max(c for c, _ in cks)
    best = max(scan, key=lambda r: r['score']) if not a.pick else \
        next(r for r in scan if (r['cycle'], r['member']) == tuple(int(x) for x in a.pick.split(':')))
    last = max([r for r in scan if r['cycle'] == last_cyc], key=lambda r: r['score'])
    cands = {'bc': bc}
    paths = {'bc': bc_paths}
    for name, r in (('ppo_gate_best', best), ('ppo_last', last)):
        paths[name] = cks[(r['cycle'], r['member'])]
        cands[name] = load_models(paths[name]['wolf'], paths[name]['good'], cfg, variant)
        out[name + '_ckpt'] = {'cycle': r['cycle'], 'member': r['member']}
    res, hits_ev = {}, {}
    for name, ms in cands.items():
        r = eval_candidate(ms, gate, ev)
        h, n = per_point(r['preds_eval_tuned'], ev[1], ev[2])
        hits_ev[name] = (h, n)
        res[name] = {k: v for k, v in r.items() if k != 'preds_eval_tuned'}
        print(name, 'eval tuned', r['tuned']['eval']['hit'], r['tuned']['eval']['target_nll'], flush=True)
    gis = np.array([p['gi'] for p in ep])
    for name in ('ppo_gate_best', 'ppo_last', 'bc'):
        h, n = hits_ev[name]
        res[name]['eval_tuned_bootstrap'] = {'hit_ci95': boot_ci(h, gis), 'target_nll_ci95': boot_ci(n, gis)}
        if name != 'bc':
            hb, nb = hits_ev['bc']
            res[name]['eval_tuned_paired_vs_bc'] = {
                'd_hit': float((h - hb).mean()), 'd_hit_ci95': boot_ci(h - hb, gis),
                'd_target_nll': float((n - nb).mean()), 'd_target_nll_ci95': boot_ci(n - nb, gis)}
    out['real_corpus'] = res
    # ---- simulator ----
    rcfg = {'hidden': cfg['model']['hidden'], 'speech_hidden': cfg['model']['speech_hidden'],
            'dist_mode': variant['dist_mode'], 'pool': cfg['pool'], 'fix_alive': variant['fix_alive'],
            'claims': variant['claims']}
    pool = mp.get_context('spawn').Pool(a.workers)
    sim = {}
    for name in ('ppo_gate_best', 'ppo_last'):
        pp, bp = paths[name], bc_paths
        pairs = {'bc_wolf_vs_bc_good': (bp['wolf'], bp['good']),
                 'ppo_wolf_vs_bc_good': (pp['wolf'], bp['good']),
                 'bc_wolf_vs_ppo_good': (bp['wolf'], pp['good']),
                 'ppo_wolf_vs_ppo_good': (pp['wolf'], pp['good'])}
        r = arena(pool, rcfg, pairs, a.arena_games, 5000000)
        base = r['bc_wolf_vs_bc_good']['_w']
        for k, v in r.items():
            if k != 'bc_wolf_vs_bc_good':
                d = v['_w'] - base
                v['wolf_win_diff_vs_bc_bc'] = float(d.mean())
                v['wolf_win_diff_se'] = float(d.std(ddof=1) / np.sqrt(len(d)))
            v.pop('_w')
        # good side win rate for readability
        for k, v in r.items():
            v['good_win'] = 1 - v['wolf_win']
        sim[name] = r
        print(name, json.dumps(r), flush=True)
    pool.close()
    pool.join()
    out['simulator'] = sim
    # ---- training log summary ----
    logs = [json.loads(l) for l in open(run / 'log.jsonl')]
    wins = {}
    for r in logs:
        for k, v in r['win'].items():
            wins.setdefault(k, []).append((r['cycle'], v, r['n'][k]))
    curve = {}
    for k, v in wins.items():
        c = np.array([x[0] for x in v]); w = np.array([x[1] * x[2] for x in v]); n = np.array([x[2] for x in v])
        pts = []
        for lo in range(1, last_cyc + 1, 10):
            m = (c >= lo) & (c < lo + 10)
            if m.any():
                pts.append({'cycles': [lo, lo + 9], 'learner_win': float(w[m].sum() / n[m].sum()), 'n': int(n[m].sum())})
        curve[k] = pts
    gate_curve = [{'cycle': r['cycle'], **{str(m): g for m, g in r['gate'].items()}} for r in logs if 'gate' in r]
    out['training_curve'] = {'learner_win_by_window': curve, 'gate_by_eval_cycle': gate_curve,
                             'cycles': last_cyc}
    out['config'] = json.load(open(run / 'run_config.json'))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
