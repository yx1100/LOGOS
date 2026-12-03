"""Assemble the final DVM result.json from tuning/eval artefacts."""
import argparse
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from baselines.dvm.werewolf.dvm_common import ROLE_ID, TARGET, evaluate, load_games, predictor_only_preds, role_accuracy
from baselines.dvm.werewolf.train_decider import DVMDecider, build_dataset, load_cache, predict_logits, predict_rows

HERE = Path(__file__).resolve().parent


def random_preds(points, seed=0):
    out = []
    for p in points:
        import zlib
        rng = np.random.default_rng(zlib.crc32(f"{p['game_id']}|{p['kind']}|{p['seat']}|{p['cut']}|{seed}".encode()) % 2**32)
        out.append(rng.random(len(p['cand'])))
    return out


def votecount_preds(points, games):
    out = []
    for p in points:
        g = games[int(p['gi'])]
        cnt = defaultdict(int)
        for e in g['events'][:int(p['cut']) + 1]:
            if e['kind'] == 'vote':
                for v, t in e.get('pattern', {}).items():
                    t = int(t)
                    if t > 0:
                        cnt[t] += 1
        out.append(np.array([cnt[int(c)] for c in p['cand']], dtype=float) + 1e-6)
    return out


def human_preds(points):
    out = []
    for p in points:
        cand = [int(c) for c in p['cand']]
        q = np.zeros(len(cand))
        if int(p['human']) in cand:
            q[cand.index(int(p['human']))] = 1.0
        out.append(q + 1e-9)
    return out


def belief_pointer_preds(points):
    out = []
    for p in points:
        if 'belief' not in p:
            out.append(np.ones(len(p['cand'])))
            continue
        q = np.array([p['belief'][p['cand'].index(int(c))] for c in p['cand']], dtype=float)
        out.append(q + 1e-9)
    return out


def temp_nll(logits, points, games):
    from baselines.dvm.werewolf.dvm_common import TARGET, ROLE_ID
    best = (1e9, 1.0)
    for T in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 8.0]:
        nll = []
        for p, z in zip(points, logits):
            z = np.asarray(z, float) / T
            z = z - z.max()
            q = np.exp(z); q = q / q.sum()
            g = games[int(p['gi'])]
            roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
            hit_mask = np.array([roles[int(c)] in TARGET[p['kind']] for c in p['cand']], bool)
            nll.append(-math.log(max(q[hit_mask].sum(), 1e-12)))
        v = float(np.mean(nll))
        if v < best[0]:
            best = (v, T)
    return best


def bootstrap_hit(points, preds, games, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    by_game = defaultdict(list)
    for i, p in enumerate(points):
        by_game[int(p['gi'])].append(i)
    gis = sorted(by_game)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(gis, size=len(gis), replace=True)
        idx = [i for g in pick for i in by_game[g]]
        vals.append(float(np.mean([preds[i] for i in idx])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def blend_preds(qa, qb, w):
    out = []
    for a, b in zip(qa, qb):
        la = np.log(np.clip(np.asarray(a, float), 1e-12, None))
        lb = np.log(np.clip(np.asarray(b, float), 1e-12, None))
        z = (1.0 - w) * la + w * lb
        z = z - z.max()
        e = np.exp(z)
        out.append(e / e.sum())
    return out


def paired_diff_ci(points, flags_a, flags_b, n_boot=2000, seed=0):
    by = defaultdict(list)
    for i, p in enumerate(points):
        by[int(p['gi'])].append((flags_a[i], flags_b[i]))
    gis = sorted(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(gis, size=len(gis), replace=True)
        v = [x for g in pick for x in by[g]]
        vals.append(float(np.mean([a - b for a, b in v])))
    return {'delta': float(np.mean([a - b for a, b in zip(flags_a, flags_b)])),
            'ci95': [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def hit_flags(points, preds, games):
    out = []
    for p, q in zip(points, preds):
        g = games[int(p['gi'])]
        roles = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        cand = [int(c) for c in p['cand']]
        pick = cand[int(np.argmax(q))]
        out.append(bool(roles[pick] in TARGET[p['kind']]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tuning', default=str(HERE / 'tuning.json'))
    ap.add_argument('--model', default=str(HERE / 'decider.pt'))
    ap.add_argument('--gate-points', default=str(HERE / 'cache/points_gate.json'))
    ap.add_argument('--eval-points', default=str(HERE / 'cache/points_eval.json'))
    ap.add_argument('--pred-gate', default=str(HERE / 'cache/pred_gate.jsonl'))
    ap.add_argument('--pred-train', default=str(HERE / 'cache/pred_train_dev300.jsonl'))
    ap.add_argument('--pred-eval', default=str(HERE / 'cache/pred_eval.jsonl'))
    ap.add_argument('--discussor', default=str(HERE / 'discussor_samples.json'))
    ap.add_argument('--out', default=str(HERE / 'result.json'))
    args = ap.parse_args()

    tuning = json.load(open(args.tuning, encoding='utf-8'))
    cfg = tuning['best']['config']
    gate_points = json.load(open(args.gate_points, encoding='utf-8'))
    eval_points = json.load(open(args.eval_points, encoding='utf-8'))
    games = load_games('conf')
    ckpt = torch.load(args.model, map_location='cpu')
    model = DVMDecider(hidden=cfg['hidden'], dropout=cfg['dropout'], use_mlp=cfg.get('use_mlp', True))
    model.load_state_dict(ckpt['state'])

    gate_cache = load_cache(args.pred_gate)
    eval_cache = load_cache(args.pred_eval)

    result = {
        'method': 'DVM (arXiv:2501.06695) — Qwen3-4B-Instruct-2507 adaptation',
        'track': 'decision-only',
        'protocol': {
            'dataset': 'FanLang-9 9-player Werewolf',
            'train': 'dev games 0-299 (2,667 decision points)',
            'gate': 'confirmation games 300-599 (2,623 points) — model selection',
            'eval': 'confirmation games 0-299 (2,716 points) — held out',
            'paper_metrics': 'top-1 target-role hit; target NLL',
        },
        'predictor': {
            'model': 'Qwen3-4B-Instruct-2507 (local, zero-shot)',
            'gate_role_accuracy': role_accuracy(gate_points, gate_cache, games),
            'eval_role_accuracy': role_accuracy(eval_points, eval_cache, games),
            'coverage_gate': len(gate_cache),
            'coverage_eval': len(eval_cache),
            'gate_only': evaluate(predictor_only_preds(gate_points, gate_cache), gate_points, games),
            'eval_only': evaluate(predictor_only_preds(eval_points, eval_cache), eval_points, games),
            'paper_reference': {'werewolf_acc1': 0.908, 'werewolf_acc2': 0.462, 'werewolf_acc3': 0.090},
        },
        'decider': {
            'config': cfg,
            'training': 'supervised SFT proxy (human action CE or target-role listwise CE)',
            'gate': tuning['best']['gate'],
            'eval': tuning.get('eval'),
            'grid_size': len(tuning.get('grid', [])),
        },
        'baselines': {
            'random': evaluate(random_preds(eval_points), eval_points, games),
            'votecount': evaluate(votecount_preds(eval_points, games), eval_points, games),
            'human_choice': evaluate(human_preds(eval_points), eval_points, games),
            'belief_pointer': evaluate(belief_pointer_preds(eval_points), eval_points, games),
        },
        'gaps': [
            'No official DVM code was available; this is a re-implementation from the paper text.',
            'Predictor is zero-shot Qwen3-4B, not ChatGLM3-6B SFT+DPO; no DPO.',
            'Decider is trained by supervised proxy, not PPO with self-play rollouts.',
            'Decision-chain reward (DC,WR) and win-rate-constrained reward are not trained.',
            'Discussor is a Qwen generation demo only; speech is not scored by this benchmark.',
            'Track A world-level belief is not evaluated; decision-only per BENCHMARK_PROTOCOL.',
            'Training uses dev games 0-299 only (2,667 points); dev 300-599 and extra 584 were not used for Decider SFT due to shared-GPU budget.',
            'Predictor input uses compact public history (current-day speeches truncated to 240 chars); full transcripts were not used for the bulk run.',
        ],
        'compute': {'llm': 'Qwen3-4B-Instruct-2507 (local, GPU server)',
                    'predictor_contexts': {'gate': len(gate_cache), 'eval': len(eval_cache),
                                           'train': len(load_cache(args.pred_train)) if args.pred_train else 0},
                    'paid_api_calls': 0, 'paid_api_cost_cny': 0.0,
                    'decider_training': f'local CPU/MPS, {len(tuning.get("grid", []))} configs'},
    }

    grid = tuning.get('grid', [])
    def best_where(pred):
        rows = [r for r in grid if r['config'].get('predictor') is pred]
        if not rows:
            return None
        b = max(rows, key=lambda r: (r['gate']['hit'], -r['gate']['target_nll']))
        return {'config': b['config'], 'gate': b['gate']}
    result['decider']['grid_highlights'] = {'best_predictor': best_where(True),
                                            'best_no_predictor': best_where(False),
                                            'n_configs': len(grid)}

    # blend the Decider distribution with the Predictor's own target distribution.
    # The weight is selected on gate only; eval stays untouched.
    gate_rows = build_dataset(gate_points, games, gate_cache, cfg['predictor'])
    gate_dec = predict_rows(model, gate_rows)
    gate_pred = predictor_only_preds(gate_points, gate_cache)
    best_blend = None
    for w in [i / 20.0 for i in range(21)]:
        cand = blend_preds(gate_dec, gate_pred, w)
        m = evaluate(cand, gate_points, games)
        rec = {'w_predictor': w, **m}
        if best_blend is None or (m['hit'], -m['target_nll']) > (best_blend['hit'], -best_blend['target_nll']):
            best_blend = rec
    result['decider']['blend'] = {'selected_on_gate': best_blend,
                                  'grid': [i / 20.0 for i in range(21)]}

    if tuning.get('eval') is not None:
        eval_rows = build_dataset(eval_points, games, eval_cache, cfg['predictor'])
        eval_dec = predict_rows(model, eval_rows)
        eval_pred = predictor_only_preds(eval_points, eval_cache)
        w = best_blend['w_predictor']
        eval_blend = blend_preds(eval_dec, eval_pred, w)
        # temperature calibration on gate logits, applied to eval
        gate_logits = [np.log(np.clip(q, 1e-12, None)) for q in blend_preds(gate_dec, gate_pred, w)]
        T_nll, T = temp_nll(gate_logits, gate_points, games)
        eval_logits = [np.log(np.clip(q, 1e-12, None)) for q in eval_blend]
        cal_preds = []
        for z in eval_logits:
            z = np.asarray(z, float) / T
            z = z - z.max()
            q = np.exp(z)
            cal_preds.append(q / q.sum())
        cal = evaluate(cal_preds, eval_points, games)
        flags = hit_flags(eval_points, cal_preds, games)
        cal['hit_ci95'] = bootstrap_hit(eval_points, flags, games)
        result['decider']['temperature'] = {'T': T, 'gate_nll_at_T': T_nll}
        result['decider']['eval_blended'] = evaluate(eval_blend, eval_points, games)
        result['decider']['eval_final'] = cal
        final_flags = hit_flags(eval_points, cal_preds, games)
        base_flags = {
            'random': hit_flags(eval_points, random_preds(eval_points), games),
            'votecount': hit_flags(eval_points, votecount_preds(eval_points, games), games),
            'human': hit_flags(eval_points, human_preds(eval_points), games),
            'belief_pointer': hit_flags(eval_points, belief_pointer_preds(eval_points), games),
            'predictor_only': hit_flags(eval_points, predictor_only_preds(eval_points, eval_cache), games),
        }
        # optional no-Predictor ablation checkpoint
        nopred_path = HERE / 'cache/decider_nopred.pt'
        if nopred_path.exists():
            ck2 = torch.load(nopred_path, map_location='cpu')
            m2 = DVMDecider(hidden=ck2['config']['hidden'], dropout=ck2['config']['dropout'],
                            use_mlp=ck2['config'].get('use_mlp', True))
            m2.load_state_dict(ck2['state'])
            rows2 = build_dataset(eval_points, games, {}, False)
            preds2 = predict_rows(m2, rows2)
            base_flags['no_predictor'] = hit_flags(eval_points, preds2, games)
            result['decider']['no_predictor_ablation'] = evaluate(preds2, eval_points, games)
        result['paired_diffs'] = {k: paired_diff_ci(eval_points, final_flags, v) for k, v in base_flags.items()}
        result['baselines']['note'] = ('random/votecount/human_choice/belief_pointer are reference policies; '
                                       'their target_nll is clipped at 1e-12 for deterministic distributions, '
                                       'so compare hit primarily.')

    if Path(args.discussor).exists():
        result['discussor'] = {'samples': json.load(open(args.discussor, encoding='utf-8')),
                               'scored': False}
    result['git_rev'] = subprocess.run(['git', '-C', str(HERE.parents[2]), 'rev-parse', '--short', 'HEAD'],
                                       capture_output=True, text=True).stdout.strip()
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: (v.get('hit') if isinstance(v, dict) and 'hit' in v else None)
                      for k, v in result.items() if isinstance(v, dict)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
