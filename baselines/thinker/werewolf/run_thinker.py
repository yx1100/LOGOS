"""Evaluate a trained Thinker on the decision benchmark and write result.json.

Usage:
  python run_thinker.py --listener rule --prefix thinker --out result_rule.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.thinker_common import KIND_ID, ROLE_CN, ROLE_ID, evaluate
from baselines.thinker.werewolf.thinker_model import Thinker
from baselines.thinker.werewolf.train_thinker import CacheDataset, load_arrays

HERE = pathlib.Path(__file__).resolve().parent
KIND_WOLF = KIND_ID['kill']


def load_model(prefix, faction, cfg):
    model = Thinker(hidden=cfg['hidden'], speech_hidden=cfg.get('speech_hidden', cfg['hidden']),
                    dropout=cfg.get('dropout', 0.1))
    state = torch.load(HERE / f'{prefix}_{faction}.pt', map_location='cpu')
    model.load_state_dict(state)
    return model.eval()


def infer(model, arrays, idx_list, batch=128):
    out_scores, out_id = [], []
    with torch.no_grad():
        for start in range(0, len(idx_list), batch):
            ids = idx_list[start:start + batch]
            items = [CacheDataset(arrays, [j])[0] for j in ids]
            t = {k: torch.stack([x[k] for x in items]) for k in items[0]}
            scores, logits = model(t['speech'], t['mask'], t['state'], t['gfeat'], t['cand_mask'],
                                    t['stats'], torch.nn.functional.one_hot(t['kind'], 5).float(),
                                    t['target_mask'], t['actor'])
            probs = torch.softmax(scores, -1).cpu().numpy()
            idp = torch.softmax(logits, -1).cpu().numpy()
            for row, j in zip(probs, ids):
                cand = np.flatnonzero(arrays['cand_mask'][j])
                out_scores.append(row[cand] / row[cand].sum())
            out_id.append(idp)
    return out_scores, np.concatenate(out_id, 0)


def apply_temp(p, T):
    q = np.asarray(p, dtype=np.float64)
    q = np.clip(q, 1e-12, None) ** (1.0 / T)
    return q / q.sum()


def tune_temperatures(preds, points, games):
    grid = [0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    out = {}
    for kind in sorted({p['kind'] for p in points}):
        idx = [i for i, p in enumerate(points) if p['kind'] == kind]
        best = None
        for T in grid:
            m = evaluate([apply_temp(preds[i], T) for i in idx], [points[i] for i in idx], games)
            if best is None or m['target_nll'] < best[0]:
                best = (m['target_nll'], T)
        out[kind] = {'temperature': best[1], 'gate_target_nll': best[0], 'n': len(idx)}
    return out


def eval_split(arrays, points, games, prefix, cfg):
    n = len(points)
    kind = arrays['kind_id']
    preds = [None] * n
    id_preds = np.zeros((n, 9, 5), dtype=np.float32)
    for faction, mask in (('wolf', kind == KIND_WOLF), ('good', kind != KIND_WOLF)):
        idx = np.flatnonzero(mask).tolist()
        model = load_model(prefix, faction, cfg[faction])
        sc, idp = infer(model, arrays, idx)
        for j, p in zip(idx, sc):
            preds[j] = p
        id_preds[idx] = idp
    metrics_raw = evaluate(preds, points, games)
    metrics = metrics_raw
    # identity-head accuracy (auxiliary head; not used by the action decision)
    roles = arrays['roles']
    pred_roles = id_preds.argmax(-1)
    ident = {'acc': float((pred_roles == roles).mean())}
    per = {}
    for r, name in enumerate(ROLE_CN):
        m = roles == r
        if m.sum():
            per[name] = {'n': int(m.sum()), 'acc': float((pred_roles[m] == roles[m]).mean())}
    ident['by_role'] = per
    return metrics, metrics_raw, ident, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--listener', default='rule')
    ap.add_argument('--prefix', default='thinker')
    ap.add_argument('--out', default='result_rule.json')
    ap.add_argument('--report', default=None)
    ap.add_argument('--tune-temp', action='store_true', default=True)
    ap.add_argument('--no-tune-temp', dest='tune_temp', action='store_false')
    a = ap.parse_args()
    arrays = load_arrays(a.listener)
    report_path = HERE / (a.report or f'{a.prefix}_train_report.json')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    cfg = report['best_configs']
    out = {'method': 'Thinker (arXiv:2402.02330) - minimal faithful adaptation',
           'track': 'decision-only (Track B)', 'listener': a.listener,
           'model': 'Qwen3-4B-Instruct-2507 for Listener; MLP Thinker trained by BC',
           'train_points': int(len(arrays['dev']['label']) + len(arrays['extra']['label']))}
    preds_by_split = {}
    for split in ('gate', 'eval'):
        points, games = get_points(split)
        metrics, metrics_raw, ident, preds = eval_split(arrays[split], points, games, a.prefix, cfg)
        preds_by_split[split] = (preds, points, games)
        out[split] = metrics
        out[f'{split}_raw'] = metrics_raw
        out[f'{split}_identity'] = ident
        print(split, json.dumps(metrics, ensure_ascii=False), flush=True)
    if a.tune_temp:
        temps = tune_temperatures(preds_by_split['gate'][0], preds_by_split['gate'][1], preds_by_split['gate'][2])
        out['temperature'] = temps
        tuned = {}
        for split in ('gate', 'eval'):
            preds, points, games = preds_by_split[split]
            tp = [apply_temp(pr, temps[pt['kind']]['temperature']) for pr, pt in zip(preds, points)]
            tuned[split] = evaluate(tp, points, games)
            out[split] = tuned[split]
            print(split + '_tuned', json.dumps(tuned[split], ensure_ascii=False), flush=True)
    out['config'] = cfg
    (HERE / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', HERE / a.out, flush=True)


if __name__ == '__main__':
    main()
