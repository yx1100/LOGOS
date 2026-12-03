"""Track A evaluation of a trained DVM Predictor (hard labels, optionally token-probability readout).

Same protocol as track_a.py: the model is queried at the checkpoints of belief_checkpoints.py, the latest
checkpoint's belief is carried forward, smoothing and gamma are calibrated on dev games only, and conf
games are evaluated once. Grids come from design.json (dvm_predictor_rl.track_a_grid).

    python -m baselines.dvm.werewolf.track_a_rl --prefix dvmppo --tag dvm_predictor_ppo --label "..."
    python -m baselines.dvm.werewolf.track_a_rl --prefix dvm --tag dvm_predictor_zero_ext     # zero-shot, same grid
    --soft <npz prefix>   use token-probability readouts: results/09_baselines/track_a/{soft}_dev.npz / _conf.npz
"""
import argparse, glob, json, pathlib
import numpy as np

import baselines._shared.common as common
import baselines._shared.track_a as ta
from baselines.dvm.werewolf.dvm_common import labels_to_probs, parse_predictor_labels, ROLE_ID
from baselines.dvm.werewolf.diagnose_dpo import stats

ROOT = pathlib.Path(__file__).resolve().parents[3]
T = ROOT / 'results/09_baselines/track_a'
H = ROOT / 'results/09_baselines/head_to_head'


def load_raw(pattern):
    out = {}
    for f in sorted(glob.glob(str(T / pattern))):
        for line in open(f, encoding='utf-8'):
            r = json.loads(line); out[(int(r['gi']), int(r['cut']))] = r['raw']
    return out


def load_soft(prefix, split):
    z = np.load(T / f'{prefix}_{split}.npz')
    return {(int(k[0]), int(k[1])): p for k, p in zip(z['keys'], z['probs'])}


def beliefs_hard(raw, smooth, limit=None):
    b = {}
    for (gi, c), t in raw.items():
        if limit is None or gi < limit:
            b.setdefault(gi, {})[c] = labels_to_probs(parse_predictor_labels(t), smooth)
    return b


def beliefs_soft(soft, mix, limit=None):
    b = {}
    for (gi, c), p in soft.items():
        if limit is None or gi < limit:
            b.setdefault(gi, {})[c] = ((1 - mix) * p + mix / 5.0).astype(np.float32)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--label', default='')
    ap.add_argument('--soft', default=None)
    ap.add_argument('--dev-pattern', default=None); ap.add_argument('--conf-pattern', default=None)
    a = ap.parse_args()
    grid = json.load(open(ROOT / 'design.json', encoding='utf-8'))['dvm_predictor_rl']['track_a_grid']
    dev, conf = common.load_games('dev'), common.load_games('conf')
    if a.soft:
        dev_x, conf_x = load_soft(a.soft, 'dev'), load_soft(a.soft, 'conf')
        make = beliefs_soft; knobs = (0.0, 0.05, 0.15, 0.3)
    else:
        dev_x = load_raw(a.dev_pattern or f'{a.prefix}_pred_dev*_s*.jsonl'); conf_x = load_raw(a.conf_pattern or f'{a.prefix}_pred_conf*_s*.jsonl')
        make = beliefs_hard; knobs = tuple(grid['smooth'])
    n_dev = min(max(g for g, _ in dev_x) + 1, grid['dev_games']); dev_sub = dev[:n_dev]
    best = None; surface = {}
    for kn in knobs:
        for ga in grid['gamma']:
            r = ta.rig_fast(dev_sub, make(dev_x, kn, n_dev), ga); surface[f'{kn}/{ga}'] = r
            if best is None or r > best[0]:
                best = (r, kn, ga)
    print('dev calibration (RIG, smooth|mix, gamma):', best, 'games', n_dev, flush=True)
    _, kn, ga = best
    n_conf = max(g for g, _ in conf_x) + 1
    res = {}
    for lim in sorted({300, n_conf}):
        if lim > n_conf: continue
        games = conf[:lim]
        sc = ta.dense_scores(games, make(conf_x, kn, lim), ga)
        m = common.eval_scores(sc, games)
        keys = sorted(k for k in conf_x if k[0] < lim)
        if not a.soft:
            s = stats({k: conf_x[k] for k in keys}, keys, conf)
            m.update({k: s[k] for k in ('seat_acc', 'mean_pred_wolves', 'recall_Werewolf', 'precision_Werewolf', 'quota_violation_rate', 'parsed_9_lines')})
        res[f'conf{lim}'] = m
        nll, game = common.nll_per_point(sc, games)
        np.savez_compressed(H / f'{a.tag}_conf{lim}_per_point.npz', nll=nll, game=game)
        print(f'conf {lim}: RIG {m["rig_joint"]:.4f} MAP {m["map_ria"]:.4f} Brier {m["brier"]:.4f} wolfAUC {m["wolf_auc"]:.4f} vote_hit {m["vote_hit"]:.4f}', flush=True)
        del sc
    out = {'method': a.label or a.tag, 'readout': 'token-probability' if a.soft else 'hard labels',
           'calibration': {'split': f'dev first {n_dev} games', 'smooth_or_mix': kn, 'gamma': ga, 'dev_rig': best[0]},
           'dev_surface': surface, 'results': res}
    (H / f'{a.tag}_track_a.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
