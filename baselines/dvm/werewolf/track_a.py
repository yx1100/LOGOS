"""DVM Predictor as a streaming belief on FanLang-9 (Track A).

Predictions: results/09_baselines/track_a/dvm_pred_*.jsonl (batch_predict.py on Qwen3-4B-Instruct-2507,
checkpoints from baselines/_shared/belief_checkpoints.py). Smoothing and gamma are calibrated on dev games.

    python -m baselines.dvm.werewolf.track_a
"""
import argparse, glob, json, pathlib
import numpy as np

import baselines._shared.common as common
import baselines._shared.track_a as ta
from baselines.dvm.werewolf.dvm_common import labels_to_probs

ROOT = pathlib.Path(__file__).resolve().parents[3]
T = ROOT / 'results/09_baselines/track_a'


def load(pattern):
    out = {}
    for f in sorted(glob.glob(str(T / pattern))):
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            out.setdefault(int(r['gi']), {})[int(r['cut'])] = {int(k): int(v) for k, v in r['labels'].items()}
    return out


def to_probs(labels, smooth):
    return {gi: {c: labels_to_probs(l, smooth) for c, l in cs.items()} for gi, cs in labels.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='dvm', help='prediction file prefix: dvm (zero-shot) or dvmdpo (DPO adapter)')
    a = ap.parse_args()
    tag = {'dvm': 'dvm_predictor', 'dvmdpo': 'dvm_predictor_dpo_v1_nosft', 'dvmdpo2': 'dvm_predictor_dpo'}[a.prefix]
    dev_l, conf_l = load(f'{a.prefix}_pred_dev*_s*.jsonl'), load(f'{a.prefix}_pred_conf*_s*.jsonl')
    dev = common.load_games('dev'); conf = common.load_games('conf')
    n_dev = max(dev_l) + 1
    dev_sub = dev[:n_dev]
    # calibration on dev: restrict to games that have predictions
    best = None
    for smooth in (0.5, 0.65, 0.75, 0.85, 0.95):
        for gamma in (0.25, 0.5, 0.75, 1.0, 1.5):
            r = ta.rig_fast(dev_sub, to_probs(dev_l, smooth), gamma)
            if best is None or r > best[0]:
                best = (r, smooth, gamma)
    print('dev calibration (RIG, smooth, gamma):', best, 'on', n_dev, 'games')
    _, smooth, gamma = best
    n_conf = max(conf_l) + 1
    res = {}
    for lim in sorted({300, n_conf}):
        if lim > n_conf:
            continue
        games = conf[:lim]
        beliefs = to_probs({g: c for g, c in conf_l.items() if g < lim}, smooth)
        sc = ta.dense_scores(games, beliefs, gamma)
        m = common.eval_scores(sc, games)
        res[f'conf{lim}'] = m
        nll, game = common.nll_per_point(sc, games)
        np.savez_compressed(ROOT / f'results/09_baselines/head_to_head/{tag}_conf{lim}_per_point.npz', nll=nll, game=game)
        print(f'conf {lim}: RIG {m["rig_joint"]:.4f} MAP {m["map_ria"]:.4f} Brier {m["brier"]:.4f} wolfAUC {m["wolf_auc"]:.4f} vote_hit {m["vote_hit"]:.4f}')
    out = {'method': 'DVM Predictor (Qwen3-4B-Instruct-2507' + (' + DPO LoRA' if a.prefix.startswith('dvmdpo') else ' zero-shot') + ') as streaming belief', 'calibration': {'split': f'dev first {n_dev} games',
           'smooth': smooth, 'gamma': gamma, 'dev_rig': best[0]}, 'results': res,
           'note': 'queried at checkpoints (belief_checkpoints.py), carried forward' + ('; DPO on 1,200 extra-split checkpoints (chosen = true identities, rejected = zero-shot output), no PPO' if a.prefix.startswith('dvmdpo') else '; no PPO/DPO')}
    (ROOT / f'results/09_baselines/head_to_head/{tag}_track_a.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
