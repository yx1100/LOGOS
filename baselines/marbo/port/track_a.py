"""MARBO-style state reconstruction as a streaming belief on FanLang-9 (Track A).

Predictions come from baselines/marbo/port/werewolf_state_recon.py (results/09_baselines/track_a/marbo_pred_*.jsonl).
Seats the model leaves as Unknown get a flat row. Smoothing and gamma are calibrated on dev games only.

    python -m baselines.marbo.port.track_a
"""
import glob, json, pathlib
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
            out.setdefault(int(r['gi']), {})[int(r['cut'])] = {int(k): int(v) for k, v in r['labels'].items() if v is not None}
    return out


def to_probs(labels, smooth):
    return {gi: {c: labels_to_probs(l, smooth) for c, l in cs.items()} for gi, cs in labels.items()}


def main():
    dev_l, conf_l = load('marbo_pred_dev*_s*.jsonl'), load('marbo_pred_conf*_s*.jsonl')
    dev = common.load_games('dev'); conf = common.load_games('conf')
    dev_games = sorted(dev_l)
    best = None
    for smooth in (0.5, 0.65, 0.75, 0.85, 0.95):
        for gamma in (0.25, 0.5, 0.75, 1.0, 1.5):
            r = ta.rig_fast(dev[:max(dev_games) + 1], to_probs(dev_l, smooth), gamma)
            if best is None or r > best[0]:
                best = (r, smooth, gamma)
    print('dev calibration (RIG, smooth, gamma):', best, 'on', len(dev_games), 'games')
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
        np.savez_compressed(ROOT / f'results/09_baselines/head_to_head/marbo_recon_conf{lim}_per_point.npz', nll=nll, game=game)
        print(f'conf {lim}: RIG {m["rig_joint"]:.4f} MAP {m["map_ria"]:.4f} Brier {m["brier"]:.4f} wolfAUC {m["wolf_auc"]:.4f} vote_hit {m["vote_hit"]:.4f}')
    out = {'method': 'MARBO state reconstruction (Qwen3-4B-Instruct-2507 zero-shot, observer role, notes carried forward)',
           'calibration': {'split': f'dev, {len(dev_games)} games', 'smooth': smooth, 'gamma': gamma, 'dev_rig': best[0]},
           'results': res, 'note': 'no SFT/KTO; official prompt; checkpoints from belief_checkpoints.py'}
    (ROOT / 'results/09_baselines/head_to_head/marbo_recon_track_a.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
