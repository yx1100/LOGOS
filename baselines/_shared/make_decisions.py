"""Track B (decision) results for the belief baselines CSP4SDG / Auditing v1 / GRAIL-Werewolf.

World scores -> candidate probabilities via decision_eval.belief_to_decisions (P(candidate in target
role set)) -> decision_eval.evaluate on the 2,716 evaluation points (confirmation games 0-299).
CSP4SDG and Auditing scores are recomputed for those 300 games with the tuned parameters; GRAIL
scores come from results/09_baselines/head_to_head/grail_werewolf_conf.npz.

    python -m baselines._shared.make_decisions [grail_werewolf_tuned]   # 可只重生成指定的方法
"""
import json, pathlib, sys
import numpy as np

import baselines._shared.common as common
import baselines._shared.decision_eval as de
import baselines.csp4sdg.csp4sdg_werewolf as cw
import baselines.auditing.auditing_werewolf as aw

ROOT = pathlib.Path(__file__).resolve().parents[2]
H2H = ROOT / 'results/09_baselines/head_to_head'
CSP_PARAMS = (6.0, 0.1, 0.5, 0.2)          # dev-tuned, see csp4sdg_werewolf_tune.json


def main():
    pts = de.load_points('eval'); games = de.games_conf()
    g300 = games[:300]
    assert max(p['gi'] for p in pts) < 300
    acts = common.load_acts('conf')
    aud = json.load(open(H2H / 'auditing_v1_conf_full.json'))
    runs = {
        'csp4sdg_werewolf': ('CSP4SDG-Werewolf', {'params': list(CSP_PARAMS)},
                             lambda: np.concatenate([cw.game_scores(g, acts, *CSP_PARAMS) for g in g300])),
        'auditing_v1': ('Auditing v1 public', {'version': 'v1', 'scale': aud['scale']},
                        lambda: np.concatenate([aw.game_scores(g, acts, 'v1', aud['scale']) for g in g300])),
        'grail_werewolf': ('GRAIL-Werewolf (factor-graph adaptation)', {},
                           lambda: np.load(H2H / 'grail_werewolf_conf.npz')['scores'].astype(np.float64)),
        'grail_werewolf_tuned': ('GRAIL-Werewolf (dev-tuned, 24-config grid)', {},
                                 lambda: np.load(H2H / 'grail_werewolf_conf_tuned.npz')['scores'].astype(np.float64)),
    }
    only = sys.argv[1:]
    for key, (name, extra, scores_fn) in runs.items():
        if only and key not in only:
            continue
        s = scores_fn()
        # score rows follow build_index order; the first 300 games are a prefix of the 1,100-game index
        idx_games = games if key.startswith('grail_werewolf') else g300
        res = de.evaluate(de.belief_to_decisions(s, pts, idx_games), pts, games)
        out = {'method': name, **extra, **res,
               'conversion': 'P(candidate role in target set); fixed 2026-11-04 (earlier file used the true role)'}
        fn = H2H / f'{key}_decisions.json'
        fn.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(name, round(res['hit'], 4), round(res['target_nll'], 4), {k: round(v['hit'], 3) for k, v in res['by_kind'].items()})


if __name__ == '__main__':
    main()
