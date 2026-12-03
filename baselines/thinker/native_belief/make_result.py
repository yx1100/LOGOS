"""Merge per-dataset runs into result.json and attach baselines / paired bootstrap."""
from __future__ import annotations

import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import baselines.thinker.native_belief.data as data  # noqa: E402
import method.belief.xgame as xgame  # noqa: E402
from baselines.thinker.native_belief.add_baselines import fold_eval  # noqa: E402


def _per_game(metrics_folds):
    out = {'rig_sum_n': [], 'marg': [], 'map': []}
    for f in metrics_folds:
        pg = f['metrics']['per_game'] if 'metrics' in f else f['per_game']
        out['rig_sum_n'] += pg['rig_sum_n']
        out['marg'] += pg['marg']
        out['map'] += pg['map']
    return out


def main():
    res = {
        'method': 'Thinker native-role belief adapter (proxy reimplementation)',
        'paper': 'Thinker: arXiv:2402.02330',
        'track': 'A (streaming belief, world-level scores)',
        'protocol': ('5-fold cross-validation by game (i % 5); within each outer training '
                     'fold a 4-fold inner split selects the MLP config and calibrates the '
                     'identity-head weight / rule-factor weight by RIG; every model is trained '
                     'for a fixed 60 epochs; 3 seeds are averaged.'),
        'world_score': ('score_t(w) = shrink * sum_j log p_theta(role_j=w_j | history_t) '
                        '+ rule_weight * off_csp_t(w) + quest_weight * quest_loglik_t(w)'),
        'datasets': {},
        'qwen_role_prediction': {
            'status': 'audit only; not used in the main result',
            'model': 'Qwen/Qwen3-4B-Instruct-2507 (local, Qwen/Qwen3-4B-Instruct-2507)',
            'audit_file': 'qwen_role_audit.jsonl',
            'audit_games': 6,
            'avalon_seat_acc': 0.1111,
            'mafia_seat_acc': 0.5556,
            'mafia_majority_baseline': 0.8061,
            'conclusion': ('Zero-shot Qwen is not a usable role predictor here: Avalon 1-2 of 6 seats '
                           'correct (below the 0.222 quota-prior expectation) and Mafia below the '
                           'all-bystander majority baseline. The Thinker identity head is used instead.'),
            'note': 'No paid API was called.',
        },
        'gaps': [
            'Official Thinker repository has only demo data / rule engine / LLM HTTP helpers; there is no training script, no checkpoint and no 260K speech-feature annotations. This is a paper-structure reimplementation, not an official reproduction.',
            'The Listener input is the cached English speech-act parse in data/acts_raw_{avalon,mafia}.jsonl (previously generated with DeepSeek-Flash). It is not the fine-tuned ChatGLM-6B Listener of the paper; the 19 attribute x 5 polarity schema is approximated by claims/accusations/defences/votes.',
            'Only the identity head is trained. The action head, speech-instruction head, BC, PPO, population training and fictitious self-play are not implemented because the xgame benchmark evaluates belief only.',
            'World scores are the product of per-seat marginals plus public rule factors, not a joint CRF; the rule factor is the same information available to the CSP-strict baseline.',
            'Avalon has 20 games and Mafia 44 games; inner 4-fold selection is noisy. The calibration grid is conservative by design (see run_cv.py).',
            'Qwen zero-shot role prediction is weak (see qwen_role_prediction), so it is not used.',
        ],
    }
    for ds in ('avalon', 'mafia'):
        p = HERE / f'result_{ds}.json'
        if not p.exists():
            continue
        ds_res = json.load(open(p, encoding='utf-8'))['datasets'][ds]
        ds_res['world_scores_file'] = f'world_scores_{ds}.npz'
        ds_res['world_scores_format'] = ('npz with game_ids (N,), posts (N object arrays of float32 [T, Wn]), '
                                         'rounds (N object arrays), truth (N int world indices); '
                                         'rows are release points in xgame.prepare order.')
        res['datasets'][ds] = ds_res
        games, D = data.build_dataset(ds)
        R = len(games[0]['role_set'])
        folds = data.fold_indices(len(D), 5)
        base = {
            'uniform': fold_eval(lambda d: torch.full((len(d['X_state']), len(d['W'])), 1.0 / len(d['W'])), D, folds, R),
            'csp_strict': fold_eval(lambda d: torch.softmax(d['off'], -1), D, folds, R),
        }
        ds_res['baselines'] = base
        ours_pg = _per_game(ds_res['folds'])
        csp_pg = _per_game(base['csp_strict']['folds'])
        uniform_pg = _per_game(base['uniform']['folds'])
        ds_res['paired_bootstrap'] = {
            'ours_minus_csp_strict': xgame.boot(ours_pg, csp_pg),
            'ours_minus_uniform': xgame.boot(ours_pg, uniform_pg),
            'note': '2,000 game-level paired bootstrap draws; RIG pooled by release points, marginal/MAP averaged by game.',
        }
        ref_path = ROOT / f'results/08_cross_game/xgame_{ds}.json'
        if ref_path.exists():
            ref = json.load(open(ref_path, encoding='utf-8'))
            if 'factor_graph_noacts' in ref:
                ds_res['baselines']['factor_graph_noacts_reference'] = {
                    'note': f'from results/08_cross_game/xgame_{ds}.json (3-seed 5-fold xgame factor graph)',
                    'all': ref['factor_graph_noacts']['all'],
                    'truthful': ref['factor_graph_noacts'].get('truthful'),
                }
    (HERE / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('wrote', HERE / 'result.json')


if __name__ == '__main__':
    main()
