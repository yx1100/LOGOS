"""Assemble baselines/auditing/xgame/result.json from result_raw.json."""
import json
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
import baselines.auditing.xgame.run_cv as rc  # noqa: E402

D = ('avalon', 'avalonlogs', 'mafia')
METRICS = ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc',
           'game_map_acc', 'final_map_acc')


def compact(m):
    return {k: float(m[k]) for k in METRICS}


def ablation(dataset, data, parsed, chosen_by_fold):
    """Variants: per-seat belief only / + world rule / + soft rule / full."""
    cache = rc.Cache(dataset, data, parsed)
    folds = [list(range(i, len(data), 5)) for i in range(5)]
    variants = {'per_seat_belief_only': {'rule': 0.0, 'quest': 0.0, 'night': 0.0},
                'plus_world_rule': {'rule': None, 'quest': 0.0, 'night': 0.0},
                'plus_soft_rule': {'rule': 0.0, 'quest': None, 'night': None},
                'full': {'rule': None, 'quest': None, 'night': None}}
    out = {}
    for name, override in variants.items():
        posts = {}
        for fi, test in enumerate(folds):
            cfg = dict(chosen_by_fold[fi])
            for k, v in override.items():
                if v is not None:
                    cfg[k] = v
            S = cache.group(cfg['scale'], cfg['native'])
            for i in test:
                posts[i] = torch.tensor(rc.posterior_from_scores(cache.scores(i, cfg, S)))
        m = xgame.evaluate(lambda d: posts[d['i']], data, len(data[0]['g']['role_set']))
        out[name] = compact(m)
    return out


def main():
    raw = json.load(open(HERE / 'result_raw.json', encoding='utf-8'))
    all_out = {}
    for dataset in D:
        t0 = time.time()
        r = raw[dataset]
        games, data, parsed = rc.load(dataset)
        chosen_by_fold = {f['fold']: f['config'] for f in r['folds']}
        abl = ablation(dataset, data, parsed, chosen_by_fold)
        # per-fold table
        folds = []
        for f in r['folds']:
            folds.append({'fold': f['fold'], 'test_games': f['test_games'],
                          'config': f['config'], 'inner_rig': f['inner_rig'],
                          'metrics': {k: float(f[k]) for k in METRICS}})
        out = {
            'n_games': r['n_games'], 'n_points': r['n_points'], 'n_worlds': r['n_worlds'],
            'n_folds': len(r['folds']),
            'role_set': r['role_set'], 'quota': r['quota'],
            'primary': compact(r['oof']),
            'primary_oof': compact(r['oof']),
            'fold_mean': {k: float(r['mean'][k]) for k in METRICS},
            'fold_std': {k: float(r['std'][k]) for k in METRICS},
            'folds': folds,
            'baselines': {k: compact(v) for k, v in r['baselines'].items()},
            'paired_bootstrap_vs_csp_strict': r['diff_vs_csp'],
            'seat_view_private': r['seat_view'],
            'ablation': abl,
            'elapsed_sec': r.get('elapsed_sec'),
        }
        all_out[dataset] = out
        print(dataset, 'done', round(time.time() - t0, 1), 's', flush=True)

    # existing FanLang-9 Auditing artefacts (not rerun here)
    fan = {}
    try:
        v1 = json.load(open(ROOT / 'results/09_baselines/head_to_head/auditing_v1_conf_full.json'))
        v2 = json.load(open(ROOT / 'results/09_baselines/head_to_head/auditing_v2_conf_full.json'))
        sv = json.load(open(ROOT / 'results/09_baselines/head_to_head/auditing_v2_seatview.json'))
        dec = json.load(open(ROOT / 'results/09_baselines/head_to_head/auditing_v1_decisions.json'))
        fan = {'dataset': 'FanLang-9 confirmation 1,100 (existing artifact, not rerun)',
               'v1_public': {'n_points': v1['n_points'], 'rig_joint': v1['rig_joint'],
                             'brier': v1['brier'], 'marg_acc': v1['marg_acc'],
                             'map_ria': v1['map_ria'], 'vote_hit': v1['vote_hit']},
               'v2_public': {'n_points': v2['n_points'], 'rig_joint': v2['rig_joint'],
                             'brier': v2['brier'], 'marg_acc': v2['marg_acc'],
                             'map_ria': v2['map_ria'], 'vote_hit': v2['vote_hit']},
               'v2_seatview': {'n_seat_views': sv['n_seat_views'], 'rig_seat': sv['rig_seat'],
                               'nll_seat': sv['nll_seat']},
               'v1_decisions': {'n': dec['n'], 'hit': dec['hit'], 'target_nll': dec['target_nll']}}
    except Exception as e:  # pragma: no cover
        fan = {'error': str(e)}

    summary = {}
    for ds, r in all_out.items():
        summary[ds] = {
            'n_games': r['n_games'], 'n_points': r['n_points'],
            'rig': r['primary_oof']['rig'],
            'round_marginal_acc': r['primary_oof']['round_marginal_acc'],
            'round_map_acc': r['primary_oof']['round_map_acc'],
            'final_map_acc': r['primary_oof']['final_map_acc'],
            'rig_csp_strict': r['baselines']['csp_strict']['rig'],
            'seat_view_rig': r['seat_view_private']['rig_seat'],
        }
    result = {
        'method': 'Auditing (arXiv:2607.10814) — native-role rule-belief adapter',
        'paper': 'Auditing Belief-Conditioned LLM Agents (arXiv:2607.10814)',
        'official_code': 'baselines/auditing/official/agent_policy (Werewolf-only platform)',
        'track': 'A (streaming world-level belief) + seat-view private diagnostic',
        'status': 'PAPER PROXY — not an official Auditing result on these datasets',
        'paper_proxy': {
            'is_proxy': True,
            'why': ('The official Auditing code implements a 9-player Werewolf belief '
                    'updater (5 roles: werewolf/seer/witch/hunter/villager) and has no '
                    'Avalon/Mafia/AvalonLogs adapter.  The datasets here have native role '
                    'sets (Avalon 5 roles, Mafia 2 roles) and different public events.'),
            'faithful_parts': [
                'v1 additive belief kernel: per-seat role probabilities, clamp(p+delta), renormalise',
                'v2 factorized kernel implemented in code: log-odds update with credibility^lambda',
                'first-claim-only rule, unique-claim counter rules, claim->role/evil deltas',
                'public-event deltas for night deaths and claim-context votes',
                'per-seat marginal -> legal-world score by product of marginals (same mean-field conversion as baselines/auditing/auditing_werewolf.py)',
            ],
            'proxy_parts': [
                'Native-role mapping of Werewolf rule vocabulary (seer->Merlin, witch/hunter->Percival, villager->Servant/bystander, werewolf->evil/mafia) is author-defined, not in the paper',
                'Avalon party-vote and quest rules are native adapter extensions; the paper has no quest/party-vote rule table',
                'AvalonLogs has no speech acts, so all claim rules are inactive there',
                'World-level xgame rule factor (off = ln(5)*rule_counts) and soft quest/night likelihood are benchmark adapter additions; they are not part of the official Auditing belief layer',
                'Private seat view uses oracle private facts (own role; Merlin evil list; Percival {Merlin,Morgana} pair; evil teammates; mafia teammates), not noisy observations',
            ],
            'not_implemented': [
                'full closed-loop Auditing multi-agent platform / LLM agents / prompt policies',
                'official Werewolf v1/v2 weight calibration for native Avalon/Mafia roles (no such weights exist upstream)',
                'witch/hunter/seer private check events (do not exist in these datasets)',
            ],
            'paid_api': False,
            'compute': 'CPU only (NumPy); no LLM inference in the reported results',
        },
        'protocol': {
            'data': 'data/xgame_{avalon,mafia,avalonlogs}.jsonl, prepared by xgame.prepare',
            'folds': '5-fold by game index: folds = [range(i, n_games, 5) for i in range(5)]',
            'selection': ('all hyperparameters selected on the four training folds only; '
                          'inner 4-fold splits (3 seeds for Avalon/Mafia, 1 for AvalonLogs); '
                          'test fold never used for selection'),
            'metrics': ('xgame.evaluate: RIG = 1 - NLL_world/ln(n_worlds) over all release '
                        'points; round marginal/MAP at the last release point of each round; '
                        'final MAP at the last release point'),
            'public_vs_private': ('public posterior is the primary result; seat_view_private '
                                  'conditions each observer on its private information and is '
                                  'reported separately (not comparable to public RIG)'),
        },
        'summary': summary,
        'headline': ('Native-role rule belief is a paper proxy: official Auditing has no '
                     'Avalon/Mafia adapter.  Public 5-fold OOF RIG is above CSP-strict on '
                     'Avalon and AvalonLogs, and ties CSP-strict on Mafia; all differences '
                     'and proxy caveats are in NOTES.md.'),
        'datasets': all_out,
        'fanlang9_reference': fan,
    }
    path = HERE / 'result.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('wrote', path)


if __name__ == '__main__':
    main()
