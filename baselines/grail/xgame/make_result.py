"""Assemble the machine-readable GRAIL-style cross-game result bundle."""
import json, pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def slim(dataset_result):
    """Keep the complete metric records but drop duplicated per-game arrays from folds."""
    out = dict(dataset_result)
    if out.get('dataset') == 'mafia':
        # Mafia quota is per-game, not a single global quota.
        out['quota'] = 'per game: 1-2 mafia + bystanders; quotas (mafia, bystander): ' \
                       '2+8 x25, 2+7 x8, 2+9 x3, 2+5 x3, 2+6 x2, 2+10 x2, 1+4 x1'
        out['legal_worlds'] = 'C(n, k_mafia) per game: 5-66 worlds'
    out['folds'] = [{k: v for k, v in f.items() if k != 'per_game'} for f in out['folds']]
    out['baselines'] = {'mean': out['baselines']['mean'],
                        'folds': {name: [{k: v for k, v in f.items() if k != 'per_game'}
                                         for f in evs]
                                  for name, evs in out['baselines']['folds'].items()}}
    return out


def main():
    mafia = load('result_mafia.json')
    logs = load('result_avalonlogs.json')
    fixed455 = load('result_avalonlogs_455.json')
    bundle = {
        'method': 'GRAIL-style factor-graph belief adapter (proxy reimplementation)',
        'paper': 'Bayesian Social Deduction with Graph-Informed Language Models (GRAIL), arXiv:2506.17788',
        'official_code': 'baselines/grail/official (inspected; original Avalon agent, no Mafia/AvalonLogs-role checkpoint)',
        'status': 'proxy — GRAIL-style factor graph, not official GRAIL agent/checkpoint',
        'grail_style_proxy': True,
        'track': 'A (streaming world-level belief)',
        'date': '2026-10-30',
        'datasets': {
            'mafia': slim(mafia),
            'avalonlogs': slim(logs),
        },
        'avalonlogs_455_test_single_split': {
            'protocol': fixed455['protocol'],
            'split': fixed455['result']['split'],
            'mean': {k: fixed455['result'][k] for k in
                     ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')},
            'baselines': {name: {k: v for k, v in m.items() if k != 'per_game'}
                          for name, m in fixed455['baselines'].items()},
        },
        'bug_fix': {
            'file': 'baselines/grail/grail_xgame.py',
            'dataset_that_crashed': 'mafia',
            'error': 'ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size 10 and the array at index 2 has size 9',
            'root_cause': "d['U'] has shape (T_i, n_i, du); Mafia n_i is 5..12, so np.concatenate([d['U'] for d in train]) fails on the seat axis. The same applies to the per-seat label arrays.",
            'fix': "Flatten seats before pooling: d['U'].reshape(-1, du), labels .reshape(-1), and compute mean/std over axis 0. World scoring already uses each game's own W/Mu/Mp, so any n is supported.",
            'patch': 'baselines/grail/xgame/PATCH_baselines_grail_xgame.diff',
            'minimal_fix_copy': 'baselines/grail/xgame/grail_xgame_legacy_minfix.py',
            'verification': "Legacy file raises ValueError on `mafia` before the fix; the minimal-fix copy runs all 5 folds without error (RIG -0.2864, which is why the main adapter adds calibration/regularisation).",
        },
        'paper_proxy': {
            'what_is_faithful': [
                'one categorical role variable per player',
                'one local neural factor per role variable over public history',
                'multiplication of local factors and normalisation over the quota-legal worlds',
                'an explicit public constraint factor (Avalon failed-quest evil membership; Mafia night victim is bystander)',
            ],
            'what_is_proxy_or_missing': [
                'GRAIL original is a 6-player Avalon agent with binary good/evil variables and an ego-centric categorical embedding of (team, votes, outcome); this adapter uses native role sets and generic seat/pair feature MLPs.',
                'No official GRAIL checkpoint is used; the adapter is trained from scratch on each dataset.',
                'No LLM chat prior: AvalonLogs has no speech; Mafia speech is represented only by the existing public speech-act parse.',
                'No policy/action module: belief-only evaluation; GRAIL Decider/heuristic policy is out of scope.',
                'The official GRAIL code has no Mafia/AvalonLogs-role pipeline; this is a new cross-game mapping.',
            ],
            'metric_warning': "AvalonLogs role-level RIG uses all 360 five-role worlds. The existing paper-based GRAIL camp reproduction in results/09_baselines/grail/grail_avalonlogs.json uses 15 evil pairs and reports camp RIG 0.0606; the two numbers are not on the same label space and must not be compared directly.",
        },
        'protocol': {
            'folds': '5 folds by game index, folds = [range(i, N, 5) for i in range(5)]; no game appears in two test folds',
            'avalonlogs_test_sizes': logs['test_sizes'],
            'mafia_test_sizes': mafia['test_sizes'],
            'inner_validation': 'within each outer training fold, 15% of training games (seeded) for early stopping and calibration; outer test fold untouched',
            'seeds': '3 seeds (0/1/2) per fold, world posteriors averaged',
            'metrics': 'xgame.evaluate: RIG = 1 - NLL_world / ln(number of legal worlds) over all release points; round marginal/MAP at the last release point of each round; final MAP at the last release point',
            'no_paid_api': True,
            'compute': 'CPU only (PyTorch MLP); no GPU and no LLM calls',
        },
        'headline': {
            'mafia': {k: mafia['mean'][k] for k in ('rig', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')},
            'avalonlogs': {k: logs['mean'][k] for k in ('rig', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')},
            'avalonlogs_455_single_split': {k: fixed455['result'][k] for k in ('rig', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')},
            'mafia_vs_csp_strict_rig': mafia['diff_vs_csp_strict']['csp_strict']['rig'],
            'avalonlogs_vs_csp_strict_rig': logs['diff_vs_csp_strict']['csp_strict']['rig'],
        },
        'artifacts': {
            'adapter': 'baselines/grail/xgame/grail_xgame.py',
            'mafia_result': 'baselines/grail/xgame/result_mafia.json',
            'avalonlogs_result': 'baselines/grail/xgame/result_avalonlogs.json',
            'run_log': 'baselines/grail/xgame/run_avalonlogs.log',
            'avalonlogs_455_result': 'baselines/grail/xgame/result_avalonlogs_455.json',
        },
    }
    out = HERE / 'result.json'
    out.write_text(json.dumps(bundle, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    print('wrote', out, out.stat().st_size, 'bytes')
    print(json.dumps(bundle['headline'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
