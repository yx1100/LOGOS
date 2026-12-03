"""Assemble the final result.json for the MaKTO native-role belief adapter."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / 'method/belief/xgame.py').exists()), None)
sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame
xgame.DEV = 'cpu'

KEYS = ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')


def load(name):
    return json.load(open(HERE / name, encoding='utf-8'))


def slim(m, keys=KEYS):
    return {k: float(m[k]) for k in keys}


def fold_std(d):
    out = {}
    for k in KEYS:
        vals = [float(f[k]) for f in d['folds']]
        out[k] = float(np.std(vals, ddof=1))
    return out


def boot(a, b):
    try:
        return xgame.boot(a, b)
    except Exception as e:
        return {'error': str(e)}


def main():
    av = load('result_avalon.json')
    ma = load('result_mafia.json')
    av_re = load('proto_avalon_roundend_ra.json')
    ma_re = load('proto_mafia_roundend.json')
    av_q = load('proto_avalon_qwenonly.json')
    ma_q = load('proto_mafia_qwenonly.json')
    av_h = load('proto_avalon_hybrid2.json')
    xg_av = json.load(open(ROOT / 'results/08_cross_game/xgame_avalon.json', encoding='utf-8'))
    xg_ma = json.load(open(ROOT / 'results/08_cross_game/xgame_mafia.json', encoding='utf-8'))

    def dataset_block(d, hybrid=None):
        out = {
            'n_games': d['n_games'], 'n_folds': 5,
            'primary': slim(d['makto_belief']),
            'primary_fold_mean': slim(d['fold_mean']),
            'primary_fold_std': fold_std(d),
            'params_per_fold': d['params'],
            'baselines': {'uniform': slim(d['uniform']), 'csp_strict': slim(d['csp_strict'])},
            'bootstrap_primary_minus_csp_strict': boot(d['makto_belief']['per_game'], d['csp_strict']['per_game']),
            'bootstrap_primary_minus_uniform': boot(d['makto_belief']['per_game'], d['uniform']['per_game']),
            'ablations': {
                'round_end_checkpoints': slim(load('proto_avalon_roundend_ra.json')['makto_belief']) if d is av else slim(ma_re['makto_belief']),
                'qwen_only_no_rule': slim(av_q['makto_belief']) if d is av else slim(ma_q['makto_belief']),
            },
            'world_scores_file': d.get('world_scores_file'),
        }
        if hybrid is not None:
            out['extended_factor_head'] = slim(hybrid['hybrid'])
            out['extended_factor_head_fold_mean'] = slim(hybrid['fold_mean'])
            out['extended_factor_head_params'] = hybrid['params']
        return out

    # factor graph baseline numbers copied from the repository results
    fg = {}
    if xg_av:
        fg['avalon'] = slim(xg_av['factor_graph_noacts']['all'])
    if xg_ma:
        fg['mafia'] = slim(xg_ma['factor_graph_noacts']['all'])

    res = {
        'method': 'MaKTO-Native (state-reconstruction + belief head)',
        'official_method': 'MaKTO-Werewolf (arXiv:2501.14225) / MARBO state reconstruction',
        'status': 'proxy - not an official MaKTO checkpoint reproduction',
        'date': '2026-10-30',
        'protocol': {
            'data': 'data/xgame_avalon.jsonl (20 games, 6 players) and data/xgame_mafia.jsonl (44 games, 5-12 players)',
            'native_role_sets': {
                'avalon': ['merlin', 'percival', 'servant', 'morgana', 'assassin'],
                'mafia': ['mafia', 'bystander'],
            },
            'worlds': 'all legal role permutations per game (Avalon 360; Mafia C(n, k_mafia))',
            'folds': '5-fold cross-fitting by game index (folds = data[i::5]), calibration fitted on 4 training folds',
            'metrics': 'RIG = 1 - NLL_world / ln(n_worlds); round marginal/MAP at the last release point of each round; final MAP at the last release point',
            'implementation': 'reuses xgame.prepare / xgame.evaluate unchanged',
        },
        'model': {
            'name': 'Qwen/Qwen3-4B-Instruct-2507',
            'path': os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'),
            'inference': 'local bf16 transformers, single RTX 3090, no paid API',
            'role_probes': {
                'avalon': {'phase_checkpoints': 198, 'binary_probes': 1188, 'seats_per_checkpoint': 6},
                'mafia': {'phase_checkpoints': 363, 'binary_probes': 3521, 'seats_per_checkpoint': 'n (5-12)'},
                'total_binary_probes': 4709,
            },
            'checkpoint_schedule': 'Avalon: every party_vote and quest event; Mafia: every exile and night_victim event. Between checkpoints the latest belief is propagated causally; rule factors are recomputed at every release point.',
        },
        'datasets': {
            'avalon': dataset_block(av, av_h),
            'mafia': dataset_block(ma),
        },
        'baselines_from_repo': {'factor_graph_noacts': fg},
        'proxy_assumptions': [
            'MaKTO official code is a 9-player Werewolf text policy with no released Avalon/Mafia checkpoint and no native-role belief head. We adapt its v3 prompt structure and MARBO state-reconstruction schema to the native role sets; this is a proxy, not a reproduction of the paper.',
            'Backbone is the local Qwen3-4B-Instruct-2507 base model, not MaKTO\'s Qwen2.5-14B SFT + multi-agent KTO model. No MaKTO fine-tuning or KTO training is used.',
            'State reconstruction is performed from an impartial observer perspective using public events only, not from each player\'s private perspective as in MARBO. This matches the Track A public-belief target but is a deviation from the official agent.',
            'The Avalon belief head only resolves evil-team membership (Morgana or Assassin) and treats all legal assignments of Morgana/Assassin within the evil pair and Merlin/Percival/Servant within the good seats as equally likely. It does not reliably distinguish the four good roles; world scores are still over the native 5-role role set.',
            'Mafia has only two native roles, so the binary probe covers the full role set.',
            'The belief head output is a per-seat probability of evil, converted to independent Bernoulli log-odds over legal worlds; this mean-field product is projected onto the legal world set, not a true joint posterior.',
            'Qwen is queried only at phase checkpoints, not at every release point; between checkpoints the previous belief is propagated and the rule factor is updated from every public event. This is the "only when needed" efficiency choice.',
            'Hyperparameters (early/late Qwen weight; rule weight fixed at ln W_A = ln 5 for the primary variant) are selected on the training folds only; test folds are never used for tuning.',
        ],
        'limitations': [
            'Avalon Qwen evil-pair exact accuracy is near chance in rounds 1-2 and only 30-42% in rounds 3-4; most of the RIG gain comes from the rule-constrained factor model, not from role prediction.',
            'Mafia Qwen role prediction is at chance level on this corpus (Qwen-only RIG -0.0008; top-2 mafia recall ~0.22 vs 0.21 chance). The primary Mafia result is essentially the CSP-strict rule posterior plus a small Qwen correction.',
            'No official MaKTO checkpoint exists for Avalon/Mafia native roles; the adapter cannot be reported as the official MaKTO score.',
            'The Avalon data has only 20 games and Mafia 44 games; fold-level estimates have wide uncertainty (see fold std).',
            'The extended factor-head variant uses the repository\'s xgame factor graph as an additional public-event belief model; it is reported separately and is not part of the pure MaKTO adapter.',
        ],
        'files': {
            'belief_prompts.py': 'MaKTO/MARBO-style state-reconstruction prompt builder for native roles',
            'score_checkpoints.py': 'local Qwen binary role-probe scorer (checkpoints x seats)',
            'eval_belief.py': 'world-score construction, per-fold calibration and xgame.evaluate',
            'eval_hybrid.py': 'extended factor-head variant',
            'make_result.py': 'assembles this result.json',
            'verify_world.py': 'recomputes RIG from the exported world-score files',
            'result_avalon.json': 'Avalon primary metrics + folds',
            'result_mafia.json': 'Mafia primary metrics + folds',
            'result_avalon.world.npz': 'per-release-point world probabilities, Avalon',
            'result_mafia.world.npz': 'per-release-point world probabilities, Mafia',
            'scores_avalon_phase.npz': 'raw Qwen binary probes, Avalon phase checkpoints',
            'scores_mafia_phase.npz': 'raw Qwen binary probes, Mafia phase checkpoints',
            'NOTES.md': 'method notes, proxy assumptions and reproduction commands',
        },
    }
    (HERE / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(res['datasets'], ensure_ascii=False, indent=1)[:3000])


if __name__ == '__main__':
    main()
