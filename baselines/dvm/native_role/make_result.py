"""Assemble result.json for the DVM native-role belief adapter."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    return json.load(open(HERE / name, encoding='utf-8'))


def metrics_block(ev):
    keep = ['rig', 'round_marginal_acc', 'round_map_acc', 'final_map_acc']
    return {k: float(ev['overall_oof'][k]) for k in keep}


def fold_mean(ev):
    keep = ['rig', 'round_marginal_acc', 'round_map_acc', 'final_map_acc']
    return {k: float(ev['fold_mean'][k]) for k in keep}


def fold_table(ev):
    keep = ['fold', 'T', 'w_rule', 'rig', 'round_marginal_acc', 'round_map_acc', 'final_map_acc']
    return [{k: (float(x[k]) if isinstance(x[k], float) else x[k]) for k in keep} for x in ev['folds']]


summary = load('summary.json')
role_avalon = load('role_accuracy_avalon.json')
role_mafia = load('role_accuracy_mafia.json')
avalon_pure = load('eval_avalon_pure_T1.json')
mafia_pure = load('eval_mafia_pure.json')
avalon_rule = load('eval_avalon_evil_T1_wtuned.json')
mafia_rule = load('eval_mafia_structural_product.json')

result = {
    'method': 'DVM (arXiv:2501.06695) — Predictor role-prediction belief adapter',
    'track': 'A streaming belief (native-role Avalon 6-player, Mafia 7-12 player)',
    'official_code': False,
    'paper': 'DVM: Towards Controllable LLM Agents in Social Deduction Games (arXiv:2501.06695)',
    'model': 'Qwen3-4B-Instruct-2507 (local, zero-shot; ChatGLM3-6B SFT+DPO not reproduced)',
    'summary': {
        'avalon': {'dvm_predictor_only': None, 'adapter_with_rule_prior_proxy': None},
        'mafia': {'dvm_predictor_only': None, 'adapter_with_rule_prior_proxy': None},
    },
    'headline': {
        'dvm_predictor_only': 'The faithful DVM Predictor result is the `predictor_only` block in each dataset (no non-DVM component).',
        'adapter_with_rule_prior': 'The `adapter_with_rule_prior_proxy` block adds the benchmark CSP-strict public rule factor; it is an adapter proxy and is NOT pure DVM.',
        'conclusion': 'Zero-shot Qwen3-4B Predictor role beliefs are weak on both native-role datasets; pure-Predictor RIG is near uniform. The rule-prior variant is comparable to or slightly above CSP strict, but its gain is not attributable to DVM.',
    },
    'protocol': {
        'data': 'data/xgame_avalon.jsonl (20 games, 2,731 release points) / data/xgame_mafia.jsonl (44 games, 2,908 release points)',
        'role_sets': {
            'avalon': ['merlin', 'percival', 'servant', 'morgana', 'assassin'],
            'mafia': ['mafia', 'bystander'],
        },
        'evaluation': '5-fold by game (folds = game index mod 5, identical to method/belief/xgame.py); all metrics computed with xgame.evaluate',
        'metrics': {
            'RIG': '1 - NLL_world / ln(number of legal worlds), averaged over all release points',
            'round_marginal': 'mean per-seat marginal accuracy at the last release point of each round',
            'round_map': 'mean per-seat accuracy of the MAP world at the last release point of each round',
            'final_map': 'mean per-seat accuracy of the MAP world at the final release point',
        },
        'hyperparameters': 'temperature T and rule-prior weight w tuned only on the four training folds; test fold untouched',
    },
    'predictor': {
        'model': 'Qwen3-4B-Instruct-2507',
        'decoding': 'greedy, enable_thinking=False',
        'input': 'compact public record: all proposals/votes/quest results/night deaths; speeches only from the current round, truncated to 240 characters',
        'output': 'per-seat role probabilities (Avalon: 5 roles; Mafia: P(mafia))',
        'role_accuracy_at_final_point': {'avalon': role_avalon, 'mafia': role_mafia},
        'paper_reference': {'note': 'paper Table I is 9-player Werewolf; not directly comparable to 6-player Avalon or Mafia',
                            'werewolf_acc1': 0.908, 'werewolf_acc2': 0.462, 'werewolf_acc3': 0.090},
    },
    'avalon': {
        'predictor_only': {
            'variant': 'evil_hier (Predictor Morgana+Assassin mass; good roles uniform; no rule prior)',
            'config': {'T': 1.0, 'w_rule': 0.0},
            'metrics_oof': metrics_block(avalon_pure),
            'metrics_fold_mean': fold_mean(avalon_pure),
            'folds': fold_table(avalon_pure),
            'world_scores_artifact': 'world_scores_avalon_pure.npz (20 arrays; shapes (T_i, 360))',
        },
        'adapter_with_rule_prior_proxy': {
            'variant': 'evil_hier + benchmark rule prior',
            'description': 'World score = Σ_j log p_j(world_j) + w·log(5)·rule_counts; rule_counts is the same CSP-strict public rule factor used by xgame.csp_strict.',
            'config': {'T': 1.0, 'w_rule_per_fold': [x['w_rule'] for x in avalon_rule['chosen']]},
            'metrics_oof': metrics_block(avalon_rule),
            'metrics_fold_mean': fold_mean(avalon_rule),
            'folds': fold_table(avalon_rule),
            'world_scores_artifact': 'world_scores_avalon.npz (20 arrays; shapes (T_i, 360))',
        },
        'reference_csp_strict': summary['avalon']['csp_strict'],
        'reference_factor_graph_noacts': summary['avalon']['factor_graph_noacts'],
        'reference_uniform': summary['avalon']['uniform'],
        'paired_diff_predictor_only_vs_csp_strict_boot': summary['avalon']['diff_pure_vs_csp'],
        'paired_diff_predictor_only_vs_uniform_boot': summary['avalon']['diff_pure_vs_uniform'],
        'paired_diff_adapter_vs_csp_strict_boot': summary['avalon']['diff_primary_vs_csp'],
        'paired_diff_adapter_vs_uniform_boot': summary['avalon']['diff_primary_vs_uniform'],
    },
    'mafia': {
        'predictor_only': {
            'variant': 'product (P(mafia) per seat; no rule prior)',
            'config': {'T_per_fold': [x['T'] for x in mafia_pure['chosen']], 'w_rule': 0.0},
            'metrics_oof': metrics_block(mafia_pure),
            'metrics_fold_mean': fold_mean(mafia_pure),
            'folds': fold_table(mafia_pure),
            'world_scores_artifact': 'world_scores_mafia_pure.npz (44 arrays; per-game shapes (T_i, Wn_i), Wn 5-66)',
        },
        'adapter_with_rule_prior_proxy': {
            'variant': 'product + benchmark rule prior',
            'description': 'World score = Σ_j log P_j(world_j) + w·log(5)·rule_counts; rule_counts is the same CSP-strict public rule factor used by xgame.csp_strict.',
            'config': {'T_per_fold': [x['T'] for x in mafia_rule['chosen']], 'w_rule_per_fold': [x['w_rule'] for x in mafia_rule['chosen']]},
            'metrics_oof': metrics_block(mafia_rule),
            'metrics_fold_mean': fold_mean(mafia_rule),
            'folds': fold_table(mafia_rule),
            'world_scores_artifact': 'world_scores_mafia.npz (44 arrays; per-game shapes (T_i, Wn_i), Wn 5-66)',
        },
        'reference_csp_strict': summary['mafia']['csp_strict'],
        'reference_factor_graph_noacts': summary['mafia']['factor_graph_noacts'],
        'reference_uniform': summary['mafia']['uniform'],
        'paired_diff_predictor_only_vs_csp_strict_boot': summary['mafia']['diff_pure_vs_csp'],
        'paired_diff_predictor_only_vs_uniform_boot': summary['mafia']['diff_pure_vs_uniform'],
        'paired_diff_adapter_vs_csp_strict_boot': summary['mafia']['diff_primary_vs_csp'],
        'paired_diff_adapter_vs_uniform_boot': summary['mafia']['diff_primary_vs_uniform'],
    },
    'proxy_assumptions': [
        'No official DVM code was available; this is a re-implementation from the paper text (Predictor role-prediction part only).',
        'The paper uses ChatGLM3-6B with supervised fine-tuning and DPO for the Predictor; this adapter uses zero-shot Qwen3-4B-Instruct-2507.',
        'DVM Predictor is per-agent and can use private role information (Merlin sees evil, Percival sees Merlin/Morgana, mafia know each other). This adapter is a single public-information spectator Predictor and therefore underestimates a faithful DVM multi-agent Predictor.',
        'The paper does not specify how natural-language role predictions are vectorized; this adapter reads structured per-seat probabilities and maps them to legal worlds by independent per-seat likelihood (Avalon predictor_only uses an evil-first hierarchy).',
        'The public rule prior used in `adapter_with_rule_prior_proxy` (same rule_counts/log(5) factor as xgame.csp_strict) is a benchmark adapter, not part of DVM. The pure Predictor result is reported separately as `predictor_only`.',
        'Avalon Predictor calls happen only at quest boundaries (round-end release points) and the belief is carried forward within the round; Mafia Predictor calls happen at every non-speech structural event (votes/exiles/night reports) and are carried forward through speeches.',
        'Hyperparameters T and w are selected on the four training folds of each outer split; no test-fold information is used.',
    ],
    'gaps': [
        'Predictor role accuracy is weak: Avalon final-point seat accuracy 0.217 (chance 0.20); Mafia final-point seat accuracy 0.701 but Mafia top-2 ACC@2 0.023 is essentially chance because the model over-predicts mafia.',
        'Pure Predictor world belief is near uniform (Avalon RIG 0.0155, Mafia RIG 0.0026); most of the rule-prior variant RIG comes from the benchmark rule prior, not from the LLM role predictions.',
        'No SFT/DPO for the Predictor; no Decider, PPO, decision-chain reward, win-rate constraint, or Discussor (out of the belief-only protocol).',
        'Avalon has only 20 games and Mafia 44 games; 5-fold estimates have wide confidence intervals (paired bootstrap in result.json).',
        'Mafia transcripts are short and noisy (many speeches <30 characters, name placeholders, many night-phase events without a recorded victim); role inference from discussion is therefore weak.',
        'The original DVM Predictor is evaluated on 9-player Werewolf (3 werewolves) with ACC@1/2/3; the native-role Avalon/Mafia task is a different role schema, so the paper numbers are not directly comparable.',
    ],
    'compute': {
        'llm': 'Qwen3-4B-Instruct-2507 (local RTX 3090, transformers bf16, greedy)',
        'final_method_predictor_calls': 83 + 1083,
        'paid_api_calls': 0,
        'paid_api_cost_cny': 0.0,
    },
}

result['summary']['avalon']['dvm_predictor_only'] = result['avalon']['predictor_only']['metrics_oof']
result['summary']['avalon']['adapter_with_rule_prior_proxy'] = result['avalon']['adapter_with_rule_prior_proxy']['metrics_oof']
result['summary']['mafia']['dvm_predictor_only'] = result['mafia']['predictor_only']['metrics_oof']
result['summary']['mafia']['adapter_with_rule_prior_proxy'] = result['mafia']['adapter_with_rule_prior_proxy']['metrics_oof']

(HERE / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(json.dumps({'method': result['method'],
                  'avalon_pure_rig': result['avalon']['predictor_only']['metrics_oof']['rig'],
                  'avalon_rule_rig': result['avalon']['adapter_with_rule_prior_proxy']['metrics_oof']['rig'],
                  'mafia_pure_rig': result['mafia']['predictor_only']['metrics_oof']['rig'],
                  'mafia_rule_rig': result['mafia']['adapter_with_rule_prior_proxy']['metrics_oof']['rig']}, ensure_ascii=False, indent=1))
