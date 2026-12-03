"""Assemble the final result.json from the trained-model evaluations."""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding='utf-8'))


def main():
    rule = load('result_rule_seed0_tuned.json')
    silver = load('result_silver_tuned.json')
    audit = load('listener_audit.json')['aggregate']
    grid_report = load('rule_best_train_report.json')
    boot = load('eval_bootstrap.json')
    ens = load('result_ensemble.json')
    grid = [{'faction': r['faction'], **{k: r['config'][k] for k in ('hidden', 'id_weight', 'speech_hidden', 'dropout', 'lr')},
             'best_epoch': r['best_epoch'], 'gate_hit': r['metrics']['hit'],
             'gate_target_nll': r['metrics']['target_nll']} for r in grid_report['configs']]
    out = {
        'method': 'Thinker (arXiv:2402.02330) - minimal BC adaptation',
        'paper': 'Enhance Reasoning for Large Language Models in the Game Werewolf (2402.02330)',
        'track': 'B decision (decision-only; no world-level belief converted to RIG)',
        'listener': 'rule',
        'model': {
            'listener': 'Qwen3-4B-Instruct-2507 zero-shot + rule post-filter (audited; main run uses rule fallback)',
            'thinker': '3 shared MLP encoders (181-256-256 / 256+91-512-512 / 523-512-512) + action head + identity head',
            'presenter': 'Qwen3-4B-Instruct-2507 zero-shot with rule filter (qualitative demo only)',
            'backbone': 'Qwen3-4B-Instruct-2507 (local, GPU server)',
        },
        'protocol': {
            'data': 'FanLang-9: dev 600 + extra 584 (train/tune), conf 0-299 (eval 2,716 points), conf 300-599 (gate 2,623 points)',
            'eval_points': rule['eval']['n'],
            'gate_points': rule['gate']['n'],
            'target': {'vote': ['Werewolf'], 'witch': ['Werewolf'], 'hunter': ['Werewolf'],
                       'kill': ['Seer', 'Witch', 'Hunter'], 'check': ['Werewolf']},
            'metric': 'top-1 hit on target role + target NLL, identical to baselines/_shared/decision_eval.py',
        },
        'tuning': {
            'selection_split': 'gate (confirmation games 300-599), human decisions not used for eval',
            'config': rule['config'],
            'train_points': rule['train_points'],
            'loss': 'L_action_CE + 0.5 * L_identity_CE (BC only; no PPO)',
            'temperature': rule.get('temperature', {}),
            'note': 'per-kind temperature selected on gate target NLL only; eval untouched',
            'grid': grid,
        },
        'gate': rule['gate'],
        'gate_raw': rule.get('gate_raw'),
        'n': rule['eval']['n'],
        'hit': rule['eval']['hit'],
        'target_nll': rule['eval']['target_nll'],
        'eval_raw': rule.get('eval_raw'),
        'by_kind': rule['eval']['by_kind'],
        'identity': rule['eval_identity'],
        'bootstrap': boot,
        'ablations': {
            'two_seed_ensemble': {'description': 'average of rule_best and rule_seed0 BC models, temperature tuned on gate',
                                  'gate': ens['gate'], 'n': ens['eval']['n'],
                                  'hit': ens['eval']['hit'], 'target_nll': ens['eval']['target_nll'],
                                  'by_kind': ens['eval']['by_kind']},
            'listener_silver': {
                'description': 'same Thinker architecture fed by cached DeepSeek-Flash speech-act parses (listener upper bound, not the Qwen Listener)',
                'gate': silver['gate'],
                'n': silver['eval']['n'],
                'hit': silver['eval']['hit'],
                'target_nll': silver['eval']['target_nll'],
                'by_kind': silver['eval']['by_kind'],
            },
        },
        'listener_audit': {
            'reference': 'data/acts_raw_{dev,extra}.jsonl cached LLM speech-act parses',
            'n_speeches': audit['qwen']['n'],
            'qwen': audit['qwen'],
            'rule': audit['rule'],
            'qwen_union_rule': audit['union'],
        },
        'caveats': [
            'No official Thinker training code/weights; baselines/thinker/data only has data/demo and env9_en.py.',
            'No PPO / population training / fictitious self-play (paper: 700 CPU actors, 8 GPU learners).',
            'No 260K GPT-3.5 speech-feature pairs; Qwen Listener is zero-shot and has low recall, so the main run uses the rule post-filter fallback.',
            'No full 18,800-game FanLang-9; only the 2,284 games in this repo.',
            'Feature dimensions are structural approximations: exact 181-d/1019-d schemas are not published.',
            'Presenter is zero-shot Qwen with a rule filter, not the fine-tuned ChatGLM-6B Presenter; speech quality was not human-evaluated.',
        ],
    }
    (HERE / 'result.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', HERE / 'result.json')


if __name__ == '__main__':
    main()
