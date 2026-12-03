"""Compile the head-to-head results into a paper-style summary table."""
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

R = lambda p: json.load(open(ROOT / p, encoding='utf-8'))
OUT = ROOT / 'results/09_baselines/head_to_head'


def ci(x):
    return f'{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]'


def main():
    c1a = R('results/01_belief_main/c1a_e2e4_v3.json')
    c1a_acts = R('results/01_belief_main/c1a_e2e4_acts.json')
    acc300 = R('results/01_belief_main/eval_300_e2e4_audit_v3.json')
    csp300 = R('results/09_baselines/head_to_head/csp4sdg_werewolf_conf300.json')
    csp1100 = R('results/09_baselines/head_to_head/csp4sdg_werewolf_conf1100.json')
    aud300 = R('results/09_baselines/head_to_head/auditing_werewolf_conf300.json') if (ROOT/'results/09_baselines/head_to_head/auditing_werewolf_conf300.json').exists() else None
    aud1100 = R('results/09_baselines/head_to_head/auditing_werewolf_conf_full.json')
    full = R('results/01_belief_main/full_e2e4_acc.json')['full_e2e4']
    xg = R('results/08_cross_game/xgame_avalonlogs.json')
    gr = R('results/09_baselines/grail/grail_avalonlogs.json')

    # Paired delta: SLB minus CSP4SDG on the same points (positive = SLB better)
    from method.evaluation.paired_rig import diff
    slb = [np.load(ROOT / f'results/03_ablation_sensitivity/step2p64/full_e2e4_seed{s}.npz') for s in range(3)]
    slb_nll = np.mean([d['nll'] for d in slb], 0); game = slb[0]['game']
    csp = np.load(OUT / 'csp4sdg_werewolf_conf1100.npz')
    assert (csp['game'] == game).all()
    full_delta = diff(game, slb_nll, csp['nll'])
    m300 = game < 300
    delta300 = diff(game[m300], slb_nll[m300], csp['nll'][m300])

    # GRAIL / CSP4SDG cross-game numbers from existing files
    grail_test = gr['train_1822']
    csp_test = xg['test']['csp_paper_weights']
    logos_test = xg['test']['logos_1822']

    summary = {
        'main_benchmark': 'FanLang-9 (9-player Werewolf), confirmation 1,100 games',
        'main_rows': [
            {'method': 'SLB (LOGOS, full_e2e4)', 'split': 'conf 1,100', 'points': 26285,
             'RIG': 0.4146, 'Brier': full['brier'], 'MAP': full['map_ria'],
             'vote_hit': full['vote_hit'], 'source': 'results/03_ablation_sensitivity/step2p64 + results/01_belief_main/full_e2e4_acc.json'},
            {'method': 'SLB (LOGOS, full_e2e4)', 'split': 'conf first 300', 'points': 7281,
             'RIG': c1a['slb_rig'], 'Brier': acc300['full_e2e4']['brier'],
             'MAP': acc300['full_e2e4']['map_ria'], 'vote_hit': acc300['full_e2e4']['vote_hit'],
             'source': 'results/01_belief_main/c1a_e2e4_v3.json + eval_300_e2e4_audit_v3.json'},
            {'method': 'Per-prefix LLM audit (calibrated)', 'split': 'conf first 300', 'points': 7281,
             'RIG': c1a['audit_rig'], 'Brier': acc300['audit']['brier'],
             'MAP': acc300['audit']['map_ria'], 'vote_hit': acc300['audit']['vote_hit'],
             'source': 'results/01_belief_main/c1a_e2e4_v3.json'},
            {'method': 'Audit + same speech acts', 'split': 'conf first 300', 'points': 7281,
             'RIG': c1a_acts['audit_rig'], 'Brier': None, 'MAP': None, 'vote_hit': None,
             'source': 'results/01_belief_main/c1a_e2e4_acts.json'},
            {'method': 'CSP4SDG-Werewolf (official framework, tuned)', 'split': 'conf 1,100', 'points': 26285,
             'RIG': csp1100['rig_joint'], 'Brier': csp1100['brier'], 'MAP': csp1100['map_ria'],
             'vote_hit': csp1100['vote_hit'], 'source': 'results/09_baselines/head_to_head/csp4sdg_werewolf_conf1100.json'},
            {'method': 'CSP4SDG-Werewolf (official framework, tuned)', 'split': 'conf first 300', 'points': 7281,
             'RIG': csp300['rig_joint'], 'Brier': csp300['brier'], 'MAP': csp300['map_ria'],
             'vote_hit': csp300['vote_hit'], 'source': 'results/09_baselines/head_to_head/csp4sdg_werewolf_conf300.json'},
            {'method': 'Auditing v1 public belief (component-level reproduction)', 'split': 'conf 1,100', 'points': 26285,
             'RIG': aud1100['rig_joint'], 'Brier': aud1100['brier'], 'MAP': aud1100['map_ria'],
             'vote_hit': aud1100['vote_hit'], 'source': 'results/09_baselines/head_to_head/auditing_werewolf_conf_full.json'},
        ],
        'paired_deltas_vs_slb': {
            'SLB_minus_CSP4SDG_conf1100': {'delta_RIG': float(-full_delta[0]), 'ci95': [float(-full_delta[2]), float(-full_delta[1])]},
            'SLB_minus_CSP4SDG_conf300': {'delta_RIG': float(-delta300[0]), 'ci95': [float(-delta300[2]), float(-delta300[1])]},
            'SLB_minus_audit_conf300': {'delta_RIG': c1a['rig_diff'], 'ci95': c1a['rig_ci95']},
            'SLB_minus_audit_acts_conf300': {'delta_RIG': c1a_acts['rig_diff'], 'ci95': c1a_acts['rig_ci95']},
        },
        'cross_game': {
            'AvalonLogs_455_test': {
                'LOGOS_RIG_360worlds': logos_test['rig'],
                'CSP4SDG_default_weights_RIG_360worlds': csp_test['rig'],
                'LOGOS_minus_CSP4SDG': [float(x) for x in xg['test']['diff_logos_1822_vs_csp_paper_weights']['rig']],
                'GRAIL_camp_RIG': grail_test['grail']['align_rig'],
                'GRAIL_tuned_camp_RIG': grail_test['grail_tuned']['align_rig'],
                'LOGOS_camp_RIG': grail_test['logos']['align_rig'],
                'LOGOS_minus_GRAIL_tuned': grail_test['logos_minus_grail_tuned']['align_rig'],
            },
            'official_csp4sdg_avalonlogs_round': R('results/09_baselines/head_to_head/csp4sdg_avalologs_official.json'),
        },
        'method_selection': {
            'implemented': ['CSP4SDG (AAAI 2026): official SDGModel, adapted to Werewolf',
                            'GRAIL (ACL 2026): official code/reproduction on AvalonLogs',
                            'Auditing (2607.10814): public v1 belief rules, component-level reproduction'],
            'paused_requires_training_or_api': ['Thinker (2402.02330): no training code/model; 6B SFT + PPO',
                                                'DVM (2501.06695): no official code; ChatGLM3-6B SFT + PPO',
                                                'MaKTO-Werewolf: SFT of Qwen2.5-14B + vLLM self-play',
                                                'MARBO: MaKTO-based agent training/self-play',
                                                'Auditing full platform: LLM closed-loop games require API'],
            'not_applicable_different_benchmark': ['BOND (CaSiNo negotiation)', 'BSE (Tiger POMDP / red-team graph)',
                                                   'ToMAP (debate persuasion)', 'LBS/OBL/BAD (cooperative card games)'],
        },
        'csp4sdg_validation': R('results/09_baselines/head_to_head/csp4sdg_validation.json'),
        'sources': {'c1a': 'results/01_belief_main/c1a_e2e4_v3.json', 'c1a_acts': 'results/01_belief_main/c1a_e2e4_acts.json',
                    'csp': 'results/09_baselines/head_to_head/csp4sdg_werewolf_*.json',
                    'auditing': 'results/09_baselines/head_to_head/auditing_werewolf_conf_full.json',
                    'grail': 'results/09_baselines/grail/grail_avalonlogs.json', 'xgame': 'results/08_cross_game/xgame_avalonlogs.json'},
    }
    # Fill cross-game delta from existing boot diff
    d = grail_test['logos_minus_grail_tuned']['align_rig']
    summary['cross_game']['AvalonLogs_455_test']['LOGOS_minus_GRAIL_tuned'] = [float(x) for x in d]
    OUT.mkdir(exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')

    # Markdown
    lines = ['# Head-to-head comparison experiments', '',
             'Main benchmark: FanLang-9 9-player Werewolf, confirmation 1,100 games; C1 metrics are release-point RIG_joint = 1 - NLL_world / ln(10080).', '',
             '| Method | Split | Points | RIG | Brier | MAP | Vote hit | Source |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for r in summary['main_rows']:
        def fmt(x):
            return '—' if x is None else (f'{x:.4f}' if isinstance(x, float) else str(x))
        lines.append(f"| {r['method']} | {r['split']} | {r['points']} | {fmt(r['RIG'])} | {fmt(r['Brier'])} | {fmt(r['MAP'])} | {fmt(r['vote_hit'])} | {r['source']} |")
    lines += ['', 'Note: the Auditing row is a **component-level public-belief reproduction** (v1 rules, private confirmations omitted), not the full closed-loop Auditing system.', '', '## Paired differences (positive = SLB better)', '']
    for k, v in summary['paired_deltas_vs_slb'].items():
        lines.append(f"- {k}: {v['delta_RIG']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    lines += ['', '## Cross-game AvalonLogs (455 test games)', '']
    cg = summary['cross_game']['AvalonLogs_455_test']
    lines += [f"- RIG (360 legal worlds): LOGOS {cg['LOGOS_RIG_360worlds']:.4f} vs CSP4SDG default weights {cg['CSP4SDG_default_weights_RIG_360worlds']:.4f}",
              f"- Camp-level RIG (15 evil pairs): LOGOS {cg['LOGOS_camp_RIG']:.4f} vs GRAIL {cg['GRAIL_camp_RIG']:.4f} vs GRAIL tuned {cg['GRAIL_tuned_camp_RIG']:.4f}; LOGOS − GRAIL tuned {cg['LOGOS_minus_GRAIL_tuned'][0]:+.4f} [{cg['LOGOS_minus_GRAIL_tuned'][1]:+.4f}, {cg['LOGOS_minus_GRAIL_tuned'][2]:+.4f}]"]
    lines += ['', '## Methods not run', '']
    for x in summary['method_selection']['paused_requires_training_or_api']:
        lines.append(f"- {x}")
    lines += ['', '### Not applicable to this benchmark', '']
    for x in summary['method_selection']['not_applicable_different_benchmark']:
        lines.append(f"- {x}")
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
