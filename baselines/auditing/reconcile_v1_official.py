"""Reconcile the official additive_v1 replay with the earlier hand-written v1 adapter (RIG_joint 0.0732).

The earlier adapter is baselines/auditing/auditing_werewolf.py (rule weights scaled by 0.3, calibrated on dev).
Here its per-event seat beliefs are captured through its normalisation step and compared with the official
`RuleBasedRealtimeBeliefUpdater(belief_kernel="additive_v1")` under matching conversion switches.
"""
import collections
import json
import numpy as np

import baselines.auditing.auditing_official as ao
import baselines.auditing.auditing_werewolf as _old_orig
import baselines._shared.common as common


def _load_old(fix_second_claim):
    """The earlier adapter as a module.  fix_second_claim=True zeroes the claimed-role delta of the second
    claimant of a unique role (the earlier code adds second_current to it; belief_rules_v1.yaml has 0.0)."""
    import types
    src = open(_old_orig.__file__, encoding='utf-8').read()
    if fix_second_claim:
        line = "_add(b, s, claim, r['second_current'] * scale)"
        assert line in src
        src = src.replace(line, "pass")
    mod = types.ModuleType('auditing_werewolf_variant')
    mod.__file__ = _old_orig.__file__
    exec(compile(src, _old_orig.__file__, 'exec'), mod.__dict__)
    return mod


old = _old_orig


def old_beliefs(g, acts, scale, old=old):
    """Per-event (n_events, 9, 5) beliefs of the earlier adapter."""
    rec = []
    orig = old._norm

    def hook(b):
        r = orig(b)
        rec.append(r.copy())
        return r

    old._norm = hook
    saved_w = old.W
    old.W = common.WORLDS[:1]          # world scores are not needed here
    try:
        old.game_scores(g, acts, 'v1', scale)
    finally:
        old._norm, old.W = orig, saved_w
    return np.stack(rec).astype(np.float32)


def diff_report(split='conf', n_games=200, scale=1.0, opt=None, fix_second_claim=False):
    opt = opt or ao.Options(death_cause='nights', selfdestruct='lock', scale=scale)
    games = common.load_games(split)[:n_games]
    acts = common.load_acts(split)
    oldmod = _load_old(fix_second_claim)
    first = collections.Counter()
    tot, bad, maxd, n_game_bad = 0, 0, 0.0, 0
    ex = []
    for g in games:
        A = old_beliefs(g, acts, scale, oldmod)
        O = ao.replay_game(g, acts, 'v1', opt)
        assert A.shape == O.shape, (A.shape, O.shape)
        d = np.abs(A - O).max((1, 2))
        tot += len(d)
        bad += int((d > 1e-6).sum())
        maxd = max(maxd, float(d.max()))
        if (d > 1e-6).any():
            n_game_bad += 1
            i = int(np.argmax(d > 1e-6))
            first[g['events'][i]['kind']] += 1
            if len(ex) < 5:
                ex.append({'game': g['game_id'], 'event': i, 'kind': g['events'][i]['kind'],
                           'text': g['events'][i]['text'][:50], 'max_abs_diff': float(d[i])})
    return {'n_games': len(games), 'n_points': tot, 'points_differing': bad, 'games_differing': n_game_bad,
            'max_abs_diff': maxd, 'first_divergence_by_event_kind': dict(first), 'examples': ex}


def rig_at(B, games, gamma=1.0, eps=0.0):
    return ao.grid_rig(B, games, gammas=(gamma,), eps_list=(eps,))[(gamma, eps)]


def ladder():
    games = common.load_games('conf')
    acts = common.load_acts('conf')
    out = {}
    # earlier adapter beliefs on conf (scale 0.3, as calibrated on dev in auditing_werewolf_tune.json)
    A = np.concatenate([old_beliefs(g, acts, 0.3) for g in games])
    out['earlier_adapter_scale0.3'] = {
        'rig_reported_json': json.load(open(ao.RES / 'auditing_v1_conf_full.json'))['rig_joint'],
        'rig_recomputed_gamma1_floor1e-6': rig_at(A, games)}
    steps = [
        ('official_v1_scale0.3_nights_lock', ao.Options(death_cause='nights', selfdestruct='lock', scale=0.3)),
        ('official_v1_scale0.3_public_deaths_lock', ao.Options(death_cause='public', selfdestruct='lock', scale=0.3)),
        ('official_v1_scale0.3_public_deaths_selfdestruct_dead', ao.Options(death_cause='public', selfdestruct='dead', scale=0.3)),
        ('official_v1_scale0.3_public_deaths_dead_nohunteractor',
         ao.Options(death_cause='public', selfdestruct='dead', scale=0.3, hunter_actor=False)),
    ]
    for name, opt in steps:
        B, _ = ao.cached_beliefs('conf', 'v1', opt)
        out[name] = {'rig_gamma1_eps0': rig_at(B, games)}
        print(name, out[name], flush=True)
    return out


def hand_check():
    """Normalisation granularity: a night-killed player who claimed seer receives two v1 deltas
    (night_killed, claimed_seer_night_killed).  The earlier adapter sums them and normalises once; the official
    updater normalises after each rule.  Starting from the same belief the two orders give the two numbers."""
    from contracts import RoleBelief
    from agent_policy.belief_math import apply_delta_and_normalize
    import yaml
    r = yaml.safe_load(open(ao.RULES['v1'], encoding='utf-8'))['public_events']
    d1, d2 = r['night_killed']['target_delta'], r['claimed_seer_night_killed']['target_delta']
    start = [0.314, 0.294, 0.131, 0.131, 0.131]          # state in the observed divergence (game ..._71999, seat 5)
    b0 = RoleBelief(werewolf=start[0], seer=start[1], witch=start[2], hunter=start[3], villager=start[4])
    seq = apply_delta_and_normalize(apply_delta_and_normalize(b0, d1), d2)
    merged = {k: d1.get(k, 0) + d2.get(k, 0) for k in set(d1) | set(d2)}
    one = apply_delta_and_normalize(b0, merged)
    f = lambda b: [round(float(getattr(b, k)), 3) for k in ('werewolf', 'seer', 'witch', 'hunter', 'villager')]
    return {'start': start, 'official_sequential': f(seq), 'earlier_adapter_single_normalise': f(one),
            'observed_official': [0.0, 0.617, 0.108, 0.078, 0.197], 'observed_earlier': [0.0, 0.609, 0.11, 0.08, 0.201]}


if __name__ == '__main__':
    res = {'belief_diff_scale1_nights_lock': diff_report(scale=1.0),
           'belief_diff_scale1_nights_lock_second_claim_fixed': diff_report(scale=1.0, fix_second_claim=True),
           'belief_diff_scale0.3_nights_lock_second_claim_fixed': diff_report(scale=0.3, fix_second_claim=True)}
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    res['hand_check'] = hand_check()
    print(res['hand_check'], flush=True)
    res['ladder'] = ladder()
    p = ao.RES / 'auditing_v2_official_reconcile_v1.json'
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('saved', p)
