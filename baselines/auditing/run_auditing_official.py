"""Produce every result file for the official-kernel Auditing baseline (Track A, seat view, Track B).

  python -m baselines.auditing.run_auditing_official main        # headline v1 / v2, conf 300 and 1,100, seat view, Track B
  python -m baselines.auditing.run_auditing_official sens        # conversion sensitivities (RIG_joint only)
  python -m baselines.auditing.run_auditing_official reconcile   # official v1 vs the earlier additive adapter (0.0732)

gamma and eps (label smoothing) are chosen on dev 600 only; conf is never used for selection.
"""
import json
import sys
import numpy as np

import baselines.auditing.auditing_official as ao
import baselines._shared.common as common

RES = ao.RES
OUT = lambda name: RES / f'auditing_v2_official_{name}.json'


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('saved', path, flush=True)


def main_run(opt=None, suffix=''):
    opt = opt or ao.Options()
    track_a, dec, seat = {}, {}, {}
    for kernel in ('v1', 'v2'):
        t = ao.tune(kernel, opt)
        b = t['best']
        print(kernel, 'dev best', b, flush=True)
        entry = {'kernel': ao.KERNEL[kernel], 'rules': f'agent_policy/belief_rules_{kernel}.yaml',
                 'conversion': opt.tag(), 'dev_best': b, 'dev_grid': t['grid']}
        for lim in (300, None):
            m, B, games, nll, game = ao.evaluate(kernel, opt, b['gamma'], b['eps'], lim)
            entry['conf300' if lim else 'conf1100'] = m
            print(kernel, lim or 1100, 'RIG', m['rig_joint'], flush=True)
            if lim is None:
                np.savez_compressed(RES / f'auditing_v2_official{suffix}_{kernel}_per_point.npz', nll=nll, game=game)
                Bfull, gfull = B, games
        # dev RIG (the calibration split itself) is reported by dev_best.rig
        track_a[kernel] = entry
        # Track B on the 2,716 evaluation points
        d = ao.decisions(Bfull, b['gamma'], b['eps'])
        d.update({'method': f'Auditing {kernel} official public', 'gamma': b['gamma'], 'eps': b['eps'],
                  'conversion': 'P(candidate role in target set) under the belief, same as auditing_v1_decisions.json'})
        dec[kernel] = d
        print(kernel, 'decisions hit', d['hit'], 'nll', d['target_nll'], flush=True)
        # private seat view: public official belief + hard constraints from priv_conf_1100
        seat[kernel] = ao.seatview(Bfull, gfull, b['gamma'], b['eps'], ao.ROOT / 'data/priv_conf_1100.npz')
        seat[kernel].update({'gamma': b['gamma'], 'eps': b['eps'],
                             'definition': 'public official belief world score + additive hard masks (own role, known wolf / non-wolf) per observer seat'})
        print(kernel, 'seat', seat[kernel], flush=True)
        dump(OUT('track_a' + suffix), track_a)
        dump(OUT('decisions' + suffix), dec)
        dump(OUT('seatview' + suffix), seat)


def sens_run():
    variants = {
        'default': ao.Options(),
        'nights_death_cause': ao.Options(death_cause='nights'),
        'selfdestruct_lock': ao.Options(selfdestruct='lock'),
        'first_check_only': ao.Options(checks='first'),
        'no_hunter_actor': ao.Options(hunter_actor=False),
        'acts_v4': ao.Options(acts='_v4'),
        'nights_and_lock': ao.Options(death_cause='nights', selfdestruct='lock'),
    }
    out = {}
    for name, opt in variants.items():
        for kernel in ('v1', 'v2'):
            t = ao.tune(kernel, opt)
            b = t['best']
            B, games = ao.cached_beliefs('conf', kernel, opt)
            r = ao.grid_rig(B, games, gammas=(b['gamma'],), eps_list=(b['eps'],))[(b['gamma'], b['eps'])]
            out[f'{name}/{kernel}'] = {'dev_best': b, 'dev_rig': b['rig'], 'conf_rig': r}
            print(name, kernel, b, r, flush=True)
            dump(OUT('sensitivity'), out)


if __name__ == '__main__':
    if sys.argv[1] == 'main':
        main_run()
    elif sys.argv[1] == 'lock':
        # official events plus the public self-destruct fact (seat locked as werewolf); not an official rule
        main_run(ao.Options(selfdestruct='lock'), '_selfdestruct_lock')
    else:
        sens_run()
