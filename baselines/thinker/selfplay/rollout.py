"""Play simulator games with ThinkerRL policies and record PPO trajectories."""
from __future__ import annotations

import numpy as np
import torch

from baselines.thinker.selfplay.model import (DT_SAVE, DT_SEAT, DT_SPEECH, SM_REP, SM_DIM, Store,
                                              dist_terms, new_model, sample_action, single_batch)
from baselines.thinker.selfplay.sim import Game, KIND_ID, TARGET

_MODEL_CACHE = {}
_POOL = {}


def get_model(path, cfg):
    key = (path, cfg['dist_mode'])
    if key not in _MODEL_CACHE:
        if len(_MODEL_CACHE) > 40:
            _MODEL_CACHE.clear()
        m = new_model(cfg['hidden'], cfg['speech_hidden'], 0.0, cfg['dist_mode'])
        m.load_state_dict(torch.load(path, map_location='cpu'))
        _MODEL_CACHE[key] = m.eval()
    return _MODEL_CACHE[key]


def get_pool(path):
    if path not in _POOL:
        from baselines.thinker.selfplay.obs import load_text_pool
        _POOL[path] = load_text_pool(path)
    return _POOL[path]


def _meta(game, dec):
    kind = KIND_ID[dec['kind']]
    cand10 = np.zeros(10, np.uint8)
    smask = np.zeros(SM_DIM, np.uint8)
    for c in dec['cand']:
        cand10[c - 1] = 1
    if dec.get('allow_pass'):
        cand10[9] = 1
    if dec['dtype'] == DT_SPEECH:
        smask = dec['smask']
    tm = np.zeros(5, np.uint8)
    if dec['kind'] in TARGET:
        tm[TARGET[dec['kind']]] = 1
    roles = np.array([game.roles[s] for s in range(1, 10)], np.int8)
    return {'cand10': cand10, 'smask': smask, 'roles': roles, 'tmask': tm, 'kind': kind,
            'dtype': dec['dtype'], 'actor': dec['actor'] - 1, 'arole': game.roles[dec['actor']]}


def play_game(seed, wolf_model, good_model, cfg, record=(False, False), greedy=False):
    """Returns (winner, rows, game).  rows: list of dict per recorded decision."""
    game = Game(seed, get_pool(cfg['pool']), fix_alive=cfg['fix_alive'], use_claim=cfg['claims'])
    nrng = np.random.default_rng(seed + 7919)
    models = (wolf_model, good_model)
    rows = []
    use_claim = cfg['claims']

    def policy(g, dec):
        actor = dec['actor']
        fac = 0 if g.roles[actor] == 0 else 1
        model = models[fac]
        obs = g.obs(dec)
        meta = _meta(g, dec)
        b = single_batch(obs, meta)
        act, v, out = sample_action(model, b, nrng, greedy=greedy, use_claim=use_claim)
        dt = dec['dtype']
        act_seat, act_save, act_sp = 0, 0.0, [-1] * 5
        if dt == DT_SEAT:
            act_seat = act['seat']
            ret = 0 if act_seat == 9 else act_seat + 1
        elif dt == DT_SAVE:
            act_save = 1.0 if act['save'] else 0.0
            ret = bool(act['save'])
        else:
            act_sp = act['sp']
            ret = act
            meta['smask'] = meta['smask'].copy()
            meta['smask'][SM_REP] = act['rep_mask'].astype(np.uint8)
            b['smask'] = torch.from_numpy(meta['smask'].astype(np.float32)).unsqueeze(0)
        if record[fac]:
            b['act_seat'] = torch.tensor([act_seat])
            b['act_save'] = torch.tensor([act_save], dtype=torch.float32)
            b['act_sp'] = torch.tensor([act_sp])
            logp, _ = dist_terms(out, b, use_claim)
            rows.append({'fac': fac, 'n': g.n, 'state': obs[2], 'gfeat': obs[3], 'stats': obs[5],
                         'cand10': meta['cand10'], 'smask': meta['smask'], 'roles': meta['roles'],
                         'tmask': meta['tmask'], 'kind': meta['kind'], 'dtype': dt, 'actor': meta['actor'],
                         'arole': meta['arole'], 'act_seat': act_seat, 'act_save': act_save,
                         'act_sp': act_sp, 'logp_old': float(logp[0]), 'v_old': float(v)})
        return ret

    winner = game.run(policy)
    return winner, rows, game


def finish_rows(rows, winner, game, store, lam=0.95, gamma=1.0):
    """Attach GAE advantages (terminal win / loss reward per faction) and push rows into `store`."""
    if not rows:
        return
    gid = store.add_stack(game.F[:game.n].astype(np.float16))
    for fac in (0, 1):
        seq = [r for r in rows if r['fac'] == fac]
        if not seq:
            continue
        won = (winner == 'wolf') if fac == 0 else (winner == 'good')
        rew = 1.0 if won else -1.0
        adv, last = [0.0] * len(seq), 0.0
        for t in range(len(seq) - 1, -1, -1):
            v_next = seq[t + 1]['v_old'] if t + 1 < len(seq) else 0.0
            r = rew if t == len(seq) - 1 else 0.0
            delta = r + gamma * v_next - seq[t]['v_old']
            last = delta + gamma * lam * last
            adv[t] = last
        for t, r in enumerate(seq):
            r['adv'] = adv[t]
            r['ret'] = adv[t] + r['v_old']
            r['gid'] = gid
            store.add(**r)


def play_batch(task):
    """task: dict(seeds, wolf_path, good_path, record=(w,g), cfg, greedy).  Returns (FrozenStore|None, results)."""
    torch.set_num_threads(1)
    cfg = task['cfg']
    wm, gm = get_model(task['wolf_path'], cfg), get_model(task['good_path'], cfg)
    store = Store()
    res = []
    for seed in task['seeds']:
        winner, rows, game = play_game(seed, wm, gm, cfg, task['record'], task.get('greedy', False))
        finish_rows(rows, winner, game, store)
        res.append({'seed': seed, 'winner': winner, 'nights': len(game.nights), 'speeches': game.n,
                    'tag': task.get('tag')})
    return (store.finalize() if len(store) else None), res
