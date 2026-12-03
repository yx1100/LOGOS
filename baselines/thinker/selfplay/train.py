"""PPO + fictitious self-play in the symbolic simulator (arXiv:2402.02330, Appendix F.5 setting, reduced).

  * population of P learners, each with a wolf model and a good model, initialised from the BC checkpoint;
  * opponents for every game are drawn from: the learner's own current policy, another current member,
    the historical snapshot pool (fictitious self-play), or the BC policy;
  * reward: +1 / -1 for the winning / losing faction at the end of the game (no auxiliary reward);
  * loss: L = L_RL (clipped PPO + value + entropy) + beta * L_id + kappa * KL(pi_BC || pi) on self-play states;
    the paper's alpha * L_BC term (cross-entropy on the human points) is available as `bc_alpha` but is switched
    off in the final runs because it over-fits the 10k training points (NOTES.md section 6);
  * the wolf model is updated every cycle, the good model every 5th cycle (5:1), on-policy data only;
  * model selection / early stopping on the gate points of the real corpus, never on eval points.

Usage: python -m baselines.thinker.selfplay.train --variant legacy --name legacy_a --cycles 150
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as Fn

from baselines.thinker.selfplay.config import VARIANTS, load_cfg
from baselines.thinker.selfplay.model import FrozenStore, dist_terms, new_model
from baselines.thinker.selfplay.real_eval import predict, score
from baselines.thinker.selfplay.rollout import play_batch
from baselines.thinker.selfplay.updater import opt_to_np, to_np, update_job
from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.thinker_common import evaluate

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / 'cache'
FAC = ('wolf', 'good')


def rel(p):
    return str(pathlib.Path(p))


class Member:
    def __init__(self, idx, init_state, cfg, pcfg, variant):
        self.idx = idx
        self.models = {}
        self.opt_state = {'wolf': None, 'good': None}
        self.updates = {'wolf': 0, 'good': 0}
        for fac in FAC:
            m = new_model(cfg['model']['hidden'], cfg['model']['speech_hidden'], 0.0, variant['dist_mode'])
            m.load_state_dict(init_state[fac])
            m.eval()
            self.models[fac] = m
        self.best = {'score': -1e9}


def save_member(member, wdir, tag):
    paths = {}
    for fac in FAC:
        p = wdir / f'{tag}_m{member.idx}_{fac}.pt'
        torch.save(member.models[fac].state_dict(), p)
        paths[fac] = str(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='legacy')
    ap.add_argument('--name', default='legacy_a')
    ap.add_argument('--cycles', type=int, default=150)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--games', type=int, default=None)
    ap.add_argument('--bc-alpha', type=float, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--update-threads', type=int, default=3)
    a = ap.parse_args()
    cfg = load_cfg()
    pcfg = dict(cfg['ppo'])
    pcfg.setdefault('value_lr', 1e-3)
    pcfg.setdefault('target_kl', 0.03)
    if a.games:
        pcfg['games_per_cycle'] = a.games
    if a.bc_alpha is not None:
        pcfg['bc_alpha'] = a.bc_alpha
    if a.lr is not None:
        pcfg['lr'] = a.lr
    variant = VARIANTS[a.variant]
    use_claim = variant['claims']
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    run = HERE / 'runs' / a.name
    wdir, hdir = run / 'w', run / 'hist'
    for d in (run, wdir, hdir):
        d.mkdir(parents=True, exist_ok=True)
    json.dump({'args': vars(a), 'ppo': pcfg, 'variant': variant}, open(run / 'run_config.json', 'w'), indent=1)
    rcfg = {'hidden': cfg['model']['hidden'], 'speech_hidden': cfg['model']['speech_hidden'],
            'dist_mode': variant['dist_mode'], 'pool': cfg['pool'], 'fix_alive': variant['fix_alive'],
            'claims': variant['claims']}
    bc_paths = {f: str(CACHE / f'init_{a.variant}_{f}.pt') for f in FAC}
    init_state = {f: torch.load(bc_paths[f], map_location='cpu') for f in FAC}

    gate_arr = dict(np.load(CACHE.parent.parent / 'werewolf' / 'cache' / 'gate_rule.npz'))
    if variant['fix_alive'] or variant['claims']:
        gate_arr = dict(np.load(CACHE / f'gate_{a.variant}.npz'))
    gate_pts, gate_games = get_points('gate')

    ctx = mp.get_context('spawn')
    pool = ctx.Pool(a.workers)
    upool = ctx.Pool(pcfg['population'])

    def run_tasks(tasks):
        outs = pool.map(play_batch, tasks, chunksize=1)
        return outs

    members = [Member(i, init_state, cfg, pcfg, variant) for i in range(pcfg['population'])]
    history = {i: [] for i in range(pcfg['population'])}   # list of (cycle, wolf_path, good_path)
    bc_entry = (bc_paths['wolf'], bc_paths['good'])

    # ---- critic pre-training on BC-vs-BC games (value_net only) ----
    t0 = time.time()
    tasks = [{'seeds': list(range(900000 + 8 * k, 900000 + 8 * k + 8)), 'wolf_path': bc_paths['wolf'],
              'good_path': bc_paths['good'], 'record': (True, True), 'cfg': rcfg} for k in range(96)]
    outs = run_tasks(tasks)
    st = FrozenStore.merge([o[0] for o in outs if o[0] is not None])
    wr = np.mean([r['winner'] == 'wolf' for o in outs for r in o[1]])
    print(f'critic pretrain data: {len(st)} rows, BC-vs-BC wolf win rate {wr:.3f}, {time.time() - t0:.0f}s', flush=True)
    for fac in FAC:
        fi = 0 if fac == 'wolf' else 1
        sub = st.subset(np.flatnonzero(st.arr['fac'] == fi))
        m = members[0].models[fac]
        vopt = torch.optim.Adam([p for n, p in m.named_parameters() if n.startswith('value_net')], lr=1e-3)
        for step in range(400):
            idx = rng.integers(len(sub), size=512)
            b = sub.collate(idx)
            with torch.no_grad():
                pass
            out = m.forward_ext(b, with_value=True)
            loss = ((out['value'] - b['ret']) ** 2).mean()
            vopt.zero_grad(); loss.backward(); vopt.step()
        print(f'  critic {fac}: final mse {float(loss.detach()):.3f}', flush=True)
        for other in members[1:]:
            other.models[fac].value_net.load_state_dict(m.value_net.state_dict())

    log_f = open(run / 'log.jsonl', 'a')
    buffers = {(i, f): [] for i in range(pcfg['population']) for f in FAC}
    ratio_w, ratio_g = pcfg['wolf_good_update_ratio']
    mix = pcfg['opponent_mix']
    mix_keys = list(mix.keys())
    mix_p = np.array([mix[k] for k in mix_keys]) / sum(mix.values())
    best_dir = run / 'best'
    best_dir.mkdir(exist_ok=True)
    snap_cycles = []

    def eval_gate(member):
        preds = predict(member.models, gate_arr)
        m = evaluate(preds, gate_pts, gate_games)
        return m

    # gate score of the BC starting point (member 0 at cycle 0)
    m0 = eval_gate(members[0])
    print(f'cycle 0 gate hit {m0["hit"]:.4f} nll {m0["target_nll"]:.4f}', flush=True)
    for mem in members:
        mem.best = {'score': score(m0), 'cycle': 0, 'metrics': m0}
        save_member(mem, best_dir, 'best_c0')

    for cycle in range(1, a.cycles + 1):
        tc = time.time()
        cur_paths = {mem.idx: save_member(mem, wdir, f'c{cycle:04d}') for mem in members}
        # ---- assemble games ----
        G = pcfg['games_per_cycle']
        per_task = 8
        tasks, meta = [], []
        seed0 = 1000000 + cycle * 100000
        for k in range(G // per_task):
            li = k % pcfg['population']
            lf = rng.integers(2)                     # 0: learner plays wolves, 1: learner plays good
            kind = mix_keys[rng.choice(len(mix_keys), p=mix_p)]
            if kind == 'history' and not history[li]:
                kind = 'bc'
            opp = None                               # (member idx or None, wolf_path, good_path, record_other)
            if kind == 'self_cur':
                oj = li
                op = cur_paths[oj]
                oe = (op['wolf'], op['good'], oj, True)
            elif kind == 'other_cur':
                oj = int(rng.choice([j for j in range(pcfg['population']) if j != li]))
                op = cur_paths[oj]
                oe = (op['wolf'], op['good'], oj, True)
            elif kind == 'history':
                oj = int(rng.integers(pcfg['population']))
                hl = history[oj] or history[li]
                _, hw, hg = hl[rng.integers(len(hl))]
                oe = (hw, hg, None, False)
            else:
                oe = (bc_entry[0], bc_entry[1], None, False)
            lp = cur_paths[li]
            if lf == 0:
                wolf_path, good_path = lp['wolf'], oe[1]
                wm, gm = li, oe[2]
            else:
                wolf_path, good_path = oe[0], lp['good']
                wm, gm = oe[2], li
            rec = (wm is not None, gm is not None)
            # when the opponent is the same member's current policy, both sides train that member
            tasks.append({'seeds': list(range(seed0 + k * per_task, seed0 + (k + 1) * per_task)),
                          'wolf_path': wolf_path, 'good_path': good_path, 'record': rec, 'cfg': rcfg,
                          'tag': kind})
            meta.append({'wm': wm, 'gm': gm, 'learner': li, 'lf': int(lf), 'kind': kind})
        outs = run_tasks(tasks)
        t_roll = time.time() - tc
        # ---- distribute trajectories ----
        stats = defaultdict(list)
        for o, mt in zip(outs, meta):
            st, res = o
            for r in res:
                stats[f'lf{mt["lf"]}_{mt["kind"]}_learner_win'].append(
                    float((r['winner'] == 'wolf') == (mt['lf'] == 0)))
                stats['nights'].append(r['nights'])
                stats['speeches'].append(r['speeches'])
            if st is None:
                continue
            for fi, fac in enumerate(FAC):
                mi = mt['wm'] if fi == 0 else mt['gm']
                if mi is None:
                    continue
                sel = np.flatnonzero(st.arr['fac'] == fi)
                if len(sel):
                    buffers[(mi, fac)].append(st.subset(sel))
        # ---- updates: wolf every cycle, good every ratio_w-th cycle; members in parallel ----
        upd_log = {}
        jobs = []
        for mem in members:
            for fac in FAC:
                if fac == 'good' and cycle % ratio_w != 0:
                    continue
                parts = buffers[(mem.idx, fac)]
                if not parts:
                    continue
                st = FrozenStore.merge(parts)
                buffers[(mem.idx, fac)] = []
                jobs.append({'member': mem.idx, 'fac': fac, 'state': to_np(mem.models[fac].state_dict()),
                             'opt_state': mem.opt_state[fac], 'store': st, 'pcfg': pcfg, 'rcfg': rcfg,
                             'variant': a.variant, 'threads': a.update_threads,
                             'seed': int(rng.integers(1 << 30))})
        for r in upool.map(update_job, jobs, chunksize=1):
            mem = members[r['member']]
            mem.models[r['fac']].load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in r['state'].items()})
            mem.opt_state[r['fac']] = r['opt_state']
            mem.updates[r['fac']] += 1
            upd_log[f'm{r["member"]}_{r["fac"]}'] = r['log']
        t_all = time.time() - tc
        rec_ = {'cycle': cycle, 'time_roll': t_roll, 'time_cycle': t_all,
                'win': {k: float(np.mean(v)) for k, v in stats.items() if k.endswith('learner_win')},
                'n': {k: len(v) for k, v in stats.items() if k.endswith('learner_win')},
                'nights': float(np.mean(stats['nights'])), 'speeches': float(np.mean(stats['speeches'])),
                'updates': upd_log}
        # ---- snapshots for the historical opponent pool ----
        if cycle % pcfg['snapshot_every'] == 0:
            for mem in members:
                p = save_member(mem, hdir, f'h{cycle:04d}')
                history[mem.idx].append((cycle, p['wolf'], p['good']))
                if len(history[mem.idx]) > pcfg['history_keep']:
                    old = history[mem.idx].pop(0)
                    for q in old[1:]:
                        os.remove(q)
        # ---- gate evaluation, model selection ----
        if cycle % pcfg['eval_every'] == 0 or cycle == a.cycles:
            ev = {}
            for mem in members:
                m = eval_gate(mem)
                sc = score(m)
                ev[mem.idx] = {'hit': m['hit'], 'nll': m['target_nll'], 'score': sc}
                if sc > mem.best['score']:
                    mem.best = {'score': sc, 'cycle': cycle, 'metrics': m}
                    save_member(mem, best_dir, f'best_c{cycle:04d}')
            rec_['gate'] = ev
        print(json.dumps({k: v for k, v in rec_.items() if k != 'updates'}), flush=True)
        log_f.write(json.dumps(rec_) + '\n')
        log_f.flush()
        for old in wdir.glob(f'c{cycle - 1:04d}_*.pt'):
            if (cycle - 1) % pcfg['eval_every'] != 0:
                old.unlink()
    pool.close()
    upool.close()
    pool.join()
    upool.join()
    summary = {'best': {m.idx: {'cycle': m.best['cycle'], 'score': m.best['score']} for m in members},
               'final_paths': {m.idx: save_member(m, run, 'final') for m in members}}
    json.dump(summary, open(run / 'summary.json', 'w'), indent=1)
    print('done', summary['best'], flush=True)


if __name__ == '__main__':
    main()
