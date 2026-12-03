"""PPO update step (runs in a worker process so that the population is updated in parallel)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as Fn

from baselines.thinker.selfplay.bc_extra import make_stores
from baselines.thinker.selfplay.model import dist_terms, kl_to_ref, new_model

_BC = {}
_REF = {}


def to_np(sd):
    return {k: v.detach().cpu().numpy() for k, v in sd.items()}


def to_t(sd):
    return {k: torch.from_numpy(np.array(v)) for k, v in sd.items()}


def opt_to_np(osd):
    out = {'param_groups': osd['param_groups'], 'state': {}}
    for i, st in osd['state'].items():
        out['state'][i] = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in st.items()}
    return out


def opt_to_t(osd):
    out = {'param_groups': osd['param_groups'], 'state': {}}
    for i, st in osd['state'].items():
        out['state'][i] = {k: (torch.from_numpy(np.array(v)) if isinstance(v, np.ndarray) else v)
                           for k, v in st.items()}
    return out


def bc_for(variant_name):
    if variant_name not in _BC:
        train, _, _ = make_stores(variant_name)
        arr = train.arr
        d = {}
        for fac in ('wolf', 'good'):
            fsel = (arr['arole'] == 0) if fac == 'wolf' else (arr['arole'] > 0)
            d[fac] = (np.flatnonzero(fsel & (arr['rtype'] == 0)), np.flatnonzero(fsel & (arr['rtype'] > 0)), train)
        _BC[variant_name] = d
    return _BC[variant_name]


def ref_model(variant_name, fac, rcfg):
    key = (variant_name, fac)
    if key not in _REF:
        import pathlib
        m = new_model(rcfg['hidden'], rcfg['speech_hidden'], 0.0, rcfg['dist_mode'])
        p = pathlib.Path(__file__).resolve().parent / 'cache' / f'init_{variant_name}_{fac}.pt'
        m.load_state_dict(torch.load(p, map_location='cpu'))
        _REF[key] = m.eval()
    return _REF[key]


def ppo_update(model, opt, store, bc_parts, pcfg, use_claim, rng, log, ref=None):
    a = store.arr
    n = len(store)
    adv = a['adv']
    a['advn'] = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
    mb = pcfg['minibatch']
    stop = False
    for ep in range(pcfg['epochs']):
        perm = rng.permutation(n)
        for s in range(0, n, mb):
            idx = perm[s:s + mb]
            if len(idx) < 32:
                continue
            b = store.collate(idx)
            advn = torch.from_numpy(a['advn'][idx])
            out = model.forward_ext(b, with_value=True)
            logp, ent = dist_terms(out, b, use_claim)
            ratio = (logp - b['logp_old']).exp()
            surr = torch.min(ratio * advn, ratio.clamp(1 - pcfg['clip'], 1 + pcfg['clip']) * advn)
            pg = -surr.mean()
            vloss = ((out['value'] - b['ret']) ** 2).mean()
            idl = Fn.cross_entropy(out['logits_id'].reshape(-1, 5), b['roles'].reshape(-1))
            loss = pcfg['value_coef'] * vloss + pg - pcfg['entropy'] * ent.mean() + pcfg['id_weight'] * idl
            if pcfg.get('kl_coef', 0) > 0:
                with torch.no_grad():
                    out_ref = ref.forward_ext(b)
                kl_ref = kl_to_ref(out_ref, out, b, use_claim).mean()
                loss = loss + pcfg['kl_coef'] * kl_ref
                log['kl_ref'].append(float(kl_ref.detach()))
            if pcfg['bc_alpha'] > 0:
                half = pcfg['bc_batch'] // 2
                bidx = np.concatenate([bc_parts[0][rng.integers(len(bc_parts[0]), size=half)],
                                       bc_parts[1][rng.integers(len(bc_parts[1]), size=half)]])
                bb = bc_parts[2].collate(bidx)
                lp_bc, _ = dist_terms(model.forward_ext(bb), bb, use_claim)
                loss = loss + pcfg['bc_alpha'] * (-lp_bc.mean())
                log['bc_nll'].append(float(-lp_bc.detach().mean()))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), pcfg['max_grad_norm'])
            opt.step()
            with torch.no_grad():
                kl = float((b['logp_old'] - logp).mean())
                log['pg'].append(float(pg)); log['v'].append(float(vloss)); log['ent'].append(float(ent.mean()))
                log['kl'].append(kl); log['id'].append(float(idl))
                log['clipfrac'].append(float(((ratio - 1).abs() > pcfg['clip']).float().mean()))
            if kl > pcfg['target_kl']:
                stop = True
                break
        if stop:
            break


def update_job(job):
    torch.set_num_threads(job['threads'])
    rcfg, pcfg, fac = job['rcfg'], job['pcfg'], job['fac']
    model = new_model(rcfg['hidden'], rcfg['speech_hidden'], 0.0, rcfg['dist_mode'])
    model.load_state_dict(to_t(job['state']))
    model.eval()
    vp = [p for n, p in model.named_parameters() if n.startswith('value_net')]
    op = [p for n, p in model.named_parameters() if not n.startswith('value_net')]
    opt = torch.optim.Adam([{'params': op, 'lr': pcfg['lr']}, {'params': vp, 'lr': pcfg['value_lr']}])
    if job['opt_state'] is not None:
        opt.load_state_dict(opt_to_t(job['opt_state']))
    rng = np.random.default_rng(job['seed'])
    log = defaultdict(list)
    ref = ref_model(job['variant'], fac, rcfg) if pcfg.get('kl_coef', 0) > 0 else None
    bcp = bc_for(job['variant'])[fac] if pcfg['bc_alpha'] > 0 else None
    ppo_update(model, opt, job['store'], bcp, pcfg, rcfg['claims'], rng, log, ref)
    return {'member': job['member'], 'fac': fac, 'state': to_np(model.state_dict()),
            'opt_state': opt_to_np(opt.state_dict()),
            'log': {k: float(np.mean(v)) for k, v in log.items()} | {'rows': len(job['store'])}}
