"""Online policy-gradient training (GRPO, the critic-free member of the PPO family) for the DVM Predictor.

Policy   : Qwen3-4B-Instruct-2507 + LoRA (q_proj/v_proj, same adapter layout as pref_train.py, so
           batch_predict.py --lora loads the result).
Rollout  : for each prompt (a public-history checkpoint of a training game) sample G completions at
           temperature 1 from the current policy.
Reward   : log-likelihood gain of the true world under the label belief that the evaluation uses,
             reward = ln(10080) - NLL_world( smoothed labels, smooth s, gamma g )      [nats]
           ('seat' mode: fraction of the 9 seats labelled correctly). Unparseable output gets a fixed penalty.
           The reward only uses games of the extra split and dev games 300-599; the evaluation games (conf)
           and the dev calibration games (0-299) are never trained on.
Update   : group-normalised advantage A_i = (r_i - mean) / (std + eps); PPO clipped surrogate
           min(rho A, clip(rho, 1-e, 1+e) A) on tokens, plus k3 KL penalty to the frozen base model
           (LoRA scale 0). With inner_epochs = 1 the ratio rho is 1 and the update is on-policy
           REINFORCE with a group baseline; inner_epochs > 1 re-uses the batch with real clipping.

    python -m baselines._shared.grpo_train --out adapters/dvm_grpo.pt
"""
import argparse, json, math, pathlib, random, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import baselines._shared.common as common
from baselines._shared.belief_checkpoints import game_cuts
from baselines._shared.pref_train import set_lora
from baselines._shared.train_qwen_lora import add_lora, LoRALinear
from baselines.dvm.werewolf.dvm_common import (ROLES_EN, labels_to_probs, load_games, parse_predictor_labels,
                                               predictor_messages)

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = common.WORLDS
SEAT = np.arange(9)[None, :]
PRIOR = common.PRIOR_JOINT


def gold_of(g):
    return {s: ROLES_EN.index(g['roles'][str(s)]) for s in range(1, 10)}


def reward_fn(text, gold, cfg, tw):
    lab = parse_predictor_labels(text)
    if len(lab) == 0:
        return cfg['parse_fail_reward'], 0.0, 0
    seat_acc = sum(lab.get(s) == gold[s] for s in range(1, 10)) / 9.0
    nwolf = sum(v == 0 for v in lab.values())
    if cfg['reward'] == 'seat':
        r = seat_acc if len(lab) == 9 else min(seat_acc, 0.0) + cfg['parse_fail_reward'] * 0.1
        return r, seat_acc, nwolf
    p = labels_to_probs(lab, cfg['reward_smooth'])
    s = cfg['reward_gamma'] * np.log(np.clip(p, 1e-6, None))[SEAT, W].sum(1)
    mx = s.max(); lse = mx + np.log(np.exp(s - mx).sum())
    r = PRIOR - float(lse - s[tw])
    if len(lab) < 9:
        r += cfg['parse_fail_reward'] * 0.1 * (9 - len(lab))
    return r, seat_acc, nwolf


def completion_ids(row, prompt_len, eos_ids):
    out = []
    for t in row[prompt_len:].tolist():
        out.append(t)
        if t in eos_ids:
            break
    return out


@torch.no_grad()
def sample_group(model, tok, prompt_ids, cfg, eos_ids, dev):
    model.eval()
    ids = torch.tensor([prompt_ids], device=dev)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=cfg['temperature'],
                         top_p=cfg['top_p'], top_k=0, max_new_tokens=cfg['max_new_tokens'], num_return_sequences=cfg['group_size'],
                         pad_token_id=tok.pad_token_id, use_cache=True)
    return [completion_ids(out[i], len(prompt_ids), eos_ids) for i in range(out.shape[0])]


@torch.no_grad()
def greedy_texts(model, tok, prompts, cfg, dev, bs=8):
    model.eval(); outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    tok.padding_side = 'left'
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]; mx = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), mx), tok.pad_token_id, device=dev); att = torch.zeros_like(ids)
        for j, i in enumerate(idx):
            ids[j, mx - len(prompts[i]):] = torch.tensor(prompts[i], device=dev); att[j, mx - len(prompts[i]):] = 1
        o = model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=cfg['max_new_tokens'],
                           pad_token_id=tok.pad_token_id, use_cache=True)
        for j, i in enumerate(idx):
            outs[i] = tok.decode(o[j, mx:], skip_special_tokens=True)
    return outs


def token_logps(model, prompt_ids, comps, dev):
    """log pi(token) of each completion token, (B, Lmax) with mask; prompt shared by the batch."""
    P = len(prompt_ids); L = max(len(c) for c in comps); B = len(comps)
    ids = torch.zeros((B, P + L), dtype=torch.long, device=dev); att = torch.zeros_like(ids)
    for i, c in enumerate(comps):
        ids[i, :P] = torch.tensor(prompt_ids, device=dev); ids[i, P:P + len(c)] = torch.tensor(c, device=dev); att[i, :P + len(c)] = 1
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, P - 1:P + L - 1]
    logits = model.lm_head(h).float()
    lp = torch.log_softmax(logits, -1).gather(2, ids[:, P:P + L, None])[..., 0]
    mask = att[:, P:P + L].float()
    return lp, mask


def main():
    design = json.load(open(ROOT / 'design.json', encoding='utf-8'))['dvm_predictor_rl']
    g = design['grpo']
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=design['model'])
    ap.add_argument('--rank', type=int, default=design['lora_rank'])
    for k in ('group_size', 'prompts_per_update', 'updates', 'max_new_tokens', 'max_prompt_tokens', 'inner_epochs', 'micro_batch', 'seed'):
        ap.add_argument('--' + k.replace('_', '-'), type=int, default=g[k])
    for k in ('lr', 'kl_beta', 'temperature', 'top_p', 'clip_eps', 'reward_smooth', 'reward_gamma', 'parse_fail_reward'):
        ap.add_argument('--' + k.replace('_', '-'), type=float, default=g[k])
    ap.add_argument('--reward', choices=['world', 'seat'], default=g['reward'])
    ap.add_argument('--save-every', type=int, default=g.get('save_every', 25))
    ap.add_argument('--dump-samples', default=None, help='jsonl with the sampled completions of every rollout')
    ap.add_argument('--init', default=None, help='continue from an adapter')
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in ('group_size', 'prompts_per_update', 'updates', 'max_new_tokens', 'max_prompt_tokens',
           'inner_epochs', 'micro_batch', 'lr', 'kl_beta', 'temperature', 'top_p', 'clip_eps', 'reward', 'reward_smooth',
           'reward_gamma', 'parse_fail_reward')}
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=dev, trust_remote_code=True)
    for p in model.parameters():
        p.requires_grad = False
    add_lora(model, a.rank)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.base_scale = m.scale
    if a.init:
        ck = torch.load(a.init, map_location='cpu'); model.load_state_dict(ck['state'], strict=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads(); model.config.use_cache = True
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    eos_ids = {tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')}

    # training prompts: extra (all) + dev games 300-599; monitor prompts: dev games 0-299
    extra, devg = load_games('extra'), load_games('dev')
    pool = [('extra', gi, c) for gi in range(len(extra)) for c in game_cuts(extra[gi])]
    pool += [('dev', gi, c) for gi in range(300, min(600, len(devg))) for c in game_cuts(devg[gi])]
    random.shuffle(pool)
    mon_pool = [('dev', gi, c) for gi in range(0, 300) for c in game_cuts(devg[gi])]
    random.Random(1).shuffle(mon_pool); mon_pool = mon_pool[:design['grpo']['monitor']['n_checkpoints']]
    games = {'extra': extra, 'dev': devg}

    def prompt_of(sp, gi, c):
        t = tok.apply_chat_template(predictor_messages(games[sp][gi], c), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok(t, add_special_tokens=False).input_ids

    mon_prompts = [prompt_of(*k) for k in mon_pool]
    mon_gold = [gold_of(games[k[0]][k[1]]) for k in mon_pool]
    mon_tw = [common.WORLD_INDEX[tuple(gd[s] for s in range(1, 10))] for gd in mon_gold]

    def monitor(step):
        txt = greedy_texts(model, tok, mon_prompts, cfg, dev)
        rs = [reward_fn(t, gd, {**cfg, 'reward': 'world'}, tw) for t, gd, tw in zip(txt, mon_gold, mon_tw)]
        print(f'[monitor step {step}] world_reward {np.mean([r[0] for r in rs]):.4f} seat_acc {np.mean([r[1] for r in rs]):.4f} '
              f'wolves {np.mean([r[2] for r in rs]):.2f}', flush=True)

    def save(path):
        torch.save({'state': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, 'rank': a.rank,
                    'model': a.model, 'cfg': cfg}, path)

    dump = open(a.dump_samples, 'a', encoding='utf-8') if a.dump_samples else None
    t0 = time.time(); ptr = 0; hist = []
    monitor(0)
    for step in range(1, a.updates + 1):
        batch = []
        while len(batch) < a.prompts_per_update:
            sp, gi, c = pool[ptr % len(pool)]; ptr += 1
            pid = prompt_of(sp, gi, c)
            if len(pid) > a.max_prompt_tokens:
                continue
            gd = gold_of(games[sp][gi]); tw = common.WORLD_INDEX[tuple(gd[s] for s in range(1, 10))]
            comps = sample_group(model, tok, pid, cfg, eos_ids, dev)
            texts = [tok.decode(x, skip_special_tokens=True) for x in comps]
            rs = [reward_fn(t, gd, cfg, tw) for t in texts]
            r = np.array([x[0] for x in rs]); adv = (r - r.mean()) / (r.std() + 1e-4) if r.std() > 1e-6 else np.zeros_like(r)
            batch.append((pid, comps, adv, r))
            hist.append((float(r.mean()), float(np.mean([x[1] for x in rs])), float(np.mean([x[2] for x in rs]))))
            if dump:
                dump.write(json.dumps({'split': sp, 'gi': gi, 'cut': c, 'samples': texts, 'rewards': r.tolist()}, ensure_ascii=False) + '\n'); dump.flush()
        # old log-probs (for inner_epochs > 1) and reference log-probs
        work = []
        for pid, comps, adv, r in batch:
            if np.abs(adv).sum() == 0:
                continue
            ref_lp = []; old_lp = []
            with torch.no_grad():
                for k in range(0, len(comps), a.micro_batch):
                    sub = comps[k:k + a.micro_batch]
                    set_lora(model, False); lp, _ = token_logps(model, pid, sub, dev); ref_lp.append(lp); set_lora(model, True)
                    if a.inner_epochs > 1:
                        model.eval(); lp2, _ = token_logps(model, pid, sub, dev); old_lp.append(lp2)
            work.append((pid, comps, adv, ref_lp, old_lp))
        n_seq = sum(len(w[1]) for w in work)
        kl_sum = 0.0; kl_n = 0
        model.train()
        for ep in range(a.inner_epochs):
            opt.zero_grad()
            for pid, comps, adv, ref_lp, old_lp in work:
                for bi, k in enumerate(range(0, len(comps), a.micro_batch)):
                    sub = comps[k:k + a.micro_batch]
                    A = torch.tensor(adv[k:k + a.micro_batch], device=dev, dtype=torch.float32)[:, None]
                    lp, mask = token_logps(model, pid, sub, dev)
                    pad = lp.shape[1] - ref_lp[bi].shape[1]
                    ref = F.pad(ref_lp[bi], (0, pad)) if pad > 0 else ref_lp[bi]
                    old = (F.pad(old_lp[bi], (0, pad)) if pad > 0 else old_lp[bi]) if old_lp else lp.detach()
                    rho = torch.exp(lp - old)
                    surr = torch.minimum(rho * A, torch.clamp(rho, 1 - a.clip_eps, 1 + a.clip_eps) * A)
                    d = ref - lp
                    kl = torch.exp(d) - d - 1
                    per_tok = -surr + a.kl_beta * kl
                    loss = ((per_tok * mask).sum(1) / mask.sum(1)).sum() / n_seq
                    loss.backward()
                    kl_sum += float((kl * mask).sum()); kl_n += float(mask.sum())
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
        h = hist[-a.prompts_per_update:]
        print(f'upd {step}/{a.updates}  reward {np.mean([x[0] for x in h]):.3f}  seat_acc {np.mean([x[1] for x in h]):.3f}  wolves {np.mean([x[2] for x in h]):.2f}  '
              f'kl {kl_sum / max(kl_n, 1):.4f}  active_groups {len(work)}/{len(batch)}  {time.time() - t0:.0f}s', flush=True)
        if step % a.save_every == 0 or step == a.updates:
            stem = pathlib.Path(a.out)
            save(stem.with_name(f'{stem.stem}_step{step}{stem.suffix}'))
        if step % design['grpo']['monitor']['every'] == 0:
            monitor(step)
    save(a.out)
    print('saved', a.out, 'elapsed', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
