"""KTO stage for MaKTO-Werewolf, reduced scale, on FanLang-9 decision points.

MaKTO trains the policy with KTO on per-decision good/bad labels collected from self-play. FanLang-9 has no
simulator, so the labels come from the corpus: on dev games 0-299 (never used for evaluation or the
gate), each candidate action at a decision point is desirable iff the chosen seat's true role is in the
decision's target role set (decision_eval.TARGET: wolf for vote/witch/hunter/check, god roles for kill).
The action is a single seat-digit token, so one forward pass gives every candidate's log-probability and
all candidates of a point enter the loss together.

    KTO loss per candidate:  1 - sigmoid(beta * (r - z0))  desirable,   1 - sigmoid(beta * (z0 - r))  undesirable
    r = log pi(c|x) - log pi_ref(c|x),  z0 = max(0, mean r over the step's candidates)  (detached)

Reference = base Qwen3-4B-Instruct-2507 (LoRA scale 0).

    python -m baselines.makto.werewolf_makto_marbo.train_kto --out kto_adapter.pt
"""
import argparse, json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import baselines._shared.decision_eval as decision_eval
from baselines._shared.pref_train import set_lora
from baselines._shared.train_qwen_lora import add_lora, LoRALinear
from baselines.dvm.werewolf.dvm_common import load_games
from baselines.makto.werewolf_makto_marbo.makto_policy import format_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--points', default='baselines/dvm/werewolf/cache/points_train_dev300.json')
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--max-len', type=int, default=9000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda:0'
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map=dev, trust_remote_code=True)
    for p in model.parameters():
        p.requires_grad = False
    add_lora(model, a.rank)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.base_scale = m.scale
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads(); model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    digit = {c: tok.encode(str(c), add_special_tokens=False)[0] for c in range(1, 10)}
    games = load_games('dev'); points = json.load(open(a.points, encoding='utf-8'))
    items = []
    for p in points:
        g = games[int(p['gi'])]
        system, user, _, cand = format_prompt(g, p)
        text = tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tgt = decision_eval.TARGET[p['kind']]
        lab = [1 if g['roles'][str(c)] in [decision_eval.ROLES[t] if isinstance(t, int) else t for t in tgt] else 0 for c in cand]
        if 0 < sum(lab) < len(lab):
            items.append((text, [int(c) for c in cand], lab))
    print('training points with both labels:', len(items), 'of', len(points), flush=True)
    model.train(); t0 = time.time(); done = 0; hist = []
    for ep in range(a.epochs):
        random.shuffle(items)
        for text, cand, lab in items:
            ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids
            if ids.shape[1] > a.max_len:
                continue
            ids = ids.to(dev)
            idx = torch.tensor([digit[c] for c in cand], device=dev)
            with torch.no_grad():
                set_lora(model, False); ref = torch.log_softmax(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1)[idx]; set_lora(model, True)
            pol = torch.log_softmax(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1)[idx]
            r = pol - ref
            z0 = r.detach().mean().clamp_min(0.0)
            y = torch.tensor(lab, device=dev, dtype=torch.bool)
            v = torch.where(y, torch.sigmoid(a.beta * (r - z0)), torch.sigmoid(a.beta * (z0 - r)))
            loss = (1 - v).mean()
            (loss / a.accum).backward(); done += 1
            hist.append((float(loss), float(((r > r.mean()) == y).float().mean())))
            if done % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
            if done % 100 == 0:
                s = hist[-100:]
                print(f'ep {ep} ex {done}  loss {sum(x[0] for x in s)/len(s):.4f}  rank-acc {sum(x[1] for x in s)/len(s):.3f}  {time.time()-t0:.0f}s', flush=True)
    torch.save({'state': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, 'rank': a.rank, 'model': a.model}, a.out)
    print('saved', a.out, 'steps', done, 'elapsed', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
