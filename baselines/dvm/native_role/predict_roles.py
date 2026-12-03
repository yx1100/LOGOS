"""Run the DVM Predictor (local Qwen3-4B) on xgame release points; cache parsed role distributions."""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from baselines.dvm.native_role.role_prompts import messages, parse_dist, parse_mafia_prob, parse_top1, ROLES

MODEL = os.environ.get('QWEN_PATH', os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))


def load_games(dataset, root):
    return [json.loads(l) for l in open(f'{root}/data/xgame_{dataset}.jsonl', encoding='utf-8')]


def select_points(games, dataset, mode):
    """Return list of (gi, game_id, rel_idx, event_idx)."""
    out = []
    for gi, g in enumerate(games):
        rel = [i for i, e in enumerate(g['events']) if e['release']]
        if mode == 'all':
            sel = rel
        elif mode == 'roundend':
            # last release point of each round
            last = {}
            for k, i in enumerate(rel):
                last[g['events'][i].get('round', 0)] = (k, i)
            sel = [i for _, i in [last[r] for r in sorted(last)]]
        elif mode == 'structural':
            sel = [i for i in rel if g['events'][i]['kind'] != 'speech']
        else:
            raise ValueError(mode)
        for k, i in enumerate(rel):
            if i in set(sel):
                out.append((gi, g['game_id'], k, i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['avalon', 'mafia'])
    ap.add_argument('--style', default='dist_guided', choices=['dist', 'dist_guided', 'top1', 'top1_guided'])
    ap.add_argument('--points', default='all', choices=['all', 'roundend', 'structural'])
    ap.add_argument('--root', default=os.path.dirname(__file__))
    ap.add_argument('--out', default=None)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max-new', type=int, default=0)
    args = ap.parse_args()
    games = load_games(args.dataset, args.root)
    items = select_points(games, args.dataset, args.points)
    out_path = args.out or f'{args.root}/cache/pred_{args.dataset}_{args.style}_{args.points}.jsonl'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding='utf-8'):
            try:
                r = json.loads(line)
                done.add((r['game_id'], r['rel']))
            except Exception:
                pass
    todo = [x for x in items if (x[1], x[2]) not in done]
    print(f'{args.dataset} {args.style} {args.points}: {len(items)} points, {len(done)} cached, {len(todo)} to run', flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda:0',
                                                 trust_remote_code=True, attn_implementation='sdpa').eval()
    max_new = args.max_new or (320 if args.style.startswith('dist') else 160 if args.dataset == 'mafia' else 150)
    # build prompts, sort by size to reduce padding, keep keys
    built = []
    for gi, gid, rel, ev in todo:
        msgs = messages(games[gi], ev, args.dataset, args.style)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        built.append((len(text), gi, gid, rel, ev, text))
    built.sort()
    t0 = time.time()
    f = open(out_path, 'a', encoding='utf-8')
    total = len(built)
    for b in range(0, total, args.batch):
        chunk = built[b:b + args.batch]
        enc = tok([x[5] for x in chunk], return_tensors='pt', padding=True).to('cuda')
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        for k, (_, gi, gid, rel, ev, _) in enumerate(chunk):
            txt = tok.decode(out[k][enc.input_ids.shape[1]:], skip_special_tokens=True)
            g = games[gi]
            n = g['n']
            if args.dataset == 'mafia':
                probs = parse_mafia_prob(txt, n)
                rec = {'game_id': gid, 'rel': rel, 'cut': ev, 'raw': txt, 'mafia_prob': {str(s): p for s, p in probs.items()}}
            elif args.style.startswith('dist'):
                dist = parse_dist(txt, n, ROLES[args.dataset])
                rec = {'game_id': gid, 'rel': rel, 'cut': ev, 'raw': txt,
                       'dist': {str(s): [float(x) for x in p] for s, p in dist.items()}}
            else:
                dist = parse_top1(txt, n, ROLES[args.dataset])
                rec = {'game_id': gid, 'rel': rel, 'cut': ev, 'raw': txt,
                       'dist': {str(s): [float(x) for x in p] for s, p in dist.items()}}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        f.flush()
        print(f'{b + len(chunk)}/{total} elapsed {time.time() - t0:.1f}s', flush=True)
    f.close()


if __name__ == '__main__':
    main()
