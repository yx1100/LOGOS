"""Qwen3-4B-Instruct Listener: speech -> structured language features.

The paper's Listener is a ChatGLM-6B fine-tuned on 260K speech-feature pairs
labelled by GPT-3.5.  That data and the fine-tuning code are not released.  We
therefore run Qwen3-4B-Instruct zero-shot with the paper's extraction schema
(claim / check / save / accuse / defend / vote), and additionally union it with
the deterministic rule parser shipped in this repo (`method/features/rules_acts.py`) to recover
high-precision explicit patterns.  `NOTES.md` records this substitution.

Usage (on GPU server):
  python listener_qwen.py --split dev --max-games 600
  python listener_qwen.py --split conf --max-games 600
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE / 'cache'
ACTIONS = {'claim': {'seer', 'witch', 'hunter', 'villager', 'werewolf'},
           'check': {'wolf', 'good'}, 'save': {None}, 'accuse': {None}, 'defend': {None}, 'vote': {None}}

SYSTEM = ('你是9人狼人杀（3狼人、预言家、女巫、猎人、3平民）的发言解析器。'
          '只记录说话者在这条发言里明确说出的内容，不判断真假、不猜测、不参考其他发言。')
GUIDE = '''输出一个 JSON 对象，键是 acts，值是数组；每个元素为 [动作, 目标座位, 结果]。不要解释，不要用代码块。规则：
- ["claim", null, 身份]：说话者声明自己本人的身份，身份取 seer/witch/hunter/villager/werewolf。假设（如果我是）、否定（我不是）、说别人身份都不算。
- ["check", 座位, "wolf"或"good"]：说话者以预言家身份报告自己验过某人。查杀/验了是狼记 wolf；金水/验了是好人记 good。
- ["save", 座位, null]：说话者以女巫身份报告自己用解药救了谁（银水）。
- ["accuse", 座位, null]：说话者怀疑或想票出某号（是狼、像狼、踩他、打他、出他）。
- ["defend", 座位, null]：说话者认为某号是好人或想保他（好人、白、认他、保他、站边他）。为自己辩解不算。
- ["vote", 座位, null]：说话者明确表示本轮要投某号（投他、票他、归票他、出他）。
只记录 1-9 号，同一条发言的多个行为全部列出，没有则输出空数组。
示例：
发言：[2] 我是预言家，昨晚验了5号是狼，今天大家跟我票5，别分票。 -> {"acts":[["claim",null,"seer"],["check",5,"wolf"],["vote",5,null],["accuse",5,null]]}
发言：[7] 三号是好人，四号像狼，我今天投四号。 -> {"acts":[["defend",3,null],["accuse",4,null],["vote",4,null]]}
发言：[1] 我是女巫，昨晚救了六号，银水是六号，五号是狼。 -> {"acts":[["claim",null,"witch"],["save",6,null],["accuse",5,null]]}
发言：[8] 如果我是预言家，我就验三号；我不是狼，九号是好人。 -> {"acts":[["defend",9,null]]}'''


def clean(acts):
    out = []
    for a in acts if isinstance(acts, list) else []:
        if not (isinstance(a, list) and len(a) == 3 and a[0] in ACTIONS):
            continue
        act, tgt, res = a
        if act == 'claim':
            if tgt is None and res in ACTIONS['claim']:
                out.append(['claim', None, res])
            continue
        try:
            tgt = int(tgt)
        except (TypeError, ValueError):
            continue
        if not 1 <= tgt <= 9:
            continue
        if act == 'check':
            if res in ('wolf', 'good'):
                out.append(['check', tgt, res])
        else:
            out.append([act, tgt, None])
    # dedupe preserving order
    seen, uniq = set(), []
    for a in out:
        t = tuple(a)
        if t not in seen:
            seen.add(t)
            uniq.append(a)
    return uniq


def parse_output(text):
    """Take the first valid JSON object that has an `acts` key or items[0].a."""
    dec = json.JSONDecoder()
    for m in re.finditer(r'\{', text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except Exception:
            continue
        if isinstance(obj, dict):
            if 'acts' in obj:
                return clean(obj['acts'])
            if isinstance(obj.get('items'), list) and obj['items']:
                item = obj['items'][0]
                if isinstance(item, dict) and 'a' in item:
                    return clean(item['a'])
    return None


def speeches(split, max_games=0):
    games = [json.loads(line) for line in open(ROOT / 'data' / 'games.jsonl', encoding='utf-8')]
    games = [g for g in games if g['split'] == split]
    if max_games:
        games = games[:max_games]
    out = []
    for g in games:
        for i, e in enumerate(g['events']):
            if e['kind'] == 'speech' and e.get('seat'):
                out.append({'game_id': g['game_id'], 'event': i, 'seat': int(e['seat']),
                            'text': e['text'].split('] ', 1)[-1] if '] ' in e['text'] else e['text']})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['dev', 'extra', 'conf'])
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--max-games', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-new', type=int, default=200)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    items = speeches(a.split, a.max_games)
    # length-sorted batching reduces padding; restore original order on write
    order = sorted(range(len(items)), key=lambda i: len(items[i]['text']))
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map=a.device, trust_remote_code=True).eval()
    CACHE.mkdir(exist_ok=True)
    out_path = pathlib.Path(a.out or CACHE / f'acts_qwen_{a.split}.jsonl')
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('failed'):
                done.add((r['game_id'], r['event']))
    todo = [i for i in order if (items[i]['game_id'], items[i]['event']) not in done]
    print(f'{a.split}: {len(items)} speeches, {len(todo)} to parse -> {out_path}', flush=True)
    f = open(out_path, 'a', encoding='utf-8')
    t0 = time.time()
    n_done = 0
    for start in range(0, len(todo), a.batch):
        ids = todo[start:start + a.batch]
        prompts = [SYSTEM + '\n' + GUIDE + f"\n待解析发言（说话者是 {items[i]['seat']} 号）：[ {items[i]['seat']} ] " +
                   items[i]['text'] + '\n只输出JSON：' for i in ids]
        texts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for p in prompts]
        enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=2048).to(a.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id, no_repeat_ngram_size=12)
        for j, idx in enumerate(ids):
            raw = tok.decode(out[j][enc['input_ids'].shape[1]:], skip_special_tokens=True)
            acts = parse_output(raw)
            rec = {'game_id': items[idx]['game_id'], 'event': items[idx]['event'],
                   'seat': items[idx]['seat'], 'acts': acts if acts is not None else [],
                   'failed': acts is None, 'raw': raw[:500]}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        f.flush()
        n_done += len(ids)
        if (start // a.batch) % 20 == 0:
            rate = n_done / max(time.time() - t0, 1e-6)
            print(f'  {n_done}/{len(todo)}  {rate:.1f} sp/s  elapsed {time.time()-t0:.0f}s', flush=True)
    f.close()
    print(f'done {n_done} in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
