"""Minimal Presenter: Thinker instruction -> Qwen3-4B speech, with rule filter.

The decision benchmark does not score generated speeches, so this module is
demonstrated qualitatively on a few decision points (see presenter_demo.jsonl)
rather than folded into result.json.  It completes the paper pipeline
Listener -> Thinker -> Presenter.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.run_thinker import infer, load_model
from baselines.thinker.werewolf.thinker_common import ROLE_CN, ROLE_ID
from baselines.thinker.werewolf.train_thinker import load_arrays

HERE = pathlib.Path(__file__).resolve().parent

SYSTEM = ('你是9人狼人杀玩家。请严格遵循给定的【策略指令】，结合公开记录生成一条自然的狼人杀发言。'
          '不要输出任何分析、括号说明或舞台指示，只输出发言正文。')


def build_instruction(point, game, action_probs, id_probs):
    cand = [int(c) for c in point['cand']]
    order = np.argsort([-action_probs[i] for i in range(len(cand))])
    top = cand[order[0]]
    rows = []
    for c in cand:
        j = c - 1
        role = int(np.argmax(id_probs[j]))
        rows.append((c, ROLE_CN[role], float(id_probs[j, role])))
    rows.sort(key=lambda x: -x[2])
    role_self = ROLE_CN[ROLE_ID[game['roles'][str(point['seat'])]]]
    act = {'vote': '投票给', 'witch': '用毒药毒', 'hunter': '开枪带走',
           'kill': '夜里刀', 'check': '查验'}[point['kind']]
    lines = [f'【身份判断】你是 {point["seat"]} 号，真实身份 {role_self}。',
             '【你认为的身份】' + '；'.join(f'{c}号 {r}({p:.0%})' for c, r, p in rows[:4]),
             f'【本轮行动】{act} {top} 号。']
    if point['kind'] == 'vote':
        lines.append(f'【发言要点】解释你为什么怀疑 {top} 号，并号召大家跟票；不要暴露自己的狼人身份（如果你是狼）。')
    elif point['kind'] == 'check':
        lines.append(f'【发言要点】以预言家口吻报告你今晚要查验 {top} 号，并给出理由。')
    elif point['kind'] == 'kill':
        lines.append(f'【发言要点】作为狼人，白天伪装成好人，暗示 {top} 号可疑，不要承认狼人身份。')
    else:
        lines.append(f'【发言要点】结合局势说明你的行动理由。')
    return '\n'.join(lines)


def rule_filter(speech, role_self, instruction):
    if role_self != 'Werewolf' and re.search(r'我(?:就)?是(?:一张|个|张)?狼', speech):
        return False, 'non-wolf claimed wolf'
    if role_self == 'Werewolf' and re.search(r'我(?:就)?是(?:一张|个|张)?狼', speech):
        return False, 'wolf revealed self'
    if '我是' in speech and role_self != 'Werewolf':
        # allow the true role or a claim consistent with the instruction; reject obvious cross-role claims
        claims = re.findall(r'我是(?:一张|个|张)?(预言家|女巫|猎人|平民|村民|狼人|狼)', speech)
        if claims and claims[0] != role_self:
            return False, f'role claim mismatch: {claims[0]} vs {role_self}'
    return True, 'ok'


def generate(model, tok, prompt, device):
    text = tok.apply_chat_template([{'role': 'system', 'content': SYSTEM},
                                    {'role': 'user', 'content': prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors='pt', truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=220, do_sample=False,
                             pad_token_id=tok.eos_token_id, no_repeat_ngram_size=8)
    return tok.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--listener', default='rule')
    ap.add_argument('--prefix', default='rule_best')
    ap.add_argument('--report', default='rule_best_train_report.json')
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    arrays = load_arrays(a.listener)['eval']
    points, games = get_points('eval')
    report = json.loads((HERE / a.report).read_text(encoding='utf-8'))
    cfg = report['best_configs']
    models = {f: load_model(a.prefix, f, cfg[f]) for f in ('good', 'wolf')}
    # select first n vote points (all-villager decisions)
    idx = [i for i, p in enumerate(points) if p['kind'] == 'vote'][:a.n]
    kind = arrays['kind_id']
    preds = {}
    idpreds = {}
    for faction, mask in (('wolf', kind == 3), ('good', kind != 3)):
        sub = [i for i in idx if mask[i]]
        if sub:
            sc, idp = infer(models[faction], arrays, sub)
            for j, s, ip in zip(sub, sc, idp):
                preds[j] = s
                idpreds[j] = ip
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=a.device,
                                                 trust_remote_code=True).eval()
    out = open(HERE / 'presenter_demo.jsonl', 'w', encoding='utf-8')
    for i in idx:
        p = points[i]
        g = games[p['gi']]
        instr = build_instruction(p, g, preds[i], idpreds[i])
        history = ''.join(e['text'] + '\n' for e in g['events'][:p['cut'] + 1])[-3000:]
        prompt = f'公开记录（截至当前）：\n{history}\n\n{instr}\n\n请输出你的发言：'
        role_self = ROLE_CN[ROLE_ID[g['roles'][str(p['seat'])]]]
        speech, ok, why = '', False, ''
        for attempt in range(3):
            speech = generate(model, tok, prompt, a.device)
            ok, why = rule_filter(speech, role_self, instr)
            if ok:
                break
        rec = {'game_id': p['game_id'], 'seat': p['seat'], 'kind': p['kind'], 'day': p['day'],
               'role': role_self, 'instruction': instr, 'speech': speech,
               'filter_ok': ok, 'filter_reason': why}
        out.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(json.dumps({k: rec[k] for k in ('seat', 'kind', 'role', 'filter_ok')}, ensure_ascii=False))
    out.close()
    print('wrote', HERE / 'presenter_demo.jsonl')


if __name__ == '__main__':
    main()
