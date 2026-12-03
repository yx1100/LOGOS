"""Discussor demo: generate short in-character speeches conditioned on the
Decider's action.  Speech is not part of the decision benchmark; this only
demonstrates that the DVM Predictor -> Decider -> Discussor loop runs.
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch

from baselines.dvm.werewolf.dvm_common import ROLE_CN, ROLE_ID, TARGET, history_lines, load_games
from baselines.dvm.werewolf.predict_qwen import call_server
from baselines.dvm.werewolf.train_decider import DVMDecider, build_dataset, load_cache, predict_rows

HERE = Path(__file__).resolve().parent


def discussor_prompt(p, g, action, history):
    role = ROLE_CN[ROLE_ID[g['roles'][str(p['seat'])]]]
    verb = {'vote': '投票放逐', 'witch': '用毒', 'hunter': '开枪带走', 'kill': '夜里刀',
            'check': '查验'}[p['kind']]
    system = ('你是一名狼人杀玩家，正在参与一局 9 人局。请根据公开局势、你的身份和私有信息，'
              '生成一句符合角色立场、能影响其他玩家的发言。不要暴露不该公开的私有信息。')
    user = (f'公开记录：\n{history}\n\n你是 {p["seat"]} 号，身份 {role}。'
            f'你本轮的决定是{verb} {action} 号。请用中文写一段不超过 120 字的发言，'
            '要自然地解释或推动这个决定，不要输出其他内容。')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', default=str(HERE / 'cache/points_eval.json'))
    ap.add_argument('--pred', default=str(HERE / 'cache/pred_eval.jsonl'))
    ap.add_argument('--model', default=str(HERE / 'decider.pt'))
    ap.add_argument('--out', default=str(HERE / 'discussor_samples.json'))
    ap.add_argument('--server', default='http://127.0.0.1:8101')
    ap.add_argument('--n', type=int, default=10)
    args = ap.parse_args()

    points = json.load(open(args.points, encoding='utf-8'))
    games = load_games('conf')
    ckpt = torch.load(args.model, map_location='cpu')
    model = DVMDecider(hidden=ckpt['config']['hidden'], dropout=ckpt['config']['dropout'],
                       use_mlp=ckpt['config'].get('use_mlp', True))
    model.load_state_dict(ckpt['state'])
    rows = build_dataset(points, games, load_cache(args.pred), ckpt['config']['predictor'])
    preds = predict_rows(model, rows)

    # stratified sample across the five decision kinds
    chosen = []
    for kind in ['vote', 'witch', 'hunter', 'kill', 'check']:
        ids = [i for i, p in enumerate(points) if p['kind'] == kind]
        chosen += ids[:max(1, args.n // 5)]
    samples = []
    for i in chosen[:args.n]:
        p = points[i]
        g = games[int(p['gi'])]
        cand = [int(c) for c in p['cand']]
        action = cand[int(np.argmax(preds[i]))]
        messages = discussor_prompt(p, g, action, '\n'.join(history_lines(g, int(p['cut']))))
        resp = call_server(args.server, messages, max_tokens=200, temperature=0.7)
        text = resp['choices'][0]['message']['content'].strip()
        samples.append({'kind': p['kind'], 'gi': p['gi'], 'seat': p['seat'], 'decision': action,
                        'speech': text})
        print(f"{p['kind']} seat {p['seat']} -> {action}: {text[:80]}", flush=True)
    Path(args.out).write_text(json.dumps(samples, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
