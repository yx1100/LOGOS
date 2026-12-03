"""Wu et al. (2024) 在 FanLang-9 上的推理评测协议：平民视角，每天首轮放逐投票前，
投给最可能的狼，并指认预言家、女巫、猎人。确认集前 300 局，每个投了有效票的平民算一个评测点。

  instances()        评测点：(对局, 天, 平民座位, 决策前最后一个释放点, 可投座位)
  prompt(inst, cot)  大模型提示：系统提示固定在前，公共记录其次，视角与可投座位放在最后，
                     同一轮的几名平民共享前缀，便于缓存
  model_answers()    信念模型的回答：以「本人是平民」为条件，投 P(狼) 最大的可投座位，
                     三个神职各取其余座位里该身份概率最大的
  score(answers)     投狼命中率与三个神职的识别率；另报人类平民实际投票的命中率

用法：
    python -m method.wu_protocol.wu_eval model                         # 只算信念模型（不调 API）
    zsh -ic 'python -m method.wu_protocol.wu_eval run flash --cap 10'  # 调大模型：flash | flash_cot | pro
    python -m method.wu_protocol.wu_eval score                         # 汇总所有已有结果
"""
import argparse, json, os, pathlib, re, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import torch

from method.data_pipeline.build_dataset import vote_rounds
from method.decision_probes.decide import Budget, API_URL, PRICES

HERE = pathlib.Path(__file__).parents[2]
N_GAMES = 300
CONFIGS = {'flash': ('deepseek-flash', False), 'flash_cot': ('deepseek-flash', True), 'pro': ('deepseek-v4-pro', False)}

SYSTEM = ('你在一局 9 人狼人杀里扮演一名平民。身份配额：狼人 3、预言家 1、女巫 1、猎人 1、平民 3。'
          '每晚狼人刀一人；预言家每晚查验一人是否为狼；女巫有一瓶解药和一瓶毒药；猎人出局时可开枪带走一人。'
          '白天依次发言后投票放逐一人，平票则进入 PK。发言是语音转写，可能有错字。\n'
          '根据公开记录判断场上身份，并决定本轮投票。')
TASK = ('只输出一行 JSON：{"vote": 座位号, "seer": 座位号, "witch": 座位号, "hunter": 座位号}。'
        'vote 必须是给出的可投座位之一；seer、witch、hunter 是你判断最可能拥有该身份的其他玩家（不能是你自己）。')
TASK_COT = ('先用不超过 200 字写出你的推理，最后一行只输出 JSON：{"vote": 座位号, "seer": 座位号, "witch": 座位号, "hunter": 座位号}。'
            'vote 必须是给出的可投座位之一；seer、witch、hunter 是你判断最可能拥有该身份的其他玩家（不能是你自己）。')


def games():
    return [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8'))
            if g['split'] == 'conf'][:N_GAMES]


def instances():
    out = []
    for gi, g in enumerate(games()):
        roles = {int(s): x for s, x in g['roles'].items()}
        rel = [i for i, e in enumerate(g['events']) if e['release']]
        for v in vote_rounds(g):
            if v['pk'] or v['r0'] < 1:
                continue
            for k, t in sorted(v['pattern'].items()):
                if roles[k] == 'Villager' and isinstance(t, int) and 0 < t != k:
                    out.append({'gi': gi, 'game_id': g['game_id'], 'day': v['day'], 'seat': k, 'point': v['r0'] - 1,
                                'event': rel[v['r0'] - 1], 'cand': sorted(c for c in v['legal'] if c != k), 'human': t})
    return out


def prompt(inst, g, cot=False):
    history = ''.join(e['text'] + '\n' for e in g['events'][:inst['event'] + 1])
    user = (history + f"\n你是 {inst['seat']} 号，身份平民。现在是第 {inst['day']} 天的放逐投票，"
            f"可投的座位：{'、'.join(str(c) for c in inst['cand'])}。")
    return SYSTEM + '\n' + (TASK_COT if cot else TASK), user


def parse(text, inst):
    m = re.findall(r'\{[^{}]*\}', text or '')
    if not m:
        return None
    try:
        d = json.loads(m[-1])
        ans = {k: int(d[k]) for k in ('vote', 'seer', 'witch', 'hunter')}
    except (ValueError, KeyError, TypeError):
        return None
    if ans['vote'] not in inst['cand']:
        ans['vote'] = None
    for k in ('seer', 'witch', 'hunter'):
        if not (1 <= ans[k] <= 9) or ans[k] == inst['seat']:
            ans[k] = None
    return ans


def call(system, user, key, budget, model, cot):
    if budget.cny >= budget.cap:
        raise RuntimeError('budget')
    body = {'model': model, 'temperature': 0.0, 'max_tokens': 700 if cot else 60, 'thinking': {'type': 'disabled'},
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    req = urllib.request.Request(API_URL, json.dumps(body, ensure_ascii=False).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                p = json.load(r)
            budget.charge(p.get('usage', {}))
            return p['choices'][0]['message']['content']
        except urllib.error.HTTPError as e:
            if e.code == 402:
                raise RuntimeError('balance')
            if e.code < 500 and e.code != 429:
                return None
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    return None


def run(config, cap, workers):
    model, cot = CONFIGS[config]
    key = os.environ['DEEPSEEK_API_KEY']
    out = HERE / f'results/06_wu_protocol/wu_{config}.jsonl'
    done = {(json.loads(l)['game_id'], json.loads(l)['day'], json.loads(l)['seat']) for l in open(out, encoding='utf-8')} if out.exists() else set()
    gs = games(); insts = [i for i in instances() if (i['game_id'], i['day'], i['seat']) not in done]
    # 同一局的评测点按天、按座位串行（后一次命中前一次留下的公共前缀：同一轮共享当天记录，
    # 下一天的记录又以前一天为前缀），不同对局之间并发
    rounds = {}
    for i in insts:
        rounds.setdefault(i['game_id'], []).append(i)
    budget, lock = Budget(cap, True, PRICES[model]), threading.Lock()
    print(f'{config}: {len(insts)} 个评测点，{len(rounds)} 局', flush=True)

    def one_round(items):
        res = []
        for i in items:
            system, user = prompt(i, gs[i['gi']], cot)
            text = call(system, user, key, budget, model, cot)
            res.append({**i, 'text': text, 'answer': parse(text, i)})
        return res
    with open(out, 'a', encoding='utf-8') as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one_round, items) for items in rounds.values()]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                res = fu.result()
            except RuntimeError as e:
                print(f'停止：{e}', flush=True); ex.shutdown(wait=False, cancel_futures=True); break
            with lock:
                for r in res:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
                f.flush()
            if n % 50 == 0:
                print(f'  {n}/{len(futs)} 局  按高峰价记 {budget.cny:.2f} 元', flush=True)
    hit = budget.hit / budget.prompt if budget.prompt else 0
    print(f'完成：{budget.calls} 次调用，按高峰价记 {budget.cny:.2f} 元，缓存命中 {hit:.1%} -> {out}')


def model_answers(ckpts, feats, acts):
    """信念模型在同一批评测点上的回答（多个种子各答一遍）。"""
    import method.evaluation.eval_c1 as eval_c1
    d = np.load(feats); a = np.load(acts); idx = d['index']
    keep = idx[:, 0] < N_GAMES
    row = {(int(g), int(p)): i for i, (g, p) in enumerate(idx[keep][:, :2])}
    W = eval_c1.W
    runs = []
    for c in ckpts:
        post = torch.softmax(eval_c1.slb_scores(c, d, a, keep), -1)
        ans = []
        for i in instances():
            q = post[row[(i['gi'], i['point'])]] * (W[:, i['seat'] - 1] == 4)
            marg = (q[:, None, None] * torch.nn.functional.one_hot(W, 5)).sum(0)   # (9, 5)，未归一化不影响 argmax
            others = [s for s in range(1, 10) if s != i['seat']]
            ans.append({'vote': max(i['cand'], key=lambda s: float(marg[s - 1, 0])),
                        **{r: max(others, key=lambda s: float(marg[s - 1, ri])) for r, ri in (('seer', 1), ('witch', 2), ('hunter', 3))}})
        runs.append(ans)
    return runs


def score(answers):
    gs = games(); insts = instances()
    roles = [{int(s): x for s, x in gs[i['gi']]['roles'].items()} for i in insts]
    res = {}
    res['vote'] = float(np.mean([a is not None and a['vote'] is not None and ro[a['vote']] == 'Werewolf' for a, ro in zip(answers, roles)]))
    for r, name in (('seer', 'Seer'), ('witch', 'Witch'), ('hunter', 'Hunter')):
        res[r] = float(np.mean([a is not None and a[r] is not None and ro[a[r]] == name for a, ro in zip(answers, roles)]))
    res['invalid'] = float(np.mean([a is None or a['vote'] is None for a in answers]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['model', 'run', 'score'])
    ap.add_argument('config', nargs='?', choices=list(CONFIGS))
    ap.add_argument('--cap', type=float, default=0)
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    if a.cmd == 'run':
        assert a.config and a.cap > 0, '要给 config 与 --cap'
        run(a.config, a.cap, a.workers)
        return
    insts = instances()
    roles = [{int(s): x for s, x in g['roles'].items()} for g in [games()[i['gi']] for i in insts]]
    table = {'n': len(insts), 'human_vote': float(np.mean([ro[i['human']] == 'Werewolf' for i, ro in zip(insts, roles)]))}
    import method.evaluation.eval_c1 as eval_c1
    runs = model_answers([HERE / eval_c1.MAIN['ckpt'].format(s) for s in range(3)], HERE / eval_c1.MAIN['feats'], HERE / eval_c1.MAIN['acts'])
    per = [score(r) for r in runs]
    table['belief_model'] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    if a.cmd == 'score':
        for c in CONFIGS:
            f = HERE / f'results/06_wu_protocol/wu_{c}.jsonl'
            if f.exists():
                got = {(r['game_id'], r['day'], r['seat']): r['answer'] for r in map(json.loads, open(f, encoding='utf-8'))}
                table[c] = score([got.get((i['game_id'], i['day'], i['seat'])) for i in insts])
    print(json.dumps(table, ensure_ascii=False, indent=1))
    (HERE / 'results/06_wu_protocol/wu_eval.json').write_text(json.dumps(table, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
