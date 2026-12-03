"""主模型 full_e2e4 的信念注入类对照，经 OpenAI 兼容接口重跑（采样/单次输出模式）。

原决策基准里把信念写进提示的条件（信念表、BSE、指向）读的是旧主模型 prefc 的信念，且调用官方 deepseek-flash。
这里在同一批评测决策点（确认集前 300 局）上，用主模型 full_e2e4（含座位视图软私有项，与融合同一信念）重新生成信念表与建议座位，
并在同一个模型上重跑 plain、table、pointer、bse 四个条件，使条件之间可比。

差别（写论文时要说明）：无 logprobs 接口模式下，所以只取温度 0 的单次输出作为选择，没有候选分布；
它与官方 deepseek-flash 的选择并不完全一致（抽样核对 100 点，一致率 0.74），所以本表的 plain 与主决策表里官方 plain 的命中率不能混比。

    python -m method.decision.dgi_magpie points            # 生成评测点的新信念 → results/05_decision/dgi_points_e2e4.json
    python -m method.decision.dgi_magpie run [--workers 12] [--limit N]
    python -m method.decision.dgi_magpie eval              # → results/05_decision/dgi_magpie_eval.json
"""
import argparse, json, os, pathlib, sys, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
import method.decision.dgi as dgi
import method.evaluation.eval_c1 as eval_c1

API_BASE = os.environ.get('OPENAI_BASE_URL', 'https://api.deepseek.com/v1').rstrip('/')
URL = os.environ.get('LLM_API_URL', f'{API_BASE}/chat/completions')
API_KEY = os.environ.get('OPENAI_API_KEY', os.environ.get('DEEPSEEK_API_KEY', ''))
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
CONDS = ['plain', 'table', 'pointer', 'bse']
POINTS = HERE / 'results/05_decision/dgi_points_e2e4.json'
CALLS = HERE / 'results/05_decision/dgi_calls_magpie.jsonl'
OUT = HERE / 'results/05_decision/dgi_magpie_eval.json'


def build_points():
    ev, _ = dgi.load_points()
    calls = {}
    for l in open(dgi.CALLS, encoding='utf-8'):
        r = json.loads(l)
        if r['cond'] == 'plain' and r['set'] == 'eval':
            calls[r['key']] = r
    ev = [p for p in ev if dgi.ckey(p, 'plain', 'eval') in calls]
    feats = np.load(HERE / 'data/men08v3_conf_1100.npz'); acts = np.load(HERE / eval_c1.MAIN['acts'])
    idx = feats['index']; row = {(int(g), int(q)): i for i, (g, q) in enumerate(idx[:, :2])}
    keep = np.zeros(len(idx), bool)
    for p in ev:
        keep[row[(p['gi'], p['point'])]] = True
    at = {k: j for j, k in enumerate(np.flatnonzero(keep))}
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / eval_c1.MAIN['ckpt'].format(s), feats, acts, keep), -1) for s in range(3)) / 3
    from method.belief.seat_view import SeatHead, hard_mask
    sh = SeatHead().to(post.device); sh.load_state_dict(torch.load(HERE / eval_c1.MAIN['seat_head'], map_location=post.device)); sh.eval()
    priv = np.load(HERE / 'data/priv_conf_1100.npz'); assert (priv['index'][:, :2] == idx[:, :2]).all()
    K = torch.tensor(priv['K'][keep], device=post.device); own = torch.tensor(priv['own'][keep].astype(np.int64), device=post.device)
    for p in ev:
        j = at[row[(p['gi'], p['point'])]]; s = p['seat'] - 1
        with torch.no_grad():
            q = torch.softmax(torch.log(post[j] + 1e-30) + hard_mask(K[j:j + 1], own[j:j + 1], eval_c1.W)[0, s]
                              + sh.adjust(K[j:j + 1], eval_c1.W)[0, s], 0)
        q = q * dgi.mask(p, eval_c1.W)
        tab = (q[:, None, None] * eval_c1.ONEHOT).sum(0) / q.sum()
        tgt = tab[:, dgi.TARGET[p['kind']]].sum(1).cpu().numpy()
        p['table'] = tab.cpu().numpy().round(4).tolist()
        p['belief'] = [float(tgt[c - 1]) for c in p['cand']]
        p['pointer'] = p['cand'][int(np.argmax(p['belief']))]
    POINTS.write_text(json.dumps(ev, ensure_ascii=False) + '\n', encoding='utf-8')
    print('points', len(ev), '->', POINTS.name)


def key(p, cond):
    return f"eval|{p['game_id']}|{p['kind']}|{p['seat']}|{p['cut']}|{cond}"


class Stop(Exception):
    pass


def call(system, user):
    body = {'model': MODEL, 'temperature': 0.0, 'thinking': {'type': 'disabled'}, 'max_tokens': 8,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    req = urllib.request.Request(URL, json.dumps(body, ensure_ascii=False).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {API_KEY or "EMPTY"}'})
    last = None
    for k in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            return d['choices'][0]['message']['content'] or '', d.get('usage', {})
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code} {e.read()[:200]!r}'
            if e.code in (401, 402, 403):
                raise Stop(last)
            time.sleep(2 ** (k + 1))
        except Exception as e:
            last = repr(e); time.sleep(2 ** (k + 1))
    raise Stop('giving up: ' + str(last))


def run(workers, limit):
    ev = json.loads(POINTS.read_text(encoding='utf-8'))
    gs = dgi.conf_games()
    done = set()
    if CALLS.exists():
        done = {json.loads(l)['key'] for l in open(CALLS, encoding='utf-8')}
    by_game = {}
    for p in ev:
        by_game.setdefault(p['gi'], []).append(p)
    games = sorted(by_game)[:limit] if limit else sorted(by_game)
    lock = threading.Lock(); f = open(CALLS, 'a', encoding='utf-8')
    stat = {'n': 0, 'tok': 0, 'cached': 0, 'err': 0}; stop = threading.Event(); t0 = time.time()

    def chain(gi):
        for p in by_game[gi]:
            for cond in CONDS:
                if stop.is_set():
                    return
                k = key(p, cond)
                if k in done:
                    continue
                s, u = dgi.prompt(p, gs[p['gi']], cond)
                try:
                    txt, usage = call(s, u)
                except Stop as e:
                    stat['err'] += 1; stop.set(); print('STOP', e, flush=True); return
                import re
                m = re.search(r'[1-9]', txt)
                got = int(m.group()) if m else None
                with lock:
                    f.write(json.dumps({'key': k, 'cond': cond, 'text': txt, 'choice': got if got in p['cand'] else None,
                                        'ptok': usage.get('prompt_tokens'), 'ctok': (usage.get('prompt_tokens_details') or {}).get('cached_tokens')},
                                       ensure_ascii=False) + '\n'); f.flush()
                    stat['n'] += 1; stat['tok'] += usage.get('prompt_tokens') or 0; stat['cached'] += (usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
                    if stat['n'] % 200 == 0:
                        print(f"{stat['n']} calls, {stat['tok'] / 1e6:.1f}M prompt tokens ({stat['cached'] / max(1, stat['tok']):.0%} cached), {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(chain, games))
    print('done', stat, flush=True)


def evaluate():
    ev = json.loads(POINTS.read_text(encoding='utf-8')); gs = dgi.conf_games()
    got = {}
    for l in open(CALLS, encoding='utf-8'):
        r = json.loads(l); got[r['key']] = r
    rows = []
    for p in ev:
        if not all(key(p, c) in got for c in CONDS):
            continue
        roles = gs[p['gi']]['roles']
        hit = np.array([dgi.ROLES.index(roles[str(c)]) in dgi.TARGET[p['kind']] for c in p['cand']], float)
        h = {c: (float(hit[p['cand'].index(got[key(p, c)]['choice'])]) if got[key(p, c)]['choice'] in p['cand'] else 0.0) for c in CONDS}
        h['belief'] = float(hit[int(np.argmax(p['belief']))])
        h['human'] = float(dgi.ROLES.index(roles[str(p['human'])]) in dgi.TARGET[p['kind']])
        h['invalid'] = float(any(got[key(p, c)]['choice'] not in p['cand'] for c in CONDS))
        rows.append((p, h))
    n = len(rows); gi = np.array([p['gi'] for p, _ in rows]); kind = np.array([p['kind'] for p, _ in rows])
    ug = np.unique(gi); members = [np.flatnonzero(gi == g) for g in ug]
    rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]

    def ci(x):
        return [round(float(x.mean()), 4), *np.percentile([x[np.concatenate([members[g] for g in pk])].mean() for pk in picks], [2.5, 97.5]).round(4).tolist()]
    H = {c: np.array([h[c] for _, h in rows]) for c in CONDS + ['belief', 'human']}
    out = {'n_points': n, 'n_games': int(len(ug)), 'model': MODEL,
           'hits': {c: {'all': round(float(v.mean()), 4), **{k: round(float(v[kind == k].mean()), 4) for k in dgi.KINDS}} for c, v in H.items()},
           'plain_vs': {c: ci(H[c] - H['plain']) for c in ('table', 'pointer', 'bse')},
           'belief_minus': {c: ci(H['belief'] - H[c]) for c in CONDS},
           'invalid_rate': round(float(np.mean([h['invalid'] for _, h in rows])), 4)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['points', 'run', 'eval']); ap.add_argument('--workers', type=int, default=12); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'points': build_points, 'run': lambda: run(a.workers, a.limit), 'eval': evaluate}[a.cmd]()
