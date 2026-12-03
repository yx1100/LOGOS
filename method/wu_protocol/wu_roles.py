"""Wu 协议的三项身份识别（预言家、女巫、猎人）上的融合。

Wu 协议的 flash 回答是一行 JSON，拿不到分布。这里对同一批 1,526 个评测点、同一份公开记录，
每个评测点按身份各问一次「哪名其他玩家最可能是 X」，只要一个输出位置，读 top_logprobs 得到
其他 8 个座位上的分布（与决策基准 plain 条件同一读法）；系统提示与公开记录放在最前，三次调用共享前缀。
融合：α·log P_信念(座位是 X | 本人是平民) + (1−α)·log P_大模型，α 沿用决策基准在校准集上定的 0.9。

    python -m method.wu_protocol.wu_roles quote
    zsh -ic 'python -m method.wu_protocol.wu_roles run --cap 10'
    python -m method.wu_protocol.wu_roles score        # -> results/06_wu_protocol/wu_roles.json
"""
import argparse, json, os, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.decision.dgi as dgi; import method.wu_protocol.wu_eval as wu_eval
from method.decision_probes.decide import Budget, PRICES

HERE = pathlib.Path(__file__).parents[2]
OUT = HERE / 'results/06_wu_protocol/wu_roles_calls.jsonl'
ROLE_Q = {'seer': '预言家', 'witch': '女巫', 'hunter': '猎人'}
SYSTEM = wu_eval.SYSTEM + '\n只输出一个座位号（一个阿拉伯数字），不要输出任何其他内容。'


def prompt(inst, g, role):
    _, user = wu_eval.prompt(inst, g)
    return SYSTEM, user + f"\n你判断其他玩家里谁最可能是{ROLE_Q[role]}？"


def others(inst):
    return [s for s in range(1, 10) if s != inst['seat']]


def quote():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(HERE / 'tools/deepseek_tokenizer/deepseek_v4_tokenizer/tokenizer.json'))
    ntok = lambda s: len(tk.encode(s, add_special_tokens=False).ids) + 10
    gs = wu_eval.games(); hit = miss = calls = 0; prev = {}
    for i in wu_eval.instances():
        for role in ROLE_Q:
            s, u = prompt(i, gs[i['gi']], role); full = s + '\n' + u; t = ntok(full)
            shared = ntok(full[:dgi.lcp(full, prev[i['gi']])]) if i['gi'] in prev else ntok(SYSTEM)
            h = (min(shared, t) // 64) * 64; hit += h; miss += t - h; calls += 1; prev[i['gi']] = full
    pr = PRICES['deepseek-flash']; peak = (hit * pr['hit'] + miss * pr['miss'] + 2 * calls * pr['out']) / 1e6
    print({'calls': calls, 'hit_M': round(hit / 1e6, 2), 'miss_M': round(miss / 1e6, 2), 'cost_peak_cny': round(peak, 2), 'cost_offpeak_cny': round(peak / 2, 2)})


def run(cap, workers):
    key = os.environ['DEEPSEEK_API_KEY']
    done = {json.loads(l)['key'] for l in open(OUT, encoding='utf-8')} if OUT.exists() else set()
    gs = wu_eval.games(); chains = {}
    for i in wu_eval.instances():
        for role in ROLE_Q:
            k = f"{i['game_id']}|{i['day']}|{i['seat']}|{role}"
            if k not in done:
                chains.setdefault(i['gi'], []).append((i, role, k))
    budget, lock = Budget(cap, True, PRICES['deepseek-flash']), threading.Lock()
    print(f"{sum(map(len, chains.values()))} 次调用 / {len(chains)} 局；余额 {dgi.balance(key)}", flush=True)

    def one(chain, f):
        for i, role, k in chain:
            s, u = prompt(i, gs[i['gi']], role)
            text, top = dgi.call(s, u, 'plain', key, budget)
            dist, ok = dgi.seat_dist(top, others(i))
            with lock:
                f.write(json.dumps({'key': k, 'game_id': i['game_id'], 'day': i['day'], 'seat': i['seat'], 'role': role,
                                    'text': text, 'top': top, 'ok': bool(ok)}, ensure_ascii=False) + '\n'); f.flush()
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, ch, f) for ch in chains.values()]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                fu.result()
            except RuntimeError as e:
                print(f'停止：{e}（按高峰价已记 ¥{budget.cny:.2f}）', flush=True); ex.shutdown(wait=False, cancel_futures=True); break
            if n % 50 == 0:
                print(f'  {n}/{len(futs)} 局  按高峰价记 ¥{budget.cny:.2f}  缓存命中 {budget.hit / max(budget.prompt, 1):.1%}', flush=True)
    print(f'完成：按高峰价记 ¥{budget.cny:.2f}；余额 {dgi.balance(key)}', flush=True)


def belief_marginals(ckpt='results/03_ablation_sensitivity/step2p64/full_seed{}.pt', acts='data/actsstruct_conf_1100.npz'):
    """(instances, 9, 5)：本人是平民条件下的身份边缘，三个种子的后验取平均（与 wu_eval.model_answers 同一读法）。"""
    import torch; import method.evaluation.eval_c1 as eval_c1
    d = np.load(HERE / 'data/men08v3_conf_1100.npz'); a = np.load(HERE / acts)
    idx = d['index']; keep = idx[:, 0] < wu_eval.N_GAMES
    row = {(int(g), int(p)): i for i, (g, p) in enumerate(idx[keep][:, :2])}
    W = eval_c1.W
    post = sum(torch.softmax(eval_c1.slb_scores(HERE / ckpt.format(s), d, a, keep), -1) for s in range(3)) / 3
    out = []
    for i in wu_eval.instances():
        q = post[row[(i['gi'], i['point'])]] * (W[:, i['seat'] - 1] == 4)
        out.append(((q[:, None, None] * torch.nn.functional.one_hot(W, 5)).sum(0) / q.sum()).cpu().numpy())
    return np.array(out)


def score():
    gs = wu_eval.games(); insts = wu_eval.instances()
    alpha = json.load(open(HERE / 'results/05_decision/dgi_eval.json'))['alpha_fixed']
    calls = {r['key']: r for r in map(json.loads, open(OUT, encoding='utf-8'))}
    wu = {(r['game_id'], r['day'], r['seat']): r['answer'] for r in map(json.loads, open(HERE / 'results/06_wu_protocol/wu_flash.jsonl', encoding='utf-8'))}
    marg = belief_marginals()
    hits = {(m, r): [] for m in ('wu_flash', 'llm', 'belief', 'fusion') for r in ROLE_Q}
    for n, i in enumerate(insts):
        roles = {int(s): x for s, x in gs[i['gi']]['roles'].items()}; cand = others(i)
        for ri, r in enumerate(ROLE_Q, 1):
            name = r.capitalize()
            c = calls[f"{i['game_id']}|{i['day']}|{i['seat']}|{r}"]
            l, _ = dgi.seat_dist(c['top'], cand); l = np.asarray(l, dtype=float)
            b = np.array([marg[n, s - 1, ri] for s in cand]); b = b / b.sum()
            f = alpha * np.log(np.clip(b, 1e-12, None)) + (1 - alpha) * np.log(np.clip(l, 1e-12, None))
            v = (wu.get((i['game_id'], i['day'], i['seat'])) or {}).get(r)
            for m, s in (('wu_flash', v), ('llm', cand[int(np.argmax(l))]), ('belief', cand[int(np.argmax(b))]), ('fusion', cand[int(np.argmax(f))])):
                hits[(m, r)].append(float(s is not None and roles.get(s) == name))
    games = [i['game_id'] for i in insts]; ug = sorted(set(games)); gi = np.array([ug.index(g) for g in games])
    rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    def ci(x):
        bs = [x[np.concatenate([np.flatnonzero(gi == g) for g in p])].mean() for p in picks]
        return [round(float(x.mean()), 4), *np.percentile(bs, [2.5, 97.5]).round(4).tolist()]
    h = {k: np.array(v) for k, v in hits.items()}
    out = {'n': len(insts), 'alpha': alpha, 'llm_dist_ok': float(np.mean([c['ok'] for c in calls.values()])),
           'rate': {r: {m: float(h[(m, r)].mean()) for m in ('wu_flash', 'llm', 'belief', 'fusion')} for r in ROLE_Q},
           'diff': {r: {f'fusion_minus_{b}': ci(h[('fusion', r)] - h[(b, r)]) for b in ('wu_flash', 'llm', 'belief')} for r in ROLE_Q}}
    (HERE / 'results/06_wu_protocol/wu_roles.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['quote', 'run', 'score'])
    ap.add_argument('--cap', type=float, default=10)
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    {'quote': quote, 'score': score}.get(a.cmd, lambda: run(a.cap, a.workers))()


if __name__ == '__main__':
    main()
