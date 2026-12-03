"""决策基准上的本地开源模型（免费）：Qwen3.5-9B-Base 读同一份 plain 提示，取下一个 token 在候选座位号上的分布，
再和信念做同样的对数线性融合。用来检验融合的增益是否依赖某一个大模型。

基座模型没有对话模板，提示写成「系统说明 + 公开记录 + 视角与问题 + 答：」的续写形式；
只算最后一个位置、只取 '1'–'9' 九个 token 的 lm_head 行，不实例化整张词表的 logits。

    python -m baselines.open_llm.open_llm prep                                                                               # 本地 -> data/open_llm_prompts.jsonl
    python -m baselines.open_llm.open_llm run --model models/Qwen3.5-9B-Base --shard 0/2 --out results/09_baselines/open_llm/runs/9b_0.jsonl   # 服务器
    python -m baselines.open_llm.open_llm eval results/09_baselines/open_llm/runs/9b_*.jsonl                                                   # 本地 -> results/09_baselines/open_llm/open_llm_9b.json
"""
import argparse, json, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))


def text_of(p, g):
    import method.decision.dgi as dgi
    system, user = dgi.prompt(p, g, 'plain')
    return system + '\n\n' + user + '\n答：'


def prep():
    import method.decision.dgi as dgi
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    with open(HERE / 'data/open_llm_prompts.jsonl', 'w', encoding='utf-8') as f:
        for part, ps in (('eval', ev), ('gate', gate)):
            for p in ps:
                f.write(json.dumps({'key': dgi.ckey(p, 'plain', part), 'part': part, 'text': text_of(p, gs[p['gi']])}, ensure_ascii=False) + '\n')


def run(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    digit = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
    head = lm.get_output_embeddings().weight[digit].float()                     # (9, H)
    pts = [json.loads(l) for l in open(HERE / 'data/open_llm_prompts.jsonl', encoding='utf-8')]
    i, n = map(int, a.shard.split('/'))
    pts = pts[i::n]
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['key'] for l in open(out)} if out.exists() else set()
    with open(out, 'a') as f, torch.no_grad():
        for k, x in enumerate(pts):
            key, part = x['key'], x['part']
            if key in done:
                continue
            ids = tok(x['text'], return_tensors='pt').input_ids.cuda()
            h = lm.model(ids).last_hidden_state[0, -1].float()
            lp = torch.log_softmax(h @ head.T, 0).cpu().numpy()               # 只在 9 个数字之间归一化
            f.write(json.dumps({'key': key, 'part': part, 'logp_digits': lp.round(5).tolist(), 'n_tok': ids.shape[1]}) + '\n'); f.flush()
            if k % 100 == 0:
                print(k, len(pts), ids.shape[1], torch.cuda.max_memory_allocated() / 2**30, flush=True)


def evaluate(files):
    import method.decision.dgi as dgi
    sys.path.insert(0, str(HERE / 'sota'))
    import method.decision.fusion_theory as ft
    got = {}
    for fn in files:
        for l in open(fn):
            r = json.loads(l); got[r['key']] = r
    gs = dgi.conf_games(); ev, gate = dgi.load_points()
    calls = [json.loads(l) for l in open(dgi.CALLS, encoding='utf-8')]
    rows = [r for r in dgi.table_rows({'eval': ev, 'gate': gate}, calls, gs) if dgi.ckey(r['p'], 'plain', r['part']) in got]
    for r in rows:
        r['l_flash'] = r['l']
        lp = np.array(got[dgi.ckey(r['p'], 'plain', r['part'])]['logp_digits'])[[c - 1 for c in r['p']['cand']]]
        r['l'] = np.exp(lp - lp.max()); r['l'] /= r['l'].sum()
    cal = [r for r in rows if r['part'] == 'gate']; te = [r for r in rows if r['part'] == 'eval']
    grid = np.linspace(0, 1, 21)
    a_hit = float(grid[np.argmax([ft.hit(cal, a) for a in grid])])
    cal_h = [r for r in cal if r['hit'].sum() > 0]
    wb, = ft.fit(cal_h, 'b'); wl, = ft.fit(cal_h, 'l'); a_star = wb / (wb + wl)
    kinds = np.array([r['p']['kind'] for r in te])
    H = {'llm_9b': np.array([r['hit'][np.argmax(r['l'])] for r in te]),
         'belief': np.array([r['hit'][np.argmax(r['b'])] for r in te]),
         'fusion_9b': np.array([r['hit'][dgi.fuse(r['b'], r['l'], a_hit)] for r in te]),
         'fusion_9b_alpha_star': np.array([r['hit'][dgi.fuse(r['b'], r['l'], a_star)] for r in te]),
         'flash': np.array([r['hit'][np.argmax(r['l_flash'])] for r in te]),
         'human': np.array([r['human'] for r in te])}
    games = [r['p']['game_id'] for r in te]; ug = sorted(set(games)); gi = np.array([ug.index(x) for x in games])
    members = [np.flatnonzero(gi == g) for g in range(len(ug))]
    rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]
    ci = lambda x: [round(float(x.mean()), 4), *np.percentile([x[np.concatenate([members[g] for g in p])].mean() for p in picks], [2.5, 97.5]).round(4).tolist()]
    out = {'n_eval': len(te), 'n_cal': len(cal), 'alpha_hit_grid': a_hit, 'alpha_star': a_star, 'tau_belief': 1 / wb, 'tau_llm': 1 / wl,
           'eval': {m: {'all': float(h.mean()), **{k: float(h[kinds == k].mean()) for k in dgi.KINDS}} for m, h in H.items()},
           'diff': {'fusion_9b_minus_llm_9b': ci(H['fusion_9b'] - H['llm_9b']), 'fusion_9b_minus_belief': ci(H['fusion_9b'] - H['belief'])},
           'indep_eval': ft.indep(te)}
    (HERE / 'results/09_baselines/open_llm/open_llm_9b.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'run', 'eval'])
    ap.add_argument('files', nargs='*')
    ap.add_argument('--model'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--out')
    a = ap.parse_args()
    {'prep': lambda: prep(), 'run': lambda: run(a), 'eval': lambda: evaluate(a.files)}[a.cmd]()


if __name__ == '__main__':
    main()
