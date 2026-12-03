"""K4：上下文受限的决策者能否被信念补回历史信息。

在 C2a 的 743 个干净狼方决策点上比三种输入（提示结尾完全相同：座位、队友、存活、已公开身份、历史得票）：
  全文          已缓存的原文通道
  只给当天      当天的公开事件（夜间播报 + 开票前的发言）
  当天 + 摘要   当天的公开事件 + 信念模型对全部历史的概括：
                你视角下的神职判断（C1p 硬掩码）、公共视角下最像狼的座位、预计本轮好人票最集中的座位（R）
摘要只由信念模型产出，不读任何当天以前的原文。三名狼共享同一份私有知识，一轮一份摘要。

判据（事先记录）：只给当天比全文低 ≥3 个百分点，且摘要补回 ≥1/3 的差距、配对差的置信区间下界 >0。

K4b（--k4b）：摘要其余内容不变，只把「好人票最集中的座位」一行换成真实的好人票分布（神谕，用到同轮选票，
只作上界）或随机座位，检验大模型是否不论指向准不准都照单全收。

用法：
    python -m method.decision_probes.k4 --dry-run            # 只生成提示、打印样例与花费估算，不调用 API
    DEEPSEEK_API_KEY=... python -m method.decision_probes.k4 --cap 6
"""
import argparse, collections, datetime, json, os, pathlib, sys, threading, time, zlib, zoneinfo
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import method.decision_probes.decide as decide
from method.data_pipeline.build_dataset import vote_rounds
from method.decision_probes.screen_k2 import clean_points

HERE = pathlib.Path(__file__).parents[2]
OUT = HERE / 'results/05_decision/k4_wolf.jsonl'
CONDS = ['today', 'today_belief']
OUT_B = HERE / 'results/05_decision/k4b_wolf.jsonl'
CONDS_B = ['today_oracle', 'today_random']


def pct(x):
    return f'约 {int(round(x * 20)) * 5}%'


def summary(pub, view, share, legal, room=None):
    """信念状态压成几行话，概率粗化到 5% 一档。"""
    alive = sorted(legal)
    lines = ['以下是根据截至目前全部公开信息推断的局势概括（更早的发言你看不到，这是对它们的概括）：']
    parts = []
    for r, name in ((1, '预言家'), (2, '女巫'), (3, '猎人')):
        order = sorted((j - 1 for j in alive), key=lambda j: -view[j, r])     # 只看还能投的存活座位
        top = [j for j in order if view[j, r] > 0.05][:2 if r == 1 else 1]
        if top:
            parts.append(f'最可能的{name}是 ' + '，其次 '.join(f'{j + 1} 号（{pct(view[j, r])}）' for j in top))
    if parts:
        lines.append('- 在你已知狼队友的前提下：' + '；'.join(parts) + '。')
    wolfish = sorted(alive, key=lambda s: -pub[s - 1, 0])[:3]
    lines.append('- 在好人眼中最像狼的座位：' + '、'.join(f'{s} 号' for s in wolfish) + '。')
    room = room or [(alive[i], share[i]) for i in np.argsort(-share)[:2]]     # [(座位, 份额)]，默认取 R 的前两位
    lines.append('- 预计本轮好人票最集中的座位：' + '，其次 '.join(f'{j} 号（{pct(x)}）' for j, x in room) + '。')
    return '\n'.join(lines)


def build_points():
    games = [json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8') if '"split": "conf"' in l]
    bel_c2a = np.load(HERE / 'data/men08base_conf_1100_beliefs.npz')
    tables = {k: bel_c2a[k] for k in ('pair', 'marg', 'sup', 'pair_topi', 'pair_topp', 'marg_topi',
                                       'marg_topp', 'sup_topi', 'sup_topp', 'worlds')}
    kb = np.load(HERE / 'results/05_decision/k4_beliefs_conf.npz')
    resp = np.load(HERE / 'results/05_decision/response_conf.npz')
    rid = {(int(g), int(d)): i for i, (g, d) in enumerate(zip(kb['gi'], kb['day']))}
    assert (kb['gi'] == resp['gi']).all() and (kb['day'] == resp['day']).all()
    out = []
    for p, row, named in clean_points():
        g = games[p['gi']]
        r = next(x for x in vote_rounds(g) if x['day'] == p['day'] and not x['pk'])
        today = ''.join(e['text'] + '\n' for e in g['events'][:r['event']] if e['day'] == p['day'])
        i = rid[(p['gi'], p['day'])]
        wolves = {int(s) for s, x in g['roles'].items() if x == 'Werewolf'}
        L = sorted(p['legal'])
        R = resp['R_linear'][i]
        share = np.array([sum(R[k - 1, j - 1] for k in r['pattern'] if k not in wolves) for j in L])
        tail = '\n' + decide.build(p, tables)['kappa']
        head = '今天的公开发言：\n' + today
        share = share / share.sum()
        s = summary(kb['pub'][i], kb['view'][i], share, p['legal'])
        gv = collections.Counter(t for k, t in r['pattern'].items() if k not in wolves and t in p['legal'])
        order = sorted(L, key=lambda j: (-gv[j], -share[L.index(j)]))          # 真实好人票，平票按 R 排
        tot = sum(gv.values())
        oracle = [(j, gv[j] / tot) for j in order[:2] if gv[j] > 0] if tot else None
        rng = np.random.default_rng(zlib.crc32(f"{p['game_id']}-{p['seat']}-{p['day']}".encode()))
        rand = [(int(j), x) for j, x in zip(rng.choice(L, 2, replace=False), sorted(share)[::-1][:2])]
        so = summary(kb['pub'][i], kb['view'][i], share, p['legal'], oracle)
        sr = summary(kb['pub'][i], kb['view'][i], share, p['legal'], rand)
        out.append({'game_id': p['game_id'], 'seat': p['seat'], 'truth': p['truth'], 'day': p['day'],
                    'legal': p['legal'], 'named': named, 'full': row['text'], 'has_plural': bool(tot),
                    'pointer': {'today_belief': L[int(np.argmax(share))], 'today_oracle': oracle[0][0] if tot else None,
                                'today_random': rand[0][0]},
                    'prompts': {'today': head + tail, 'today_belief': head + s + '\n' + tail,
                                'today_oracle': head + so + '\n' + tail, 'today_random': head + sr + '\n' + tail}})
    return out


def estimate(pts):
    """按局内顺序模拟前缀缓存：每次调用与同局之前任一提示的最长公共前缀算命中。"""
    TOK = 0.67                                     # 中文每字约 0.67 token（DeepSeek 分词，粗估）
    hit = miss = 0.0
    by = collections.defaultdict(list)
    for p in pts:
        by[p['game_id']].append(p)
    for ps in by.values():
        seen = []
        for p in ps:
            for c in CONDS:
                q = p['prompts'][c]
                lcp = max((len(os.path.commonprefix([q, x])) for x in seen), default=0)
                hit += lcp * TOK; miss += (len(q) - lcp) * TOK; seen.append(q)
    calls = len(pts) * len(CONDS)
    usd = (hit * 0.006 + miss * 0.30 + calls * 8 * 1.20) / 1e6
    return calls, (hit + miss) / calls, hit / (hit + miss), usd * decide.USD_CNY


def run_game(ps, key, budget):
    recs = []
    for p in ps:
        rec = {k: p[k] for k in ('game_id', 'seat', 'truth', 'day', 'named', 'full')}
        for c in CONDS:
            out = decide.call(p['prompts'][c], key, budget)
            got = decide.pick(out, p['legal'])
            if out and got is None:                      # 统一合法性掩码，与 C2a 相同
                with budget.lock:
                    budget.masked += 1
                got = decide.pick(decide.call(p['prompts'][c] + f"\n合法座位只有：{'、'.join(map(str, sorted(p['legal'])))}。",
                                              key, budget), p['legal'])
            rec[c] = got
        recs.append(rec)
    return recs


def analyse():
    rows = [json.loads(l) for l in open(OUT, encoding='utf-8')]
    gid = np.array([r['game_id'] for r in rows]); un = np.array([r['named'] is False for r in rows])
    hit = {c: np.array([r[c] == r['truth'] for r in rows]) for c in ['full'] + CONDS}

    def diff(a, b, sel):
        d = hit[a][sel].astype(float) - hit[b][sel]
        g = gid[sel]; u = np.unique(g); by = {x: d[g == x] for x in u}; rng = np.random.default_rng(0)
        bs = [np.concatenate([by[x] for x in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return d.mean(), np.percentile(bs, [2.5, 97.5])

    report = {}
    for name, sel in (('全部', np.ones(len(rows), bool)), ('未点名', un)):
        acc = {c: float(hit[c][sel].mean()) for c in hit}
        gap, gci = diff('full', 'today', sel)
        rec, rci = diff('today_belief', 'today', sel)
        report[name] = {'n': int(sel.sum()), 'acc': acc, 'gap_full_minus_today': [gap, gci.tolist()],
                        'recovery_belief_minus_today': [rec, rci.tolist()]}
        print(f'{name} {int(sel.sum())} 点：全文 {acc["full"]:.4f}  只给当天 {acc["today"]:.4f}  当天+摘要 {acc["today_belief"]:.4f}')
        print(f'  全文 − 当天 {gap:+.4f} [{gci[0]:+.4f}, {gci[1]:+.4f}]；摘要 − 当天 {rec:+.4f} [{rci[0]:+.4f}, {rci[1]:+.4f}]'
              f'；补回比例 {rec / gap if gap else float("nan"):.2f}')
    ok = report['全部']
    g, r = ok['gap_full_minus_today'][0], ok['recovery_belief_minus_today']
    verdict = g >= 0.03 and r[0] >= g / 3 and r[1][0] > 0
    print('K4 判定：' + ('成立' if verdict else '不成立'))
    report['verdict'] = bool(verdict)
    (HERE / 'results/05_decision/k4_result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def analyse_b():
    """K4b：同一个大模型在指向准与不准时是否一样照单全收。"""
    pts = {(p['game_id'], p['seat'], p['day']): p for p in build_points()}
    a = {(r['game_id'], r['seat'], r['day']): r for r in map(json.loads, open(HERE / 'results/05_decision/k4_wolf.jsonl', encoding='utf-8'))}
    b = {(r['game_id'], r['seat'], r['day']): r for r in map(json.loads, open(OUT_B, encoding='utf-8'))}
    keys = sorted(set(a) & set(b))
    rows = [{**a[k], **b[k], 'p': pts[k]} for k in keys]
    gid = np.array([r['game_id'] for r in rows])
    conds = ['full', 'today', 'today_belief', 'today_oracle', 'today_random']
    hit = {c: np.array([r[c] == r['truth'] for r in rows]) for c in conds}

    def diff(x, y, sel):
        d = hit[x][sel].astype(float) - hit[y][sel]
        g = gid[sel]; u = np.unique(g); by = {v: d[g == v] for v in u}; rng = np.random.default_rng(0)
        bs = [np.concatenate([by[v] for v in rng.choice(u, len(u))]).mean() for _ in range(2000)]
        return d.mean(), np.percentile(bs, [2.5, 97.5])

    report = {}
    for name, sel in (('全部', np.ones(len(rows), bool)), ('有好人多数票', np.array([r['p']['has_plural'] for r in rows]))):
        acc = {c: float(hit[c][sel].mean()) for c in conds}
        print(f'{name} {int(sel.sum())} 点：' + '  '.join(f'{c} {acc[c]:.4f}' for c in conds))
        rep_ = {'n': int(sel.sum()), 'acc': acc}
        for c in ('today_belief', 'today_oracle', 'today_random'):
            m, ci = diff(c, 'today', sel)
            idx = [i for i in np.flatnonzero(sel) if rows[i]['p']['pointer'][c] is not None]
            follow = np.mean([rows[i][c] == rows[i]['p']['pointer'][c] for i in idx])
            base = np.mean([rows[i]['today'] == rows[i]['p']['pointer'][c] for i in idx])
            human = np.mean([rows[i]['truth'] == rows[i]['p']['pointer'][c] for i in idx])
            rep_[c] = {'minus_today': [m, ci.tolist()], 'follow': follow, 'follow_without': base, 'human_on_pointer': human}
            print(f'  {c:13s} − 当天 {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  投给指向座位 {follow:.3f}'
                  f'（不给指向时 {base:.3f}，人类狼 {human:.3f}）')
        report[name] = rep_
    (HERE / 'results/05_decision/k4b_result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    ap.add_argument('--k4b', action='store_true', help='跑神谕指向与随机指向两组')
    ap.add_argument('--cap', type=float, default=6.0)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    global CONDS, OUT
    if a.k4b:
        CONDS, OUT = CONDS_B, OUT_B
    if a.analyse:
        return analyse_b() if a.k4b else analyse()
    pts = build_points()
    calls, tok, hit, cny = estimate(pts)
    print(f'{len(pts)} 个决策点 × {len(CONDS)} 种输入 = {calls} 次调用；每次约 {tok:,.0f} 输入 token，'
          f'前缀命中约 {hit:.0%}；按高峰价约 ¥{cny:.2f}，空闲约 ¥{cny / 2:.2f}')
    if a.dry_run:
        p = next(x for x in pts if x['named'] is False)
        print('\n=== 样例（当天 + 摘要）===\n' + p['prompts']['today_belief'][-900:])
        return
    key = os.environ.get('DEEPSEEK_API_KEY') or sys.exit('DEEPSEEK_API_KEY not set')
    now = datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai'))
    peak = now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
    print(f'北京时间 {now:%m-%d %H:%M}，{"高峰" if peak else "空闲"}时段（按高峰价记账）')
    done = set()
    if OUT.exists():
        done = {(r['game_id'], r['seat'], r['day']) for r in map(json.loads, open(OUT, encoding='utf-8'))}
    by = collections.defaultdict(list)
    for p in pts:
        if (p['game_id'], p['seat'], p['day']) not in done:
            by[p['game_id']].append(p)
    budget = decide.Budget(a.cap, peak); lock = threading.Lock(); n = 0; t0 = time.time()
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(run_game, ps, key, budget) for ps in by.values()]
        for fut in as_completed(futs):
            try:
                recs = fut.result()
            except SystemExit as e:
                print(e); [x.cancel() for x in futs]; break
            with lock:
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
            n += len(recs)
            if n % 50 < len(recs):
                print(f'{n}/{sum(len(v) for v in by.values())}  {budget.calls} calls  ¥{budget.cny:.2f}  '
                      f'缓存 {budget.hit / max(budget.prompt, 1):.1%}  {time.time() - t0:.0f}s', flush=True)
    print(f'{budget.calls} 次调用，¥{budget.cny:.2f}（按高峰价），缓存命中 {budget.hit / max(budget.prompt, 1):.1%}，'
          f'触发掩码 {budget.masked}')
    analyse_b() if a.k4b else analyse()


if __name__ == '__main__':
    main()
