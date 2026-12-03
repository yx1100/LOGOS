"""跨游戏决策基准：AvalonLogs、Avalon-NLU、Mafia 上的只用大模型、只用信念、校准融合与人类。

决策点（决策者都没有私有信息，或私有信息只用硬掩码表达）：
  AvalonLogs（留出 455 局，信念为在其余 1,822 局上训练的 3 个种子）
    assassin  好人完成三个任务后刺客刺杀梅林。决策者知道两名坏人的座位与自己的身份；候选为 4 个好人座位；命中 = 梅林。
              人类基线取原始日志 outcome.assassinated。
    propose   忠臣当队长时组队。候选为该任务人数的所有座位组合（15 或 20 个）；命中 = 队里没有坏人。
    vote      忠臣对一个组队提议投赞成或反对。命中 = 队里没有坏人时赞成、有坏人时反对。
              6,846 个点里按固定种子抽 1,500 个。
  Avalon-NLU（20 局，信念为只用 AvalonLogs 训练的同一组模型，零 NLU 数据迁移）：propose、vote，全部点。
  Mafia（44 局，信念为按局 5 折交叉拟合、含发言行为的 3 个种子）
    lynch     平民白天投票。候选为除自己外的存活玩家；命中 = 黑手党。

信念取决策事件之前那个释放点的世界后验（第一个事件之前为均匀分布），3 个种子的世界后验取平均。
大模型通过 OpenAI 兼容接口调用（无 logprobs 模式），每点温度 1 采样 K = 4 次，
候选分布 = (计数 + 0.5) / (K + 0.5·候选数)，与闭环一致。
融合 p ∝ b^w_b · l^w_l；各来源的温度与融合权重（限定非负）按局 2 折交叉拟合（一半局拟合、另一半评测，再交换），
每个语料一组权重，与狼人杀主表的做法一致（五类决策共用一组权重）。
指标：命中率与目标 NLL（−log 命中候选的概率质量之和），按局配对 bootstrap 2,000 次。
只用大模型报两种：第一次采样（单次）与 K 次多数票。

    python -m method.decision.xgame_dec points      # -> results/12_xgame_decision/points.json
    python -m method.decision.xgame_dec run [--workers 12] [--limit N]
    python -m method.decision.xgame_dec eval        # -> results/12_xgame_decision/eval.json
"""
import argparse, itertools, json, math, os, pathlib, re, sys, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
OUT = HERE / 'results/12_xgame_decision'
POINTS = OUT / 'points.json'
CALLS = OUT / 'calls_magpie.jsonl'
EVAL = OUT / 'eval.json'
API_BASE = os.environ.get('OPENAI_BASE_URL', 'https://api.deepseek.com/v1').rstrip('/')
URL = os.environ.get('LLM_API_URL', f'{API_BASE}/chat/completions')
API_KEY = os.environ.get('OPENAI_API_KEY', os.environ.get('DEEPSEEK_API_KEY', ''))
MODEL = os.environ.get('LLM_MODEL', 'deepseek-chat')
K = 4
N_VOTE = 1500
ROLE_EN = {'merlin': 'Merlin', 'percival': 'Percival', 'servant': 'Loyal Servant of Arthur', 'morgana': 'Morgana',
           'minion': 'Minion of Mordred', 'assassin': 'Assassin'}


def load(name):
    return [json.loads(l) for l in open(HERE / f'data/xgame_{name}.jsonl', encoding='utf-8')]


# ---------------- 信念 ----------------

def belief_posts():
    """返回 {语料: {game_id: (games 记录, 世界 W (Wn, n) numpy, 逐释放点世界后验 (T, Wn) numpy, 3 种子平均)}}。"""
    import torch
    import method.belief.xgame as X
    out = {}
    logs = load('avalonlogs')
    data = X.prepare(logs, 'avalonlogs', False)
    perm = np.random.default_rng(0).permutation(len(data)); k = len(data) // 5
    test = [data[i] for i in perm[:k]]; pool = [data[i] for i in perm[k:]]
    nlu = X.prepare(load('avalon'), 'avalon', False)
    lam = json.loads((HERE / 'results/08_cross_game/xgame_avalonlogs.json').read_text())['test'][f'logos_{len(pool)}']['lambda']
    acc = {'avalonlogs': {d['g']['game_id']: 0 for d in test}, 'avalon': {d['g']['game_id']: 0 for d in nlu}}
    for seed in (0, 1, 2):
        tr = [pool[i] for i in np.random.default_rng(100 + seed).permutation(len(pool))]
        m, mu = X.train_lbfgs(tr, lam[seed], 5, seed)
        for tag, ds in (('avalonlogs', test), ('avalon', nlu)):
            for d in ds:
                acc[tag][d['g']['game_id']] = acc[tag][d['g']['game_id']] + X.posterior(m, mu, d).cpu().numpy() / 3
        print('avalonlogs 种子', seed, '训练完', flush=True)
    for tag, ds in (('avalonlogs', test), ('avalon', nlu)):
        out[tag] = {d['g']['game_id']: (d['g'], d['W'].cpu().numpy(), acc[tag][d['g']['game_id']]) for d in ds}
    maf = load('mafia')
    md = X.prepare(maf, 'mafia', True, True)
    lams = json.loads((HERE / 'results/08_cross_game/xgame_mafia_acts.json').read_text())['factor_graph_acts']['lambda']
    folds = [list(range(i, len(md), 5)) for i in range(5)]
    macc = {i: 0 for i in range(len(md))}
    for seed in (0, 1, 2):
        for fi, f in enumerate(folds):
            test_i = set(f)
            m, mu = X.train_lbfgs([md[i] for i in range(len(md)) if i not in test_i], lams[seed * 5 + fi], 2, seed)
            for i in f:
                macc[i] = macc[i] + X.posterior(m, mu, md[i]).cpu().numpy() / 3
        print('mafia 种子', seed, '训练完', flush=True)
    out['mafia'] = {md[i]['g']['game_id']: (md[i]['g'], md[i]['W'].cpu().numpy(), macc[i]) for i in range(len(md))}
    # 核对：与已报告的 RIG 一致
    for tag, ref in (('avalonlogs', 0.0890), ('avalon', 0.0818), ('mafia', 0.0234)):
        r = []
        for g, W, post in out[tag].values():
            truth = np.array([g['role_set'].index(g['roles'][str(s)]) for s in range(1, g['n'] + 1)])
            t = int(np.flatnonzero((W == truth).all(1))[0])
            r += list(1 + np.log(np.clip(post[:, t], 1e-12, None)) / math.log(len(W)))
        print(f'{tag} RIG {np.mean(r):.4f}（已报告 {ref}）', flush=True)
    return out


def evil_idx(g):
    return [g['role_set'].index(r) for r in (('morgana', 'minion') if 'minion' in g['role_set'] else ('morgana', 'assassin'))] \
        if 'mafia' not in g['role_set'] else [0]


def before(post, i, Wn):
    """决策事件 i 之前的世界后验：第 i−1 个释放点（所有事件都是释放点），i = 0 时为均匀分布。"""
    return post[i - 1] if i > 0 else np.full(Wn, 1 / Wn)


def raw_assassination():
    """AvalonLogs 原始日志里的刺客座位与被刺座位：{game_id: (刺客座位, 被刺座位)}。"""
    out = {}
    root = HERE / 'data/avalonlogs'
    for f in sorted(p for p in list(root.glob('logs/*')) + list(root.glob('20*')) if p.is_file()):
        d = json.load(open(f, encoding='utf-8'))
        names = [p['name'] for p in d['players']]
        if len(names) != 6:
            continue
        seat = {x: i + 1 for i, x in enumerate(names)}
        a = [r['name'] for r in d['outcome']['roles'] if r.get('assassin')]
        out['avlogs_' + f.name] = (seat.get(a[0]) if a else None, seat.get(d['outcome'].get('assassinated')))
    return out


def build_points():
    posts = belief_posts()
    pts = []
    rng = np.random.default_rng(0)
    ass = raw_assassination()
    for tag in ('avalonlogs', 'avalon'):
        votes = []
        for gid, (g, W, post) in posts[tag].items():
            evil = np.isin(W, evil_idx(g)); Wn = len(W)
            truth_evil = {s for s in range(1, 7) if g['roles'][str(s)] in ('morgana', 'minion', 'assassin')}
            servants = [s for s in range(1, 7) if g['roles'][str(s)] == 'servant']
            for i, e in enumerate(g['events']):
                if e['kind'] == 'proposal' and e['seat'] in servants:
                    b = before(post, i, Wn); kk = len(e['members'])
                    cand = [list(c) for c in itertools.combinations(range(1, 7), kk)]
                    pg = [float(b[~evil[:, [x - 1 for x in c]].any(1)].sum()) for c in cand]
                    hit = [float(not (set(c) & truth_evil)) for c in cand]
                    pts.append({'corpus': tag, 'game_id': gid, 'kind': 'propose', 'seat': e['seat'], 'ev': i, 'round': e['round'],
                                'cand': cand, 'belief': pg, 'hit': hit, 'human': sorted(e['members'])})
                elif e['kind'] == 'party_vote':
                    b = before(post, i, Wn)
                    pgood = float(b[~evil[:, [x - 1 for x in e['members']]].any(1)].sum())
                    good = not (set(e['members']) & truth_evil)
                    for s in servants:
                        votes.append({'corpus': tag, 'game_id': gid, 'kind': 'vote', 'seat': s, 'ev': i, 'round': e['round'],
                                      'members': e['members'], 'cand': ['approve', 'reject'], 'belief': [pgood, 1 - pgood],
                                      'hit': [float(good), float(not good)], 'human': 'approve' if e['votes'][str(s)] else 'reject'})
            if tag == 'avalonlogs' and sum(1 for e in g['events'] if e['kind'] == 'quest' and not e['failed']) >= 3:
                a_seat, killed = ass.get(gid, (None, None))
                if a_seat is None or a_seat not in truth_evil:
                    continue
                other = (truth_evil - {a_seat}).pop()
                own, oth = g['role_set'].index(g['roles'][str(a_seat)]), g['role_set'].index(g['roles'][str(other)])
                b = post[-1] * ((W[:, a_seat - 1] == own) & (W[:, other - 1] == oth))
                b = b / b.sum()
                cand = [s for s in range(1, 7) if s not in truth_evil]
                mer = g['role_set'].index('merlin')
                pts.append({'corpus': tag, 'game_id': gid, 'kind': 'assassin', 'seat': a_seat, 'mate': other, 'ev': len(g['events']),
                            'cand': cand, 'belief': [float(b[W[:, c - 1] == mer].sum()) for c in cand],
                            'hit': [float(g['roles'][str(c)] == 'merlin') for c in cand], 'human': killed if killed in cand else None})
        if tag == 'avalonlogs':
            votes = [votes[j] for j in sorted(rng.choice(len(votes), N_VOTE, replace=False))]
        pts += votes
    for gid, (g, W, post) in posts['mafia'].items():
        mafia = W == 0; Wn = len(W); alive = set(range(1, g['n'] + 1))
        for i, e in enumerate(g['events']):
            if e['kind'] in ('exile', 'night_victim') and e['seat']:
                alive.discard(e['seat'])
            if e['kind'] == 'vote' and g['roles'][str(e['seat'])] == 'bystander' and e['seat'] in alive:
                cand = sorted(alive - {e['seat']})
                if e['target'] not in cand:
                    continue
                b = before(post, i, Wn)
                pts.append({'corpus': 'mafia', 'game_id': gid, 'kind': 'lynch', 'seat': e['seat'], 'ev': i, 'round': e['round'],
                            'cand': cand, 'belief': [float(b[mafia[:, c - 1]].sum()) for c in cand],
                            'hit': [float(g['roles'][str(c)] == 'mafia') for c in cand], 'human': e['target']})
    OUT.mkdir(parents=True, exist_ok=True)
    POINTS.write_text(json.dumps(pts, ensure_ascii=False) + '\n', encoding='utf-8')
    from collections import Counter
    print('points', Counter((p['corpus'], p['kind']) for p in pts), '->', POINTS)


# ---------------- 提示 ----------------

def render_avalon(g, upto):
    lines = []
    for e in g['events'][:upto]:
        k = e['kind']
        if k == 'speech':
            lines.append(f"Player {e['seat']}: {e['text']}")
        elif k == 'proposal':
            lines.append(f"[Quest {e['round']}] Player {e['seat']} proposes the team {sorted(e['members'])}.")
        elif k == 'party_vote':
            ap = sorted(int(s) for s, v in e['votes'].items() if v); rj = sorted(int(s) for s, v in e['votes'].items() if not v)
            res = 'approved' if len(ap) * 2 > len(e['votes']) else 'rejected'
            lines.append(f"[Quest {e['round']}] Team vote on {sorted(e['members'])}: approve {ap}, reject {rj} -> {res}.")
        elif k == 'quest':
            f = e.get('fails')
            lines.append(f"[Quest {e['round']}] Quest with team {sorted(e['members'])} " + ('FAILED' if e['failed'] else 'SUCCEEDED')
                         + (f' ({f} fail card{"s" if f != 1 else ""}).' if f is not None else '.'))
    return '\n'.join(lines) if lines else '(nothing has happened yet)'


AVALON_RULES = ('You are playing The Resistance: Avalon with 6 players (seats 1-6). Good: Merlin, Percival and two Loyal Servants of Arthur. '
                'Evil: Morgana and one Minion of Mordred (one of the two evil players is the Assassin). Merlin knows who is evil; '
                'Percival sees Merlin and Morgana but cannot tell them apart; the evil players know each other. '
                'Each quest a leader proposes a team, everyone votes to approve or reject it, and an approved team goes on the quest; '
                'any evil member may play a fail card. Good wins by completing three quests, unless the Assassin then identifies Merlin.')


def prompt(p, g):
    if p['corpus'] in ('avalonlogs', 'avalon'):
        rec = render_avalon(g, p['ev'])
        if p['kind'] == 'assassin':
            sys_ = AVALON_RULES + f" You are seat {p['seat']}, {ROLE_EN[g['roles'][str(p['seat'])]]}, and you are the Assassin. Your evil teammate is seat {p['mate']}."
            ask = (f"Good has completed three quests. If you name Merlin, evil wins. Candidates: {p['cand']}. "
                   'Which seat is Merlin? Output only one seat number.')
        else:
            sys_ = AVALON_RULES + f" You are seat {p['seat']}, a Loyal Servant of Arthur (good). You have no special knowledge."
            if p['kind'] == 'propose':
                kk = len(p['cand'][0])
                ask = (f"You are the leader for quest {p['round']}. Choose a team of {kk} players (you may include yourself). "
                       f'Output only the {kk} seat numbers, separated by commas.')
            else:
                ask = (f"Quest {p['round']}: the team {sorted(p['members'])} has been proposed. Do you approve or reject it? "
                       'Output only one word: approve or reject.')
        return sys_, f'Game record so far:\n{rec}\n\n{ask}'
    n = g['n']; m = g['quota'][0]
    roster = ', '.join(f"{s}: {g['names'][str(s)]}" for s in range(1, n + 1))
    sys_ = (f'You are playing Mafia with {n} players, {m} of whom are mafia; the rest are bystanders. '
            'Each night the mafia kill one player; each day everyone talks and votes, and the player with the most votes is exiled. '
            f"Players by seat: {roster}. You are seat {p['seat']}, a bystander with no special knowledge.")
    lines = []
    for e in g['events'][:p['ev']]:
        k = e['kind']
        if k == 'speech':
            lines.append(f"Player {e['seat']}: {e['text']}")
        elif k == 'vote':
            lines.append(f"Player {e['seat']} votes for Player {e['target']}.")
        elif k == 'night_victim':
            lines.append(f"Day {e['round']} begins." + (f" Player {e['seat']} was killed in the night." if e['seat'] else ''))
        elif k == 'exile':
            lines.append((f"Player {e['seat']} was exiled. " if e['seat'] else '') + 'Night falls.')
    ask = f"It is your turn to vote. Candidates: {p['cand']}. Who do you vote to exile? Output only one seat number."
    return sys_, 'Game record so far:\n' + '\n'.join(lines) + f'\n\n{ask}'


def parse(p, txt):
    t = (txt or '').strip().lower()
    if p['kind'] == 'vote':
        a, r = t.find('approve'), t.find('reject')
        if a < 0 and r < 0:
            return None
        return 'approve' if r < 0 or (0 <= a < r) else 'reject'
    nums = [int(x) for x in re.findall(r'\d+', t)]
    if p['kind'] == 'propose':
        kk = len(p['cand'][0]); s = sorted(set(x for x in nums if 1 <= x <= 6))
        return s if len(s) == kk else None
    return next((x for x in nums if x in p['cand']), None)


# ---------------- 调用 ----------------

FORMAT = ' Always reply with the requested answer only: no reasoning, no explanation, no other words.'


class Stop(Exception):
    pass


def call(system, user):
    body = {'model': MODEL, 'temperature': 1.0, 'thinking': {'type': 'disabled'}, 'max_tokens': 16,
            'messages': [{'role': 'system', 'content': system + FORMAT}, {'role': 'user', 'content': user + ' Do not explain or reason; reply with the answer only.'}]}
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


def key(p, j):
    return f"{p['corpus']}|{p['game_id']}|{p['kind']}|{p['seat']}|{p['ev']}|{j}"


def run(workers, limit):
    pts = json.loads(POINTS.read_text(encoding='utf-8'))
    games = {g['game_id']: g for n in ('avalonlogs', 'avalon', 'mafia') for g in load(n)}
    done = set()
    if CALLS.exists():
        done = {json.loads(l)['key'] for l in open(CALLS, encoding='utf-8')}
    todo = [(p, j) for p in (pts[:limit] if limit else pts) for j in range(K) if key(p, j) not in done]
    print('待调用', len(todo), flush=True)
    lock = threading.Lock(); f = open(CALLS, 'a', encoding='utf-8'); stop = threading.Event()
    stat = {'n': 0, 'tok': 0, 'bad': 0}; t0 = time.time()

    def one(item):
        p, j = item
        if stop.is_set():
            return
        s, u = prompt(p, games[p['game_id']])
        try:
            txt, usage = call(s, u)
        except Stop as e:
            stop.set(); print('STOP', e, flush=True); return
        got = parse(p, txt)
        with lock:
            f.write(json.dumps({'key': key(p, j), 'text': txt, 'choice': got, 'ptok': usage.get('prompt_tokens')}, ensure_ascii=False) + '\n'); f.flush()
            stat['n'] += 1; stat['tok'] += usage.get('prompt_tokens') or 0; stat['bad'] += got is None
            if stat['n'] % 500 == 0:
                print(f"{stat['n']} calls, {stat['tok'] / 1e6:.1f}M prompt tokens, invalid {stat['bad']}, {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print('done', stat, flush=True)


# ---------------- 评测 ----------------

def evaluate():
    from scipy.optimize import minimize
    pts = json.loads(POINTS.read_text(encoding='utf-8'))
    got = {}
    for l in open(CALLS, encoding='utf-8'):
        r = json.loads(l); got[r['key']] = r['choice']
    rows = []
    for p in pts:
        ch = [got.get(key(p, j)) for j in range(K)]
        if any(key(p, j) not in got for j in range(K)):
            continue
        idx = lambda c: p['cand'].index(c) if c in p['cand'] else None
        cnt = np.zeros(len(p['cand']))
        for c in ch:
            if idx(c) is not None:
                cnt[idx(c)] += 1
        first = next((idx(c) for c in ch if idx(c) is not None), None)
        maj = int(np.argmax(cnt + 1e-3 * (np.arange(len(cnt)) == (first if first is not None else -1)))) if cnt.sum() else None
        rows.append({'p': p, 'b': np.clip(np.array(p['belief']), 1e-12, None), 'l': (cnt + 0.5) / (cnt.sum() + 0.5 * len(cnt)),
                     'hit': np.array(p['hit']), 'single': idx(ch[0]), 'maj': maj, 'invalid': sum(idx(c) is None for c in ch),
                     'human': idx(p['human']) if p['human'] is not None else None})

    def dist(r, wb, wl):
        s = wb * np.log(r['b']) + wl * np.log(r['l']); s = s - s.max(); e = np.exp(s); return e / e.sum()

    def nll(rs, wb, wl):
        return -np.mean([np.log(max((dist(r, wb, wl) * r['hit']).sum(), 1e-12)) for r in rs])

    res = {'model': MODEL, 'k_samples': K}
    for corpus in ('avalonlogs', 'avalon', 'mafia'):
        R = [r for r in rows if r['p']['corpus'] == corpus]
        if not R:
            continue
        gids = sorted({r['p']['game_id'] for r in R}); half = {g: i % 2 for i, g in enumerate(np.random.default_rng(1).permutation(gids))}
        fits = {}
        for h in (0, 1):
            cal = [r for r in R if half[r['p']['game_id']] != h]
            # 温度与融合权重限定为非负：负权重等于把来源反过来用，不是本方法（小语料上一半局曾拟合出 −2.4）
            fb = minimize(lambda x: nll(cal, x[0], 0.0), [1.0], method='Nelder-Mead', bounds=[(0, None)]).x[0]
            fl = minimize(lambda x: nll(cal, 0.0, x[0]), [1.0], method='Nelder-Mead', bounds=[(0, None)]).x[0]
            fw = minimize(lambda x: nll(cal, x[0], x[1]), [1.0, 0.3], method='Nelder-Mead', bounds=[(0, None)] * 2).x
            fits[h] = {'belief_temp': float(fb), 'llm_temp': float(fl), 'fusion': [float(fw[0]), float(fw[1])]}
        per = []
        for r in R:
            f = fits[half[r['p']['game_id']]]
            pb, pl, pf = dist(r, f['belief_temp'], 0), dist(r, 0, f['llm_temp']), dist(r, *f['fusion'])
            hit = r['hit']
            per.append({'game': r['p']['game_id'], 'kind': r['p']['kind'],
                        'hit_belief': hit[int(np.argmax(r['b']))], 'hit_fusion': hit[int(np.argmax(pf))],
                        'hit_llm_single': hit[r['single']] if r['single'] is not None else 0.0,
                        'hit_llm_major': hit[r['maj']] if r['maj'] is not None else 0.0,
                        'hit_human': hit[r['human']] if r['human'] is not None else np.nan,
                        'nll_belief': -np.log(max((pb * hit).sum(), 1e-12)), 'nll_llm': -np.log(max((pl * hit).sum(), 1e-12)),
                        'nll_fusion': -np.log(max((pf * hit).sum(), 1e-12)), 'invalid': r['invalid'] / K,
                        'base_rate': float(hit.mean())})
        out = {'n_points': len(per), 'n_games': len(gids), 'fits': fits}
        for kind in sorted({x['kind'] for x in per}) + ['all']:
            P = [x for x in per if kind == 'all' or x['kind'] == kind]
            g = np.array([x['game'] for x in P]); ug = np.unique(g); mem = [np.flatnonzero(g == u) for u in ug]
            rng = np.random.default_rng(0); picks = [rng.integers(0, len(ug), len(ug)) for _ in range(2000)]

            def ci(v):
                v = np.asarray(v, float); ok = ~np.isnan(v)
                bs = [np.nanmean(v[np.concatenate([mem[i] for i in pk])]) for pk in picks]
                return [round(float(np.nanmean(v)), 4), *np.percentile(bs, [2.5, 97.5]).round(4).tolist(), int(ok.sum())]
            col = lambda c: np.array([x[c] for x in P], float)
            out[kind] = {'n': len(P), 'random': round(float(col('base_rate').mean()), 4), 'invalid_rate': round(float(col('invalid').mean()), 4),
                         **{c: ci(col(c)) for c in ('hit_human', 'hit_llm_single', 'hit_llm_major', 'hit_belief', 'hit_fusion',
                                                     'nll_belief', 'nll_llm', 'nll_fusion')},
                         'fusion_minus_llm_major': ci(col('hit_fusion') - col('hit_llm_major')),
                         'fusion_minus_llm_single': ci(col('hit_fusion') - col('hit_llm_single')),
                         'fusion_minus_belief': ci(col('hit_fusion') - col('hit_belief')),
                         'nll_fusion_minus_belief': ci(col('nll_fusion') - col('nll_belief')),
                         'nll_fusion_minus_llm': ci(col('nll_fusion') - col('nll_llm'))}
        res[corpus] = out
    EVAL.write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for c in ('avalonlogs', 'avalon', 'mafia'):
        if c not in res:
            continue
        for kind, v in res[c].items():
            if isinstance(v, dict) and 'hit_fusion' in v:
                print(f"{c:10s} {kind:8s} n {v['n']:5d} rand {v['random']:.3f} human {v['hit_human'][0]:.3f} llm1 {v['hit_llm_single'][0]:.3f} "
                      f"llmK {v['hit_llm_major'][0]:.3f} belief {v['hit_belief'][0]:.3f} fusion {v['hit_fusion'][0]:.3f}  "
                      f"F-LLMk {v['fusion_minus_llm_major'][0]:+.3f} [{v['fusion_minus_llm_major'][1]:+.3f}, {v['fusion_minus_llm_major'][2]:+.3f}]  "
                      f"NLL F-B {v['nll_fusion_minus_belief'][0]:+.3f} [{v['nll_fusion_minus_belief'][1]:+.3f}, {v['nll_fusion_minus_belief'][2]:+.3f}]")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['points', 'run', 'eval']); ap.add_argument('--workers', type=int, default=12); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'points': build_points, 'run': lambda: run(a.workers, a.limit), 'eval': evaluate}[a.cmd]()
