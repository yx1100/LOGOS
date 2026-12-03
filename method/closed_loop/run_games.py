"""W9 配对对局运行器。

同一个种子在两个条件下用同一套身份分配：
  base    9 个智能体全是大模型
  fusion  好人阵营（预言家、女巫、猎人、平民）的选目标类决策用信念与大模型融合，狼人仍是大模型
每局的完整记录（events / nights / roles / result）与融合决策日志存到 results/11_closed_loop/<cond>/<seed>.json，可中断重跑。

    python -m method.closed_loop.run_games --seeds 0-9 --conds base fusion --games-parallel 8
"""
import argparse, json, pathlib, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
from method.closed_loop.engine import Game
from method.closed_loop.agents import LLMAgent, FusionAgent, SCAgent, PointerAgent

OUT = HERE / 'results/11_closed_loop'


def build(seed, cond, svc):
    log = []
    probe = Game(seed, {})                                  # 只为取同一套身份分配
    agents = {}
    for s in range(1, 10):
        good = probe.roles[s] != 'Werewolf'
        cls = {'fusion': FusionAgent, 'pointer': PointerAgent}.get(cond)
        if good and cls:
            agents[s] = cls(s, svc, rng_seed=seed * 100 + s, log=log)
        elif good and cond == 'sc':
            agents[s] = SCAgent(s, rng_seed=seed * 100 + s)
        else:
            agents[s] = LLMAgent(s, rng_seed=seed * 100 + s)
    return Game(seed, agents, game_id=f'w9_{cond}_{seed}'), log, agents


def run_one(seed, cond, svc):
    path = OUT / cond / f'{seed}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))['result']
    t0 = time.time()
    g, log, agents = build(seed, cond, svc)
    rec = g.play()
    rec['fusion_log'] = log
    rec['llm_calls'] = sum(a.calls for a in agents.values())
    rec['seconds'] = round(time.time() - t0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False) + '\n', encoding='utf-8')
    return rec['result']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0-9'); ap.add_argument('--conds', nargs='+', default=['base', 'fusion'], choices=['base', 'fusion', 'sc', 'pointer'])
    ap.add_argument('--games-parallel', type=int, default=8)
    ap.add_argument('--remote', type=int, nargs='*', default=[], help='远程信念服务在本机转发出来的端口')
    ap.add_argument('--no-local', action='store_true', help='不用本机 MPS 做信念')
    a = ap.parse_args()
    lo, hi = (a.seeds.split('-') + [a.seeds])[:2] if '-' in a.seeds else (a.seeds, a.seeds)
    seeds = list(range(int(lo), int(hi) + 1))
    svc = None
    if set(a.conds) & {'fusion', 'pointer'}:
        from method.closed_loop.belief_service import BeliefService, RemoteBelief, BeliefPool, Parser
        parser = Parser()
        backends = [] if a.no_local else [BeliefService(parse_via_llm=False)]
        backends += [RemoteBelief(f'http://127.0.0.1:{port}', parser) for port in a.remote]
        svc = BeliefPool(backends, parser)
    jobs = [(s, c) for s in seeds for c in a.conds]
    done = {'n': 0}
    lock = threading.Lock()

    def work(j):
        s, c = j
        try:
            r = run_one(s, c, svc)
        except Exception:
            r = 'ERROR'; traceback.print_exc()
        with lock:
            done['n'] += 1
            print(f'[{done["n"]}/{len(jobs)}] seed {s} {c}: {r}', flush=True)
    with ThreadPoolExecutor(a.games_parallel) as ex:
        list(ex.map(work, jobs))


if __name__ == '__main__':
    main()
