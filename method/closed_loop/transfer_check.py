"""迁移检验（设计里的 E5 第一步）：主模型的信念在大模型自博弈生成的对局上还准不准。

对照组对局（results/11_closed_loop/base）里，在每局若干个释放点上用信念服务算世界后验，
按 RIG = 1 − NLL_world / ln(10080) 与语料上的离线结果比较。发言行为解析用 Magpie 的 deepseek-flash（与离线用的官方接口同一提示词）。

    python -m method.closed_loop.transfer_check [--games 60] [--every 3]    # -> results/11_closed_loop/transfer.json
"""
import argparse, json, math, pathlib, sys
import numpy as np
import torch

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
from method.closed_loop.belief_service import prefix, ROLES

OUT = HERE / 'results/11_closed_loop'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--games', type=int, default=100); ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--remote', type=int, nargs='*', default=[18001, 18002])
    a = ap.parse_args()
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from method.closed_loop.belief_service import Parser
    parser = Parser()
    recs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((OUT / 'base').glob('*.json'), key=lambda p: int(p.stem))][:a.games]
    jobs = []
    for gi, g in enumerate(recs):
        rel = [i for i, e in enumerate(g['events']) if e['release']]
        truth = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
        for t in range(1, len(rel), a.every):
            jobs.append((gi, t, prefix(g, rel[t] + 1, g['events'][rel[t]]['day']), truth))

    def work(k):
        gi, t, pre, truth = jobs[k]
        acts = parser.acts_for(pre)
        body = json.dumps({'game': pre, 'acts': {str(i): x for i, x in acts.items()}, 'truth': truth}, ensure_ascii=False).encode()
        url = f'http://127.0.0.1:{a.remote[k % len(a.remote)]}'
        req = urllib.request.Request(url, body, headers={'Content-Type': 'application/json'})
        return gi, t, json.load(urllib.request.urlopen(req, timeout=300))['nll']
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(work, range(len(jobs))))
    r = np.array(rows)
    nll = r[:, 2]
    uniq = np.unique(r[:, 0])
    per_game = np.array([nll[r[:, 0] == u].mean() for u in uniq])
    rng = np.random.default_rng(0)
    boots = [1 - per_game[rng.integers(0, len(per_game), len(per_game))].mean() / math.log(10080) for _ in range(2000)]
    res = {'n_games': int(len(uniq)), 'n_points': int(len(r)), 'every': a.every,
           'rig': float(1 - nll.mean() / math.log(10080)), 'rig_game_mean': float(1 - per_game.mean() / math.log(10080)),
           'ci95': np.percentile(boots, [2.5, 97.5]).tolist(), 'offline_fanlang9_full_rig': 0.3877,
           'note': '不含 LoRA 编码器的 full 检查点；发言行为解析用 Magpie；每隔 every 个释放点取一个，从第 2 个起；对照组（全大模型）对局'}
    (OUT / 'transfer.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
