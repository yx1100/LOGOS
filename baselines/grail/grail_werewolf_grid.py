"""GRAIL（论文重实现）在 FanLang-9 上的超参数网格：训练 extra、在 dev 上按 RIG_joint 选配置，
再用 dev+extra 训练选中的配置，在确认集上只报一次。确认集不参与选择。

    python -m baselines.grail.grail_werewolf_grid [--final-only]   # --final-only 复用已有网格结果，只重训选中配置并存分数
"""
import itertools, json, sys, time

import numpy as np

from baselines.grail import grail_werewolf as G
import baselines._shared.common as common

ROOT = G.ROOT
OUT = ROOT / 'results/09_baselines/head_to_head'
GRID = list(itertools.product([32, 64, 128, 256], [3e-4, 1e-3, 3e-3], [1e-3, 1e-2]))


def main(final_only=False):
    rows = json.load(open(OUT / 'grail_werewolf_grid.json')) if final_only else []
    for hidden, lr, wd in ([] if final_only else GRID):
        t = time.time()
        _, _, m, cfg = G.train_eval(['extra'], 'dev', hidden=hidden, epochs=40, lr=lr, wd=wd)
        rows.append({'hidden': hidden, 'lr': lr, 'wd': wd, 'dev_rig': m['rig_joint'], 'inner_val': cfg['best_val']})
        print(rows[-1], round(time.time() - t), 's', flush=True)
        json.dump(rows, open(OUT / 'grail_werewolf_grid.json', 'w'), indent=1)
    best = max(rows, key=lambda r: r['dev_rig'])
    print('selected on dev:', best, flush=True)
    s, g, m, cfg = G.train_eval(['dev', 'extra'], 'conf', hidden=best['hidden'], epochs=40, lr=best['lr'], wd=best['wd'])
    nll, game = common.nll_per_point(s, g)
    np.savez_compressed(OUT / 'grail_werewolf_conf_tuned_per_point.npz', nll=nll, game=game)
    np.savez_compressed(OUT / 'grail_werewolf_conf_tuned.npz', scores=s.astype('float32'), nll=nll, game=game)
    json.dump({'selected_on_dev': best, 'config': cfg, **m, 'default_config_conf_rig': 0.2514}, open(OUT / 'grail_werewolf_conf_tuned.json', 'w'), ensure_ascii=False, indent=1)
    print('conf RIG_joint', m['rig_joint'])


if __name__ == '__main__':
    main(final_only='--final-only' in sys.argv)
