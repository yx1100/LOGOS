"""评测有监督端到端神经基线（method/encoder/e2e_baseline.py 的确认集逐座位得分）。

  RIG（合法世界）  逐座位得分当一元势能，在 10,080 个合法世界上归一化，真实世界 NLL
  RIG（不投影）    9 个座位独立的五类分布之积，真实世界 NLL；同样除以 ln 10,080
  准确率类指标     eval_c1.metrics（合法世界后验）

    python -m method.encoder.e2e_eval results/04_encoder_e2e/e2e/4b_top1_indep_s0.npz [...]   # -> 同名 .json
"""
import json, math, pathlib, sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
import method.evaluation.eval_c1 as eval_c1

HERE = pathlib.Path(__file__).parents[2]
LN_H = math.log(len(eval_c1.W))


def main():
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf']
    ref = np.load(HERE / 'data/men08v3_conf_1100.npz')['index']
    for path in sys.argv[1:]:
        d = np.load(path); idx = d['index']
        assert (idx == ref[:len(idx)]).all(), '释放点与主模型特征不对齐'
        n_games = int(idx[:, 0].max()) + 1
        logits = torch.tensor(d['logits'], device=eval_c1.DEV)
        truth = idx[:, 2:].astype(int); t = torch.tensor(truth, device=eval_c1.DEV)
        lp = logits.log_softmax(-1)
        nll_free = -lp.gather(2, t[..., None])[..., 0].sum(1)
        scores = torch.cat([logits[i:i + 2048][:, torch.arange(9)[None, :], eval_c1.W].sum(-1)
                            for i in range(0, len(logits), 2048)])
        true_w = torch.tensor([int(torch.nonzero((eval_c1.W == r).all(1))[0]) for r in t], device=eval_c1.DEV)
        nll_legal = torch.logsumexp(scores, -1) - scores.gather(1, true_w[:, None])[:, 0]
        res, _, _ = eval_c1.metrics(scores, truth, idx, games, n_games)
        res = {'points': len(idx), 'games': n_games,
               'rig_legal': float(1 - nll_legal.mean() / LN_H), 'rig_free': float(1 - nll_free.mean() / LN_H), **res}
        pathlib.Path(path).with_suffix('.json').write_text(json.dumps(res, indent=1) + '\n')
        print(pathlib.Path(path).name, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})


if __name__ == '__main__':
    main()
