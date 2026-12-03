"""K4 用的信念：确认集每个非 PK 开票轮在决策点上的公共边际与狼队视角的座位视图。

公共边际来自第 0 步保存的 SLB 主模型（results/01_belief_main/slb_men08v2_pair.pt），确认集上是样本外的。
狼队视角：只保留狼人恰好是本局三名狼的 120 个合法世界，重新归一化（C1p 的硬掩码）。
三名狼共享同一份私有知识，所以一轮只算一份。

用法：
    python -m method.decision_probes.k4_beliefs        # 读 results/05_decision/response_conf.npz 里的开票轮，写 results/05_decision/k4_beliefs_conf.npz
"""
import json, pathlib
import numpy as np
import torch

from method.belief.fit_probe import SLB, legal_worlds

HERE = pathlib.Path(__file__).parents[2]


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(HERE / 'results/01_belief_main/slb_men08v2_pair.pt', map_location=dev)
    m = SLB(ck['hidden'], ck['rank'], ck['interaction'], ck['pair_dim']).to(dev)
    m.load_state_dict(ck['state']); m.eval()
    resp = np.load(HERE / 'results/05_decision/response_conf.npz')
    d = np.load(HERE / 'data/men08v2_conf_1100.npz')
    row_of = {(int(a), int(b)): i for i, (a, b) in enumerate(d['index'][:, :2])}
    rows = np.array([row_of[(int(g), int(r) - 1)] for g, r in zip(resp['gi'], resp['r0'])])
    games = [json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8') if '"split": "conf"' in l]
    teams = [sorted(int(s) - 1 for s, x in games[int(g)]['roles'].items() if x == 'Werewolf') for g in resp['gi']]

    W = torch.tensor(legal_worlds(), device=dev)
    onehot = torch.nn.functional.one_hot(W, 5).float()
    Z = (torch.tensor(d['S'][rows].astype(np.float32), device=dev) - ck['mu']) / ck['sd']
    Z = Z @ ck['V'] if ck['V'] is not None else Z
    P = (torch.tensor(d['P'][rows].astype(np.float32), device=dev) - ck['pmu']) / ck['psd']
    pub, view = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 512):
            s = m.world_scores(Z[i:i + 512], W, P=P[i:i + 512])
            pub.append(torch.einsum('bw,wjr->bjr', torch.softmax(s, -1), onehot).cpu())
            for b, t in enumerate(teams[i:i + 512]):
                ok = (W[:, t] == 0).all(1)
                post = torch.softmax(s[b][ok], -1)
                view.append(torch.einsum('w,wjr->jr', post, onehot[ok]).cpu())
    np.savez_compressed(HERE / 'results/05_decision/k4_beliefs_conf.npz', gi=resp['gi'], day=resp['day'],
                        pub=torch.cat(pub).numpy(), view=torch.stack(view).numpy())
    print(f'{len(rows)} 个开票轮 -> results/05_decision/k4_beliefs_conf.npz')


if __name__ == '__main__':
    main()
