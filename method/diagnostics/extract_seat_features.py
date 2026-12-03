"""座位寻址读出：一次前向，读九个座位各自的 token 位置，而不是同一个边界位置读九次。

对座位 j，把它到 t 时刻为止所有发言 token 的隐状态做均值池化得到 z_t^(j)。
还没发过言的座位给零向量，另存一个 spoken 掩码。
同时保留边界向量 z_t 作为对照，两者用同一次前向的产物。

用法：
    python extract_seat_features.py <model> <split> [n_games] [--layer -1]
"""
import json, sys, pathlib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[1]
DATA = HERE.parent / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


def main():
    model_path, split = sys.argv[1], sys.argv[2]
    rest = [a for a in sys.argv[3:] if not a.startswith('--')]
    limit = int(rest[0]) if rest else None
    layer = int(sys.argv[sys.argv.index('--layer') + 1]) if '--layer' in sys.argv else -1
    tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'seat'

    games = []
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] == split:
            games.append(g)
            if limit and len(games) >= limit:
                break

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16,
                                      device_map='cuda', trust_remote_code=True).eval()

    seat_feats, bound_feats, spoken_all, index = [], [], [], []
    with torch.inference_mode():
        for gi, g in enumerate(games):
            ids, spans, bounds = [], [], []
            for e in g['events']:
                start = len(ids)
                ids += tok(e['text'] + '\n', add_special_tokens=False).input_ids
                if e['kind'] == 'speech' and e['seat']:
                    spans.append((e['seat'], start, len(ids)))
                if e['release']:
                    bounds.append((len(ids) - 1, len(spans)))
            if not bounds:
                continue
            h = model(torch.tensor([ids], device='cuda'),
                      output_hidden_states=True).hidden_states[layer][0].float()

            # 逐座位滑动累加：按释放点顺序把已发生的发言段并进去
            run_sum = torch.zeros(10, h.shape[1], device=h.device)
            run_cnt = torch.zeros(10, device=h.device)
            used = 0
            for bpos, nspans in bounds:
                while used < nspans:
                    s, a, b = spans[used]
                    run_sum[s] += h[a:b].sum(0)
                    run_cnt[s] += (b - a)
                    used += 1
                pooled = run_sum[1:10] / run_cnt[1:10].clamp_min(1)[:, None]
                seat_feats.append(pooled.cpu().numpy().astype(np.float16))
                bound_feats.append(h[bpos].cpu().numpy().astype(np.float16))
                spoken_all.append((run_cnt[1:10] > 0).cpu().numpy())
            roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
            index += [(gi, t, *roster) for t in range(len(bounds))]
            if (gi + 1) % 50 == 0:
                print(f'{gi+1}/{len(games)}, {len(index)} points', flush=True)

    out = DATA / f'{tag}_{split}_{len(games)}.npz'
    np.savez_compressed(
        out,
        S=np.stack(seat_feats), Z=np.stack(bound_feats),
        spoken=np.stack(spoken_all), index=np.array(index, dtype=np.int16))
    print(f'seat {np.stack(seat_feats).shape}  bound {np.stack(bound_feats).shape} -> {out}')


if __name__ == '__main__':
    main()
