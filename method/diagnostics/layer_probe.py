"""R006 后续诊断：换层读出，看「最后一层没有身份信息」是不是选层造成的。

对每局同时存多层的边界隐状态，再逐层跑同一个「该座位是不是狼」的线性探针。
"""
import json, sys, pathlib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[1]
DATA = HERE.parent / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


def main():
    model_path, n_games = sys.argv[1], int(sys.argv[2])
    games = []
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] == 'dev':
            games.append(g)
            if len(games) >= n_games:
                break

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16,
                                      device_map='cuda', trust_remote_code=True).eval()

    per_layer, index = None, []
    with torch.inference_mode():
        for gi, g in enumerate(games):
            ids, bounds = [], []
            for e in g['events']:
                ids += tok(e['text'] + '\n', add_special_tokens=False).input_ids
                if e['release']:
                    bounds.append(len(ids) - 1)
            if not bounds:
                continue
            hs = model(torch.tensor([ids], device='cuda'),
                       output_hidden_states=True).hidden_states
            if per_layer is None:
                n_layers = len(hs)
                picks = sorted({0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1})
                per_layer = {l: [] for l in picks}
                print(f'{n_layers} hidden_states, probing layers {picks}', flush=True)
            for l in per_layer:
                per_layer[l].append(hs[l][0][bounds].float().cpu().numpy().astype(np.float16))
            roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
            index += [(gi, t, *roster) for t in range(len(bounds))]
            if (gi + 1) % 50 == 0:
                print(f'{gi+1}/{len(games)}', flush=True)

    idx = np.array(index, dtype=np.int16)
    sys.path.insert(0, str(HERE))
    from method.diagnostics.diagnose_features import split_by_game, logreg
    gs = idx[:, 0].astype(np.int64); roster = idx[:, 2:].astype(np.int64)
    tr, va = split_by_game(gs)
    print(f'\npoints {len(idx)}  games {len(np.unique(gs))}   base rate 0.667')
    for l, chunks in per_layer.items():
        Z = np.concatenate(chunks).astype(np.float32)
        accs = [logreg(Z, (roster[:, s] == 0).astype(np.int64), tr, va, 2)[1] for s in range(9)]
        print(f'layer {l:3d}: seat-is-wolf mean acc {np.mean(accs):.4f}', flush=True)


if __name__ == '__main__':
    main()
