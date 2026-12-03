"""在每个信息释放点抽取冻结主干的边界隐状态 z_t。

逐事件分别分词再拼接，边界下标就是累积长度减一，不依赖 offset mapping。
主干全程冻结，只前向一次拿 hidden_states，绝不实例化 lm_head。

用法：
    python -m method.features.extract_features <model_path_or_repo> <split> [n_games]
"""
import json, sys, pathlib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[1]
DATA = HERE.parent / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


def load_games(split, limit=None):
    out = []
    for line in open(DATA / 'games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] == split:
            out.append(g)
            if limit and len(out) >= limit:
                break
    return out


def main():
    model_path, split = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    games = load_games(split, limit)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16,
                                      device_map='cuda', trust_remote_code=True).eval()

    feats, index = [], []
    with torch.inference_mode():
        for gi, g in enumerate(games):
            ids, bounds = [], []
            for e in g['events']:
                ids += tok(e['text'] + '\n', add_special_tokens=False).input_ids
                if e['release']:
                    bounds.append(len(ids) - 1)
            if not bounds:
                continue
            x = torch.tensor([ids], device='cuda')
            z = model(x, output_hidden_states=True).hidden_states[-1][0]
            feats.append(z[bounds].float().cpu().numpy())
            roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
            for t in range(len(bounds)):
                index.append((gi, t, *roster))
            if (gi + 1) % 20 == 0:
                print(f'{gi+1}/{len(games)} games, {sum(f.shape[0] for f in feats)} points', flush=True)

    Z = np.concatenate(feats).astype(np.float16)
    idx = np.array(index, dtype=np.int16)
    out = DATA / f'feats_{split}_{len(games)}.npz'
    np.savez_compressed(out, Z=Z, index=idx,
                        game_ids=np.array([g['game_id'] for g in games]))
    print(f'{Z.shape} -> {out}')


if __name__ == '__main__':
    main()
