"""座位寻址读出 v2：除了座位自己说的话，再读别人提到它的地方。

狼人杀里关于 j 号是谁的证据，大部分在别人嘴里——谁踩他、谁保他、谁投他。
v1 只池化了座位自己的发言，这一版补上「被提及」的上下文。

每个座位两路特征：
  own      该座位自己发言的 token 均值
  mention  所有提到该座位的位置附近 ±WIN 字的 token 均值（排除说话人自称、排除发言人标签）
两路拼接。投票播报、夜间播报里的座位号同样算提及。

另存一份只算当天的同构特征 T（夜间播报起算）。身份整局不变，用整局均值合适；
投票意向却在当天发言里表达，整局均值会把它稀释，预测下一票要用 T。

用法：
    python extract_mention_features.py <model> <split> [n_games] [--tag NAME]
"""
import json, sys, pathlib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import method.data_pipeline.seat_mentions as seat_mentions

HERE = pathlib.Path(__file__).parents[2]
DATA = HERE / 'data'
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
WIN = 40                                   # 提及点前后各取多少个字


def mention_spans(text, skip_prefix, offsets):
    """返回 [(seat, tok_start, tok_end)]。offsets 是 (char_start, char_end) 列表。"""
    out = []
    for s, ms, me in seat_mentions.finditer(text, skip_prefix):
        lo, hi = max(0, ms - WIN), me + WIN
        toks = [i for i, (a, b) in enumerate(offsets) if a < hi and b > lo]
        if toks:
            out.append((s, toks[0], toks[-1] + 1))
    return out


def main():
    model_path, split = sys.argv[1], sys.argv[2]
    rest = [a for a in sys.argv[3:] if not a.startswith('--')]
    limit = int(rest[0]) if rest else None
    tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'mention'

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

    feats, today, masks, index = [], [], [], []
    with torch.inference_mode():
        for gi, g in enumerate(games):
            ids, own, men, bounds = [], [], [], []
            for e in g['events']:
                txt = e['text'] + '\n'
                enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
                base = len(ids)
                ids += enc.input_ids
                speaker = e['seat'] if e['kind'] == 'speech' else None
                if speaker:
                    own.append((speaker, base, len(ids), e['day']))
                    skip = seat_mentions.speaker_skip(txt)
                else:
                    skip = 0
                for s, a, b in mention_spans(txt, skip, enc.offset_mapping):
                    if s != speaker:                      # 自称不算别人提到
                        men.append((s, base + a, base + b, e['day']))
                if e['release']:
                    bounds.append((len(own), len(men), e['day']))
            if not bounds:
                continue
            h = model(torch.tensor([ids], device='cuda'),
                      output_hidden_states=True).hidden_states[-1][0].float()
            H = h.shape[1]

            osum = torch.zeros(10, H, device=h.device); ocnt = torch.zeros(10, device=h.device)
            msum = torch.zeros(10, H, device=h.device); mcnt = torch.zeros(10, device=h.device)
            tsum = torch.zeros(2, 10, H, device=h.device); tcnt = torch.zeros(2, 10, device=h.device)
            uo = um = 0; tday = None
            for no, nm, d in bounds:
                if d != tday:                             # 新的一天，当天池化清零
                    tsum.zero_(); tcnt.zero_(); tday = d
                while uo < no:
                    s, a, b, _ = own[uo]; v = h[a:b].sum(0)
                    osum[s] += v; ocnt[s] += b - a; tsum[0, s] += v; tcnt[0, s] += b - a; uo += 1
                while um < nm:
                    s, a, b, _ = men[um]; v = h[a:b].sum(0)
                    msum[s] += v; mcnt[s] += b - a; tsum[1, s] += v; tcnt[1, s] += b - a; um += 1
                op = osum[1:10] / ocnt[1:10].clamp_min(1)[:, None]
                mp = msum[1:10] / mcnt[1:10].clamp_min(1)[:, None]
                feats.append(torch.cat([op, mp], 1).cpu().numpy().astype(np.float16))
                tp = tsum[:, 1:10] / tcnt[:, 1:10].clamp_min(1)[:, :, None]
                today.append(torch.cat([tp[0], tp[1]], 1).cpu().numpy().astype(np.float16))
                masks.append(torch.stack([ocnt[1:10] > 0, mcnt[1:10] > 0], 1).cpu().numpy())
            roster = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
            index += [(gi, t, *roster) for t in range(len(bounds))]
            if (gi + 1) % 50 == 0:
                print(f'{gi+1}/{len(games)}, {len(index)} points', flush=True)

    S = np.stack(feats)
    out = DATA / f'{tag}_{split}_{len(games)}.npz'
    np.savez_compressed(out, S=S, Z=S[:, :, :S.shape[2] // 2], T=np.stack(today),
                        mask=np.stack(masks), index=np.array(index, dtype=np.int16))
    print(f'{S.shape} (own|mention) -> {out}')


if __name__ == '__main__':
    main()
