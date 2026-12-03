"""R007：4060 Ti 上的主干选型与显存/吞吐实测。

判据（design.json 冻结）：显存峰值 <14 GB、单局前向 <3 s；三者都过则取参数最小的。
RIG 对比是 R010+ 的事，本脚本只出显存与速度。

用法：
    python e0_profile.py                       # 跑全部候选
    python e0_profile.py Qwen/Qwen3.5-2B-Base  # 只跑一个

绝不实例化 lm_head：词表 248,320，12k 上下文的 bf16 logits 约 5.6 GB，直接吃满显存。
"""
import json, sys, time, pathlib, gc

import torch
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).parents[1]
DESIGN = json.load(open(HERE.parent / 'design.json', encoding='utf-8'))
CRIT = DESIGN['model_selection_criteria']
CANDIDATES = [c['repo'] for c in DESIGN['model_candidates']]


def load_games():
    with open(HERE.parent / 'data/sample_games.jsonl', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def profile(repo, games):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        repo, dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True,
    ).eval()

    n_params = sum(p.numel() for p in model.parameters())
    times, lengths, hidden = [], [], None
    with torch.inference_mode():
        for i, g in enumerate(games):
            ids = tok(g['text'], return_tensors='pt').input_ids.cuda()
            lengths.append(ids.shape[1])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(ids, output_hidden_states=True)
            torch.cuda.synchronize()
            if i:  # 第一局含编译与预热，不计
                times.append(time.perf_counter() - t0)
            hidden = out.hidden_states[-1].shape[-1]
            del out, ids

    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    del model
    gc.collect(); torch.cuda.empty_cache()

    return {
        'repo': repo,
        'params_b': round(n_params / 1e9, 3),
        'hidden': hidden,
        'tokens_median': sorted(lengths)[len(lengths) // 2],
        'tokens_max': max(lengths),
        'sec_per_game_mean': round(sum(times) / len(times), 3),
        'sec_per_game_max': round(max(times), 3),
        'vram_peak_gb': round(peak_gb, 2),
        'pass_vram': peak_gb < CRIT['vram_peak_gb_max'],
        'pass_speed': max(times) < CRIT['per_game_forward_sec_max'],
    }


def main():
    assert torch.cuda.is_available(), 'no CUDA device'
    print(torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    games = load_games()
    print(f'{len(games)} games, {sum(g["chars"] for g in games) // len(games)} chars avg\n')

    todo = sys.argv[1:] or CANDIDATES
    results = []
    for repo in todo:
        try:
            r = profile(repo, games)
        except Exception as e:  # 新架构加载不顺时记下原因，继续测下一个
            r = {'repo': repo, 'error': f'{type(e).__name__}: {e}'}
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))

    out = HERE.parent / 'results/00_e0_probes/r007_profile.json'
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n-> {out}')

    ok = [r for r in results if r.get('pass_vram') and r.get('pass_speed')]
    if ok:
        pick = min(ok, key=lambda r: r['params_b'])
        print(f"选型建议：{pick['repo']}（{pick['params_b']}B，hidden {pick['hidden']}，"
              f"{pick['vram_peak_gb']} GB，{pick['sec_per_game_mean']} s/局）")
        print('把它填回 design.json 的 model_candidates 并在 PREREGISTRATION.md 记一行。')
    else:
        print('没有候选同时满足显存与速度判据，需要降 batch 或改用服务器 3090。')


if __name__ == '__main__':
    main()
