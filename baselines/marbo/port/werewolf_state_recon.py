"""MARBO-style relational belief grounding on FanLang-9 (Track A, public observer).

Re-implementation of MARBO's state-reconstruction step (official prompt, vendored in
official_prompt_template_v0.py) for the FanLang-9 corpus. The official method is trained
(SFT + KTO on 14B) and runs inside the agent loop; here a zero-shot Qwen3-4B-Instruct-2507 reads the
public record at every checkpoint (baselines/_shared/belief_checkpoints.py), and its previous belief is
fed back as [Observed Notes] (MARBO's mechanism for grounding beliefs across rounds). Games advance in
lock-step so batches stay full.

    python -m baselines.marbo.port.werewolf_state_recon --points <points.json> --split conf --out <jsonl>
"""
import argparse, json, re, time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baselines.dvm.werewolf.dvm_common import load_games, alive_after
from baselines.marbo.port.official_prompt_template_v0 import CON

ROLE_EN = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
OBJ_KINDS = ('night_report', 'vote', 'self_destruct', 'hunter_shot')


def objective_info(g, cut):
    lines = []
    for e in g['events'][:cut + 1]:
        if e['release'] and e['kind'] in OBJ_KINDS:
            lines.append(f"[Day {e.get('day')}] {e['text']}")
    alive = sorted(alive_after(g)[cut])
    lines.append('Currently alive: ' + ', '.join(f'Player {s}' for s in alive))
    return '\n'.join(lines)


def subjective_info(g, cut, notes, max_chars=240):
    upto = g['events'][:cut + 1]
    day = max((int(e.get('day') or 0) for e in upto), default=0)
    parts = []
    if notes:
        parts.append('[Observed Notes]\n' + '\n'.join(
            f'- Player {s}: ' + (f'currently predicted as {r}.' if r else 'identity remains uncertain.')
            for s, r in sorted(notes.items())))
    sp = [f"[Day {day}] {e['text'][:max_chars]}" for e in upto
          if e['release'] and e['kind'] == 'speech' and int(e.get('day') or 0) == day and (e.get('text') or '').strip()]
    parts.append('[Speeches of the current day]\n' + ('\n'.join(sp) if sp else '(none yet)'))
    return '\n\n'.join(parts)


def build_prompt(g, cut, notes):
    system = CON.game_description + '\n' + CON.game_description_9p.format(god_description=CON.hunter_description)
    identity = ('You are an outside observer, not a player. You only see the public record; '
                'you do not know anyone\'s role.')
    user = CON.state_reconstruction_prompt.format(
        player_identity_info=identity, objective_info=objective_info(g, cut),
        subjective_info=subjective_info(g, cut, notes), your_role='You are an outside observer.')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


_RE = re.compile(r'"?Player\s*([1-9])"?\s*[:：]\s*"?([A-Za-z]+)')


def parse_state(text):
    out = {}
    for m in _RE.finditer(text or ''):
        r = m.group(2).capitalize()
        out[int(m.group(1))] = ROLE_EN.index(r) if r in ROLE_EN else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', required=True); ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=os.environ.get('QWEN_PATH', 'Qwen/Qwen3-4B-Instruct-2507'))
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=8); ap.add_argument('--max-new', type=int, default=180)
    ap.add_argument('--max-batch-tokens', type=int, default=40000)
    a = ap.parse_args()
    games = load_games(a.split)
    by_game = defaultdict(list)
    for p in json.load(open(a.points, encoding='utf-8')):
        by_game[int(p['gi'])].append(int(p['cut']))
    gis = sorted(by_game)[a.shard::a.num_shards]
    out_path = Path(a.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    state = {gi: {} for gi in gis}                       # gi -> seat -> role id or None (latest belief)
    done = defaultdict(dict)
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            r = json.loads(line); done[r['gi']][r['cut']] = {int(k): v for k, v in r['labels'].items()}
    for gi in gis:                                        # resume: restore latest notes per game
        if done[gi]:
            state[gi] = done[gi][max(done[gi])]
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda:0').eval()
    steps = max(len(by_game[gi]) for gi in gis)
    t0, n = time.time(), 0
    with open(out_path, 'a', encoding='utf-8') as f:
        for k in range(steps):
            jobs = []
            for gi in gis:
                cuts = by_game[gi]
                if k < len(cuts) and cuts[k] not in done[gi]:
                    notes = {s: (ROLE_EN[r] if r is not None else None) for s, r in state[gi].items()}
                    text = tok.apply_chat_template(build_prompt(games[gi], cuts[k], notes), tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    jobs.append((gi, cuts[k], text, len(tok(text).input_ids)))
                elif k < len(cuts):
                    state[gi] = done[gi][cuts[k]]
            jobs.sort(key=lambda j: j[3])
            i = 0
            while i < len(jobs):
                b = [jobs[i]]; i += 1
                while i < len(jobs) and len(b) < a.batch_size and jobs[i][3] * (len(b) + 1) <= a.max_batch_tokens:
                    b.append(jobs[i]); i += 1
                enc = tok([x[2] for x in b], return_tensors='pt', padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(gen[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
                for (gi, cut, _, _), t in zip(b, texts):
                    lab = parse_state(t)
                    state[gi] = lab
                    f.write(json.dumps({'gi': gi, 'cut': cut, 'labels': {str(s): r for s, r in lab.items()}, 'raw': t},
                                       ensure_ascii=False) + '\n')
                f.flush(); n += len(b)
            print(f'step {k + 1}/{steps}  done {n}  {(time.time() - t0) / max(n, 1):.2f}s/item', flush=True)


if __name__ == '__main__':
    main()
