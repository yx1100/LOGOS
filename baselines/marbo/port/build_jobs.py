"""Build MARBO state-reconstruction / note jobs from xgame event streams.

Stages
------
note  : one observer vote-prompt per round; only the ``notes`` field is kept and
        later injected into state-reconstruction prompts (official
        ``parse_note_vote_reason`` behaviour).
state : one state-reconstruction prompt per MARBO checkpoint (pre-speech,
        post-speech, pre-night per round), with the casual observed-note memory.

Usage
-----
    python build_jobs.py --dataset avalon --stage note  --out jobs_avalon_note.jsonl
    python build_jobs.py --dataset avalon --stage state --notes pred_avalon_note.jsonl --out jobs_avalon_state.jsonl
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "method/belief/xgame.py").exists()), None)
sys.path.insert(0, str(HERE))
import baselines.marbo.port.marbo_port as MP  # noqa: E402


def data_file(dataset):
    for base in (HERE / "data", ROOT / "data"):
        p = base / f"xgame_{dataset}.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(f"xgame_{dataset}.jsonl not found")


def load_games(dataset):
    return [json.loads(line) for line in open(data_file(dataset), encoding="utf-8")]


def load_notes(path, games):
    """Return {gi: {round: notes}} from a run_qwen note prediction file."""
    by_gi = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        job_id = r["job_id"]
        parts = job_id.split(":")
        gi, round_no = int(parts[1]), int(parts[2])
        raw = r["raw"]
        note = MP.parse_note_response(raw)
        by_gi.setdefault(gi, {})[round_no] = note
    return by_gi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(MP.DATASETS), required=True)
    ap.add_argument("--stage", choices=["note", "state"], required=True)
    ap.add_argument("--notes", default=None, help="note prediction jsonl (state stage)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-speech-chars", type=int, default=600)
    ap.add_argument("--force-quota", action="store_true")
    ap.add_argument("--exclude-kinds", default="")
    args = ap.parse_args()

    games = load_games(args.dataset)
    notes_by_gi = load_notes(args.notes, games) if args.stage == "state" and args.notes else {}

    n_out = 0
    lengths = []
    with open(args.out, "w", encoding="utf-8") as f:
        for gi, g in enumerate(games):
            cps = MP.checkpoints_for_game(g, args.dataset)
            if args.stage == "note":
                for r in MP._rounds_of(g):
                    cp = MP.note_checkpoint_for_round(g, args.dataset, r, cps)
                    if cp is None:
                        continue
                    memory = MP.memory_with_notes(notes_by_gi.get(gi, {}), r - 1)
                    msgs = MP.build_note_prompt(g, args.dataset, cp, memory)
                    job = {
                        "job_id": f"{args.dataset}:{gi}:{r}:note",
                        "dataset": args.dataset,
                        "gi": gi,
                        "game_id": g["game_id"],
                        "round": r,
                        "kind": "note",
                        "cut": cp["cut"],
                        "n": g["n"],
                        "messages": msgs,
                    }
                    f.write(json.dumps(job, ensure_ascii=False) + "\n")
                    lengths.append(len(msgs["system"]) + len(msgs["user"]))
                    n_out += 1
            else:
                notes = notes_by_gi.get(gi, {})
                exclude_kinds = {x.strip() for x in args.exclude_kinds.split(",") if x.strip()}
                for cp in cps:
                    if cp["kind"] in exclude_kinds:
                        continue
                    r = cp["round"]
                    # At pre/post-speech reconstruction the current round's vote
                    # note does not exist yet; at pre-night it does.
                    upto = r if cp["kind"] == "pre_night" else r - 1
                    memory = MP.memory_with_notes(notes, upto)
                    msgs = MP.build_state_prompt(g, args.dataset, cp, memory, force_quota=args.force_quota)
                    job = {
                        "job_id": f"{args.dataset}:{gi}:{r}:{cp['kind']}",
                        "dataset": args.dataset,
                        "gi": gi,
                        "game_id": g["game_id"],
                        "round": r,
                        "kind": cp["kind"],
                        "cut": cp["cut"],
                        "n": g["n"],
                        "messages": msgs,
                    }
                    f.write(json.dumps(job, ensure_ascii=False) + "\n")
                    lengths.append(len(msgs["system"]) + len(msgs["user"]))
                    n_out += 1

    lengths.sort()
    if lengths:
        print(f"wrote {n_out} jobs -> {args.out}")
        print("char length: min %d p50 %d p90 %d p99 %d max %d" % (
            lengths[0], lengths[len(lengths) // 2], lengths[int(len(lengths) * 0.9)],
            lengths[int(len(lengths) * 0.99)], lengths[-1]))
    else:
        print(f"wrote 0 jobs -> {args.out}")


if __name__ == "__main__":
    main()
