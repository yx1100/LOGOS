"""Public-history state reconstruction prompts for Avalon / Mafia.

The prompt format follows the MaKTO v3 / MARBO state-reconstruction template
(role setting + objective information + subjective information + belief output),
adapted to the native role sets of the two cross-game corpora.

Everything here is a *proxy*: MaKTO was designed for 9-player Werewolf with a
private player perspective.  This module builds an impartial-observer belief
reconstruction prompt over the public event stream only.
"""
import json
import re

MASK = re.compile(r"\{\{PERSON_[a-z0-9]+\}\}")


def _clean(text):
    return MASK.sub("someone", (text or "").strip())


def roles_avalon():
    return ["merlin", "percival", "servant", "morgana", "assassin"]


def roles_mafia():
    return ["mafia", "bystander"]


ROLE_LABEL = {
    "merlin": "Merlin",
    "percival": "Percival",
    "servant": "Loyal Servant",
    "morgana": "Morgana",
    "assassin": "Assassin",
    "mafia": "Mafia",
    "bystander": "Bystander",
}


def _avalon_event_lines(g, e):
    k = e["kind"]
    if k == "proposal":
        members = ", ".join(f"P{m}" for m in e.get("members") or [])
        return [f"[Proposal] P{e['seat']} proposed a party: {members}."]
    if k == "party_vote":
        members = ", ".join(f"P{m}" for m in e.get("members") or [])
        votes = e.get("votes") or {}
        yes = [f"P{s}" for s, v in sorted(votes.items(), key=lambda kv: int(kv[0])) if v]
        no = [f"P{s}" for s, v in sorted(votes.items(), key=lambda kv: int(kv[0])) if not v]
        return [f"[Party vote on {members}] Yes: {', '.join(yes) or 'none'}; No: {', '.join(no) or 'none'}."]
    if k == "quest":
        members = ", ".join(f"P{m}" for m in e.get("members") or [])
        if e.get("failed"):
            nf = e.get("fails")
            suffix = f" Number of fail cards: {nf}." if nf is not None else ""
            return [f"[Quest {e.get('round')}] FAILED. Team: {members}.{suffix}"]
        return [f"[Quest {e.get('round')}] SUCCEEDED. Team: {members}."]
    if k == "speech":
        return [f"P{e['seat']}: {_clean(e['text'])}"]
    return []


def _mafia_event_lines(g, e):
    k = e["kind"]
    if k == "speech":
        return [f"P{e['seat']}: {_clean(e['text'])}"]
    if k == "vote":
        return [f"[Vote] P{e['seat']} voted to exile P{e['target']}."]
    if k == "exile":
        if e.get("seat"):
            return [f"[Day {e.get('round')}] P{e['seat']} was exiled."]
        return [f"[Day {e.get('round')}] The day ended with an exile (the exiled player is not identified in the public log)."]
    if k == "night_victim":
        if e.get("seat"):
            return [f"[Night before day {e.get('round')}] P{e['seat']} was killed during the night."]
        return [f"[Night before day {e.get('round')}] A player was killed during the night (not identified in the public log)."]
    return []


def _avalon_system():
    return ("You are an expert Avalon game analyst. You reconstruct the hidden roles from the public game log only. "
            "You reason carefully about claims, voting behaviour, proposals and quest outcomes, and you do not invent "
            "information that is absent from the log.")


def _avalon_rules():
    return (
        "6-player Avalon. Roles: Merlin (good), Percival (good), 2 Loyal Servants (good), Morgana (evil), "
        "Assassin (evil).\n"
        "- Merlin knows who Morgana and the Assassin are, but must hide.\n"
        "- Percival knows Merlin and Morgana, but not which is which.\n"
        "- Morgana and the Assassin know each other; they may lie and may make quests fail.\n"
        "- Good wins after 3 successful quests. Evil wins after 3 failed quests, or when the Assassin kills Merlin.\n"
        "- Each round the leader proposes a party, all players vote yes/no, and if the party is approved its "
        "members play quest cards. A quest fails if at least one evil member plays a fail card; a success means "
        "no fail card was played."
    )


def _mafia_rules(n, n_mafia):
    return (
        f"{n}-player Mafia. Roles: {n_mafia} Mafia (evil) and {n - n_mafia} Bystanders (good).\n"
        "- Mafia know each other and kill one bystander each night.\n"
        "- Each day, all living players discuss and then vote to exile one player; the player with the most "
        "votes is exiled. The number of mafia is small relative to the town.\n"
        "- The public log only contains daytime discussion, votes, exile announcements and night-kill "
        "announcements; it does not reveal private mafia communication."
    )


def build_prompt(g, dataset, t):
    """Return dict(system, user, n_players, role_letters, truth, round, release_idx).

    t is the 0-based index among release events.
    """
    events = g["events"]
    rel = [i for i, e in enumerate(events) if e["release"]]
    ei = rel[t]
    lines = []
    cur_round = None
    for i in range(ei + 1):
        e = events[i]
        if e.get("round") != cur_round:
            cur_round = e.get("round")
            lines.append(f"\n--- Round {cur_round} ---")
        add = _avalon_event_lines(g, e) if dataset == "avalon" else _mafia_event_lines(g, e)
        lines.extend(add)
    log = "\n".join(x for x in lines if x)

    n = g["n"]
    if dataset == "avalon":
        roles = roles_avalon()
        system = _avalon_system()
        rules = _avalon_rules()
        letters = ["A", "B", "C", "D", "E"]
        options = "A = Merlin, B = Percival, C = Loyal Servant, D = Morgana, E = Assassin"
    else:
        roles = roles_mafia()
        n_maf = g["quota"][0]
        system = ("You are an expert Mafia game analyst. You reconstruct the hidden roles from the public game "
                  "log only. You reason about claims, accusations, voting behaviour and night-kill information, "
                  "and you do not invent information that is absent from the log.")
        rules = _mafia_rules(n, n_maf)
        letters = ["A", "B"]
        options = "A = Mafia, B = Bystander"

    user = (
        "** Role setting\n" + rules + "\n\n"
        "** Public game log (all information available at the current release point)\n" + log + "\n\n"
        "** Belief reconstruction task\n"
        "Predict every player's hidden role using only the public log above. Treat the log as possibly "
        "deceptive: players may lie about their identity. Consider who benefits from each proposal, vote "
        "and night kill. For each player, choose the single most likely role.\n"
        "Allowed answers: " + options + "\n\n"
        "Answer with one line per player using exactly the format 'Player k: <letter>'."
    )
    assistant_prefix = "\n".join(f"Player {k}:" for k in range(1, n + 1))
    truth = [g["role_set"].index(g["roles"][str(s)]) for s in range(1, n + 1)]
    return {"system": system, "user": user, "assistant_prefix": assistant_prefix,
            "n": n, "roles": roles, "letters": letters,
            "truth": truth, "round": int(events[ei]["round"]), "release_idx": t,
            "event_idx": ei}


def all_release_flags(g):
    return [i for i, e in enumerate(g["events"]) if e["release"]]


def load_games(dataset):
    import pathlib
    p = pathlib.Path(__file__).resolve()
    for base in [p.parent, *p.parents]:
        f = base / f"data/xgame_{dataset}.jsonl"
        if f.exists():
            return [json.loads(l) for l in open(f, encoding="utf-8")]
    raise FileNotFoundError(f"data/xgame_{dataset}.jsonl not found above {p}")
