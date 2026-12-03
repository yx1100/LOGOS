"""MaKTO-Werewolf v3 observation/prompt reconstruction for FanLang-9 decision points.

The prompt builder below is a verbatim port of the formatting methods of
``MaktoAgent`` in ``baselines/makto/official/werewolf/agents/makto_agent.py``
(MaKTO, arXiv:2501.14225): ``_parse_log_time``, ``_format_log_with_notes``,
``_format_objective_info``, ``_format_subjective_info`` and
``format_observation``.  Only the state container is changed: a fresh
``MaktoPromptBuilder`` is used for every decision point (no cross-round agent
notes), and the MaKTO ``game_log`` is reconstructed from FanLang-9 public
events plus the decision-maker's private information encoded in
``results/05_decision/dgi_points.json``.
"""
from __future__ import annotations

import re
from collections import Counter
from types import SimpleNamespace

from baselines.makto.werewolf_makto_marbo.prompt_template_v0 import CON


class Log(SimpleNamespace):
    """Minimal stand-in for the MaKTO ``Log`` object used by the templates."""

    def __init__(self, event, source=-1, target=-1, content=None, time="第0天夜晚", day=0, viewer=None):
        super().__init__(event=event, source=source, target=target,
                         content={} if content is None else content,
                         time=time, day=day, viewer=[] if viewer is None else viewer)


ROLE_EN = {0: "Werewolf", 1: "Seer", 2: "Witch", 3: "Hunter", 4: "Villager"}


def _parse_time(time_text):
    m = re.search(r"第(\d+)天(白天|夜晚)", time_text)
    if not m:
        raise ValueError(f"bad MaKTO time string: {time_text!r}")
    return int(m.group(1)), ("day" if m.group(2) == "白天" else "night")


def _dead_list(report_text):
    if "平安夜" in report_text:
        return []
    return sorted({int(x) for x in re.findall(r"(\d+)\s*号", report_text)})


def _strip_speech(text):
    return re.sub(r"^\[\d+\]\s*", "", text or "").strip()


def _expelled_from_vote_text(text, is_pk=False):
    if "所有玩家放弃投票" in text or "所有玩家弃票" in text:
        return "all abstention in pk" if is_pk else "all abstention"
    if "平票" in text or "再次平票" in text:
        return "draw in pk" if is_pk else "draw"
    m = re.search(r"(\d+)\s*号被放逐", text)
    if m:
        return int(m.group(1))
    return None


class MaktoPromptBuilder:
    """Formatting-only copy of ``MaktoAgent`` (no act/generation/network code)."""

    def __init__(self):
        self.notes = {}
        self.alive = [f"{i}号" for i in range(1, 10)]
        self.vote_reason = {}

    def reset_state(self):
        self.notes = {}
        self.alive = [f"{i}号" for i in range(1, 10)]
        self.vote_reason = {}

    # ---- copied from MaktoAgent -------------------------------------------
    def _parse_log_time(self, time_text):
        pattern = r"第(\d+)天(白天|夜晚)"
        match = re.search(pattern, time_text)
        matched_day = int(match.group(1))
        time_of_day = "day" if match.group(2) == "白天" else "night"
        return matched_day, time_of_day

    def _process_speaker_order(self, first_speaker, all_speaker):
        first_index = all_speaker.index(f"{first_speaker}号")
        speak_order = all_speaker[first_index:] + all_speaker[:first_index]
        speak_order = [s + "玩家" for s in speak_order]
        return speak_order

    def _format_log_with_notes(self, current_phase, game_log):
        note_logs = ""
        wolf_team_info = ""
        night_log_tmp = ""
        wolf_killed_at_night = ""
        night_action_log_tmp = ""
        speech_log_tmp = ""
        previous_speaker = []
        pk_speech_log_tmp = ""
        previous_speaker_pk = []
        current_turn = int(current_phase.split("_")[0])

        for day, content in self.notes.items():
            note_logs += f"第{day}天总结: {content}\n\n"
        for log in game_log:
            log_turn, log_time_of_day = self._parse_log_time(log.time)
            if log.event == "werewolf_team_info" and "狼人为" not in wolf_team_info:
                wolf_team = ""
                for idx in log.content["wolf_team"]:
                    wolf_team += "{}, ".format(idx)
                wolf_team = wolf_team[:-2] if wolf_team.endswith(", ") else wolf_team[:-1]
                wolf_team_info += "- 狼人为：{}号玩家。\n".format(wolf_team.replace(", ", ","))
            if log.event == "end_night":
                dead_list = ""
                for idx in log.content["dead_list"]:
                    dead_list += "{}号、".format(idx)
                    if f"{idx}号" in self.alive:
                        self.alive.remove(f"{idx}号")
                if len(dead_list) > 0:
                    dead_list = dead_list[:-1]
                    night_log_tmp += f"第{log_turn + 1}轮{dead_list}玩家死亡；"
                else:
                    night_log_tmp += f"第{log_turn + 1}轮是个平安夜，没有人死亡；"
            elif log.event == "kill_decision":
                night_action_log_tmp += f"第{log_turn + 1}轮狼人阵营选择击杀{log.target}号玩家。"
            elif log.event == "skill_seer":
                if log.content["cheked_identity"] == "bad":
                    night_action_log_tmp += f"第{log_turn + 1}轮预言家查验{log.target}号玩家，{log.target}号玩家是狼人。"
                else:
                    night_action_log_tmp += f"第{log_turn + 1}轮预言家查验{log.target}号玩家，{log.target}号玩家不是狼人。"
            elif log.event == "skill_guard":
                if log.target != 0:
                    night_action_log_tmp += f"第{log_turn + 1}轮守卫选择守护{log.target}号玩家。"
                else:
                    night_action_log_tmp += f"第{log_turn + 1}轮守卫没选择保护任何人。"
            elif log.event == "skill_witch":
                if "heal" in log.content:
                    if log.target != 0:
                        night_action_log_tmp += f"第{log_turn + 1}轮女巫对{log.target}号玩家使用了解药。"
                    else:
                        night_action_log_tmp += f"第{log_turn + 1}轮女巫没使用解药。"
                elif "poison" in log.content:
                    if log.target != 0:
                        night_action_log_tmp += f"第{log_turn + 1}轮女巫对{log.target}号玩家使用了毒药。"
                    else:
                        night_action_log_tmp += f"第{log_turn + 1}轮女巫没有使用毒药。"
                elif "pass" in log.content:
                    night_action_log_tmp += f"第{log_turn + 1}轮女巫没有使用解药；女巫没有使用毒药。"
            elif log.event == "skill_hunter":
                if log.target != 0:
                    if log_turn == current_turn:
                        night_action_log_tmp += f"{log.source}号是猎人，他在第{current_turn}晚被狼人刀出局后选择射杀{log.target}号。"
                    else:
                        night_action_log_tmp += f"{log.source}号是猎人，他在第{log_turn}天被投后选择射杀{log.target}号。"

            if "night" in current_phase:
                if log_turn == current_turn:
                    if log.event == "skill_wolf":
                        if "狼人投票杀害目标（得票多者被杀害，若平票，编号大的狼人选择的目标被杀害）：" not in night_log_tmp:
                            night_log_tmp += "狼人投票杀害目标（得票多者被杀害，若平票，编号大的狼人选择的目标被杀害）："
                        night_log_tmp += "{}号选择杀害{}号;".format(log.source, log.target)
                    elif log.event == "kill_decision":
                        wolf_killed_at_night = "今晚{}号玩家死亡，".format(log.target)
            if log_turn == current_turn:
                if log.event == "speech":
                    previous_speaker.append(log.source)
                    if len(log.content["speech_content"]) > 0:
                        speech_log_tmp += "**{}号玩家**：{}\n".format(log.source, log.content["speech_content"].strip())
                    else:
                        speech_log_tmp += "**{}号玩家**： 空。\n".format(log.source)
                elif log.event == "speech_pk":
                    previous_speaker_pk.append(log.source)
                    if len(log.content["speech_content"]) > 0:
                        pk_speech_log_tmp += f"**{log.source}号玩家**：{log.content['speech_content'].strip()}\n"
                    else:
                        pk_speech_log_tmp += f"**{log.source}号玩家**：空。\n"

        return (note_logs, night_log_tmp, night_action_log_tmp, wolf_team_info,
                wolf_killed_at_night, speech_log_tmp, previous_speaker,
                pk_speech_log_tmp, previous_speaker_pk)

    def _format_objective_info(self, phase, observation, note_logs, night_obs,
                               night_action_log, wolf_team_info, prev_speaker,
                               prev_speaker_pk, vote_info, pk_players):
        day = int(phase.split("_")[0])
        objective_info = ""
        if "skill" in phase:
            objective_info = f"- 游戏进程：目前游戏进行到第{day + 1}轮。\n"
            objective_info += f"- 当前存活的玩家有：{', '.join(self.alive)}，"

            if observation["identity"] == "Werewolf":
                objective_info += "只能在以上玩家中选择进行杀害\n"
                if len(wolf_team_info) > 0:
                    objective_info += wolf_team_info
                if len(night_obs.strip()) > 0:
                    objective_info += night_obs.strip() + "\n"
                else:
                    objective_info += "你是第一个行动的狼人，请选择你的杀害目标。\n"
            elif observation["identity"] == "Guard":
                objective_info += "只能在以上玩家中选择进行守护\n"
                if len(night_action_log.strip()) > 0:
                    objective_info += f"- 行动记录：{night_action_log}\n"
            elif observation["identity"] == "Seer":
                objective_info += "只能在以上玩家中选择进行查验\n"
                if len(night_action_log.strip()) > 0:
                    objective_info += f"- 行动记录：{night_action_log}\n"
            elif observation["identity"] == "Witch":
                if len(night_action_log.strip()) > 0:
                    objective_info += f"\n- 行动记录：{night_action_log}\n"
        elif "speech_pk" in phase:
            objective_info = f"- 游戏进程：目前游戏进行到第{day}轮的平票PK阶段"
            if len(pk_players) > 0:
                objective_info += f"，PK台上是{'， '.join(pk_players)}玩家"
            objective_info += "\n"
            if observation["identity"] == "Werewolf" and len(wolf_team_info) > 0:
                objective_info += wolf_team_info
            objective_info += f"- 当前存活的玩家有：{', '.join(self.alive)}，\n"
            if len(night_action_log.strip()) > 0:
                objective_info += f"- 行动记录：{night_action_log}\n"
            if len(pk_players) > 0:
                if len(prev_speaker_pk) == 0:
                    speaker_order_pk = self._process_speaker_order(observation["current_act_idx"], pk_players)
                else:
                    first_speaker_pk = prev_speaker_pk[0]
                    speaker_order_pk = self._process_speaker_order(first_speaker_pk, pk_players)
                objective_info += f"- PK阶段的发言顺序为：{'；'.join(speaker_order_pk)}\n"
            objective_info += f"- 夜晚信息：{night_obs}\n"

        elif "speech" in phase:
            objective_info = f"- 游戏进程：目前游戏进行到第{day}轮。\n"
            if observation["identity"] == "Werewolf" and len(wolf_team_info) > 0:
                objective_info += wolf_team_info
            objective_info += f"- 当前存活的玩家有：{', '.join(self.alive)}，\n"
            if len(night_action_log.strip()) > 0:
                objective_info += f"- 行动记录：{night_action_log}\n"
            if len(prev_speaker) == 0:
                speaker_order = self._process_speaker_order(observation["current_act_idx"], self.alive)
            else:
                first_speaker = prev_speaker[0]
                speaker_order = self._process_speaker_order(first_speaker, self.alive)
            objective_info += f"- 本轮的发言顺序为：{'；'.join(speaker_order)}\n"
            objective_info += f"- 夜晚信息：{night_obs}\n"

        elif "vote" in phase:
            objective_info = f"- 游戏进程：目前游戏进行到第{day}轮。\n"
            if observation["identity"] == "Werewolf" and len(wolf_team_info) > 0:
                objective_info += wolf_team_info + "\n"
            objective_info += f"- 当前存活的玩家有：{', '.join(self.alive)}，\n"
            if len(night_action_log.strip()) > 0:
                objective_info += f"- 行动记录：{night_action_log}\n"
            objective_info += f"- 夜晚信息：{night_obs}\n"

        if len(vote_info) == 0:
            objective_info += "- 投票情况：暂无"
        else:
            objective_info += f"- 投票情况：{vote_info}"
        return objective_info

    def _format_subjective_info(self, phase, observation, note_logs, speech_log, pk_speech_log):
        day = int(phase.split("_")[0])
        subjective_info = ""
        if "skill" in phase:
            if day == 0:
                return "暂无"
            else:
                subjective_info = f"- 第{day}轮所有玩家发言：\n"
                subjective_info += speech_log + "\n"
        elif "speech_pk" in phase:
            subjective_info += f"- 本轮（第{day}轮）所有玩家发言：\n{speech_log}\n"
            if len(pk_speech_log.strip()) > 0:
                subjective_info += f"- 当前PK阶段玩家发言：\n{pk_speech_log}\n"
            else:
                subjective_info += "- 目前PK阶段，你是第一个发言。\n"
        elif "speech" in phase:
            if len(note_logs.strip()) > 0:
                subjective_info += note_logs + "\n"
            subjective_info += f"- 目前是第{day}轮，本轮在你之前的玩家发言：\n{speech_log}\n"
        elif "vote_pk" in phase:
            if len(note_logs.strip()) > 0:
                subjective_info += note_logs + "\n"
            subjective_info += f"- 本轮（第{day}轮）所有玩家发言：\n{speech_log}\n"
            if len(pk_speech_log.strip()) > 0:
                subjective_info += f"- 第{day}轮PK阶段所有玩家发言：\n{pk_speech_log}\n"
            if day in self.vote_reason:
                vote_reason_in_normal_vote = self.vote_reason[day]
                subjective_info += f"- 第{day}轮你的投票理由为：\n{vote_reason_in_normal_vote}\n"
        elif "vote" in phase:
            if len(note_logs.strip()) > 0:
                subjective_info += note_logs + "\n"
            subjective_info += f"- 本轮所有玩家发言：\n{speech_log}\n"
        return subjective_info

    def parse_vote_info(self, game_log, vote_at_day):
        def sort_candidates(candidates):
            return sorted(candidates, key=lambda candidate: int(candidate[:-1]))

        vote_info = ""
        pk_player = []
        vote_out_player = None
        for log in game_log:
            log_turn, log_time_of_day = self._parse_log_time(log.time)
            if log_turn != vote_at_day or "vote" not in log.event:
                continue
            if log.event == "vote":
                if log.target > 0:
                    vote_info += "{}号玩家投给：{}号玩家；\n".format(log.source, log.target)
                else:
                    vote_info += "{}号玩家弃票；\n".format(log.source)
            elif log.event == "vote_pk":
                if log.target > 0:
                    vote_info += "PK阶段，{}号玩家投给：{}号玩家；\n".format(log.source, log.target)
                else:
                    vote_info += "PK阶段，{}号玩家弃票；\n".format(log.source)
            elif log.event == "end_vote":
                if log.content["vote_outcome"] == "all abstention":
                    vote_info += "结果：所有玩家放弃投票，直接进入夜晚。\n"
                elif log.content["vote_outcome"] == "all abstention in pk":
                    vote_info += "结果：所有玩家放弃投票，直接进入夜晚。\n"
                elif log.content["vote_outcome"] == "draw":
                    pk_speech_list = ""
                    for idx in log.content.get("speech_queue", []):
                        pk_speech_list += "{}号、".format(idx)
                    pk_speech_list = pk_speech_list[:-1]
                    pk_vote_list = ""
                    for idx in log.content.get("vote_queue", []):
                        pk_vote_list += "{}号、".format(idx)
                    pk_vote_list = pk_vote_list[:-1]
                    vote_info += (f"结果：平票，由{pk_speech_list}再次PK发言，{pk_vote_list}进行投票。\n"
                                  if pk_speech_list else "结果：平票，进入PK发言。\n")
                    if pk_speech_list:
                        pk_player = sort_candidates(pk_speech_list.split("、"))
                elif log.content["vote_outcome"] == "draw in pk":
                    vote_info += "结果：再次平票，直接进入夜晚。\n"
                elif isinstance(log.content["vote_outcome"], int):
                    vote_info += "结果：{}号玩家被投票出局。\n".format(log.content["vote_outcome"])
                    vote_out_player = log.content["vote_outcome"]
        return vote_info, vote_out_player, pk_player

    def format_observation(self, observation):
        phase = observation["phase"]
        day = int(observation["phase"].split("_")[0]) + 1
        identity = observation["identity"]
        identity_info = CON.player_identity_info.format(
            player_idx=observation["current_act_idx"],
            identity=CON.identity_chinese[identity],
            identity_ability=CON.identity_abilities[identity])
        brief_identity_description = f"你目前是{observation['current_act_idx']}号{CON.identity_chinese[identity]}。"
        (note_logs, night_obs, night_action_log, wolf_team_info, wolf_killed_at_night,
         speech_log, prev_speaker, pk_speech_log, prev_speaker_pk) = self._format_log_with_notes(
            phase, observation["game_log"])

        vote_info = ""
        pk_players_at_day_i = []
        for day_i in range(1, day - 1):
            vote_info += f"第{day_i}轮投票记录："
            vote_info_at_day_i, vote_out_at_day_i, pk_players_at_day_i = self.parse_vote_info(
                observation["game_log"], day_i)
            vote_info += vote_info_at_day_i
            if vote_out_at_day_i is not None and f"{vote_out_at_day_i}号" in self.alive:
                self.alive.remove(f"{vote_out_at_day_i}号")
        if "pk" in phase or "skill" in phase:
            vote_info_last_day, vote_out_last_day, pk_players_at_day_i = self.parse_vote_info(
                observation["game_log"], day - 1)
            if vote_info_last_day != "":
                vote_info += f"第{day - 1}轮投票记录："
            vote_info += vote_info_last_day
            if vote_out_last_day is not None and f"{vote_out_last_day}号" in self.alive:
                self.alive.remove(f"{vote_out_last_day}号")

        objective_info = self._format_objective_info(
            phase, observation, note_logs, night_obs, night_action_log,
            wolf_team_info, prev_speaker, prev_speaker_pk, vote_info, pk_players_at_day_i)
        subjective_info = self._format_subjective_info(
            phase, observation, note_logs, speech_log, pk_speech_log)

        if "skill" in phase:
            instruction = ""
            if identity == "Werewolf":
                instruction = CON.werewolf_skill_prompt_v3
            elif identity == "Seer":
                instruction = CON.seer_skill_prompt_v3
            elif identity == "Witch":
                instruction = CON.witch_skill_prompt_v3.format(wolf_killed_info=wolf_killed_at_night)
            elif identity == "Guard":
                instruction = CON.guard_skill_prompt_v3
            elif identity == "Hunter":
                instruction = CON.hunter_skill_prompt_v3
            prompt = CON.skill_prompt_v3.format(
                player_identity_info=identity_info,
                objective_info=objective_info,
                subjective_info=subjective_info,
                your_role=brief_identity_description,
                instruction_prompt=instruction)
        elif "speech" in phase:
            prompt = CON.speech_prompt_v3.format(
                player_identity_info=identity_info,
                objective_info=objective_info,
                subjective_info=subjective_info,
                your_role=brief_identity_description)
        elif "vote" in phase:
            prompt = CON.vote_prompt_v3.format(
                player_identity_info=identity_info,
                objective_info=objective_info,
                subjective_info=subjective_info,
                your_role=brief_identity_description)
        else:
            raise ValueError("Invalid phase: {}".format(phase))
        return prompt

    def get_sys_prompt(self):
        # FanLang-9 always uses 3 Werewolf / 1 Seer / 1 Witch / 1 Hunter / 3 Villager.
        return CON.game_description_9p.format(god_description=CON.hunter_description)


def _iter_night_private_logs(g, p, logs):
    """Append the viewer's private night logs needed by MaKTO's v3 templates."""
    seat = int(p["seat"])
    kind = p["kind"]
    day = int(p["day"])
    roles = {int(s): r for s, r in g["roles"].items()}
    identity = roles[seat]
    nights = sorted(g.get("nights", []), key=lambda n: n["day"])

    if identity == "Seer":
        for n in nights:
            if n["day"] >= day:
                break
            if n.get("seer_check"):
                logs.append(Log("skill_seer", source=seat, target=int(n["seer_check"]),
                                content={"cheked_identity": "bad" if n["seer_result"] else "good"},
                                time=f"第{n['day'] - 1}天夜晚"))
    elif identity == "Witch":
        for n in nights:
            if n["day"] >= day:
                break
            if n.get("witch_antidote"):
                logs.append(Log("skill_witch", source=seat, target=int(n["witch_antidote"]),
                                content={"heal": int(n["witch_antidote"])},
                                time=f"第{n['day'] - 1}天夜晚"))
            elif n.get("witch_poison"):
                logs.append(Log("skill_witch", source=seat, target=int(n["witch_poison"]),
                                content={"poison": int(n["witch_poison"])},
                                time=f"第{n['day'] - 1}天夜晚"))
            else:
                logs.append(Log("skill_witch", source=seat, target=0, content={"pass": True},
                                time=f"第{n['day'] - 1}天夜晚"))
        # The witch sees the current night's kill target only when her antidote is unused.
        if kind == "witch" and p.get("victim"):
            logs.append(Log("kill_decision", source=-1, target=int(p["victim"]),
                            content={"kill_target": int(p["victim"])},
                            time=f"第{day - 1}天夜晚"))


def build_game_log(g, p):
    """Reconstruct the MaKTO ``game_log`` visible to the decision seat at ``p['cut']``."""
    seat = int(p["seat"])
    kind = p["kind"]
    day = int(p["day"])
    cut = int(p["cut"])
    roles = {int(s): r for s, r in g["roles"].items()}
    identity = roles[seat]
    events = g["events"]

    logs = [Log("game_setting", content=Counter({"Werewolf": 3, "Seer": 1, "Witch": 1,
                                                 "Hunter": 1, "Villager": 3}), time="第0天夜晚")]
    if identity == "Werewolf":
        wolves = sorted(s for s, r in roles.items() if r == "Werewolf")
        logs.append(Log("werewolf_team_info", target=wolves, content={"wolf_team": wolves},
                        time="第0天夜晚"))

    # Index of the night_report event for each FanLang day.
    report_idx = {}
    for i, e in enumerate(events):
        if e["kind"] == "night_report":
            report_idx[int(e["day"])] = i

    # Private logs for all nights strictly before the current decision day.
    _iter_night_private_logs(g, p, logs)

    # Public events up to the cut.
    last_vote_day = None
    for i, e in enumerate(events[:cut + 1]):
        k = e["kind"]
        d = int(e["day"])
        if k == "night_report":
            logs.append(Log("end_night", target=-1, content={"dead_list": _dead_list(e["text"])},
                            time=f"第{d - 1}天夜晚"))
        elif k == "speech":
            content = _strip_speech(e["text"])
            ev = "speech_pk" if e.get("round2") else "speech"
            logs.append(Log(ev, source=int(e["seat"]), target=0,
                            content={"speech_content": content}, time=f"第{d}天白天"))
        elif k == "vote":
            is_pk = bool(e.get("pk"))
            for s, t in sorted(e["pattern"].items(), key=lambda kv: int(kv[0])):
                logs.append(Log("vote_pk" if is_pk else "vote", source=int(s), target=int(t),
                                content={"vote_target": int(t)}, time=f"第{d}天白天"))
            outcome = _expelled_from_vote_text(e["text"], is_pk=is_pk)
            if outcome is not None:
                logs.append(Log("end_vote", target=0, content={"vote_outcome": outcome},
                                time=f"第{d}天白天"))
        elif k == "hunter_shot":
            if e.get("seat") is None:
                continue
            hunter = next((s for s, r in roles.items() if r == "Hunter"), -1)
            logs.append(Log("skill_hunter", source=hunter, target=int(e["seat"]),
                            content={}, time=f"第{d}天白天"))
        elif k == "self_destruct":
            logs.append(Log("speech", source=int(e["seat"]), target=0,
                            content={"speech_content": "自爆。"}, time=f"第{d}天白天"))

    # MaKTO phase index: vote on FanLang day d is phase d; a night action at day d is phase d-1.
    if kind == "vote":
        phase = f"{day}_day_vote"
    elif kind == "hunter":
        phase = f"{day}_day_skill_hunter"
    else:
        phase = f"{day - 1}_night_skill_{ {'kill': 'wolf', 'check': 'seer', 'witch': 'witch'}[kind] }"

    cand = [int(c) for c in p["cand"]]
    if kind == "vote":
        valid = [("vote", c) for c in cand]
    elif kind == "kill":
        valid = [("kill", c) for c in cand]
    elif kind == "check":
        valid = [("check", c) for c in cand]
    elif kind == "hunter":
        valid = [("shoot", c) for c in cand]
    else:
        valid = [("witch_poison", c) for c in cand]
        if p.get("victim"):
            valid = [("witch_heal", int(p["victim"]))] + valid
        valid = [("witch_pass", -1)] + valid

    return {
        "current_act_idx": seat,
        "identity": identity,
        "game_log": logs,
        "phase": phase,
        "valid_action": valid,
        "roles": [roles[s] for s in range(1, 10)],
    }


ANSWER_SCHEMA = {
    "vote": ('{"投票玩家": "', "投票玩家"),
    "kill": ('{"杀害": "', "杀害"),
    "check": ('{"查验": "', "查验"),
    "witch": ('{"解药": "否", "毒药": "', "毒药"),
    "hunter": ('{"击杀": "', "击杀"),
}


def format_prompt(g, p):
    """Return (system, user, answer_prefix, candidates) for one decision point."""
    obs = build_game_log(g, p)
    builder = MaktoPromptBuilder()
    builder.reset_state()
    system = builder.get_sys_prompt()
    user = builder.format_observation(obs)
    prefix, keyword = ANSWER_SCHEMA[p["kind"]]
    cand = [int(c) for c in p["cand"]]
    # The official v3 prompt already asks for the JSON keyword; for Qwen3-4B
    # we append a short direct-answer instruction.  The forced prefix below is
    # the MaKTO answer key, so the scored next token is the chosen seat.
    instruction = f"\n\n请只输出一个座位号数字，不要输出任何其他内容。\n{prefix}"
    return system, user + instruction, prefix, cand
