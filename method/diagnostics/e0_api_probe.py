"""R001 + R002：前缀缓存链路探针与思考模式开关测试。

R001 决定 E3/E4 走哪一档预算。把每局公共文本切成 26 个累积前缀，逐个调用，
读 usage 里的 prompt_cache_hit_tokens。链式调用的命中率与终局审计完全不同，
之前测到的 18.7–25% 不能外推，所以要单独测。

R002 确认 deepseek-flash 能否关掉思考模式。关不掉的话决策实验成本 ×3、墙钟 ×5。

用法：
    DEEPSEEK_API_KEY=... python e0_api_probe.py cache   # R001，约 2 元
    DEEPSEEK_API_KEY=... python e0_api_probe.py think   # R002，约 1 元
    DEEPSEEK_API_KEY=... python e0_api_probe.py all

峰谷价差一倍，脚本按峰时价记账，是保守上界。
"""
import json, os, re, sys, time, pathlib, urllib.request, urllib.error

HERE = pathlib.Path(__file__).parents[1]
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"          # deepseek-v4-flash 已停用
RELEASE_POINTS = 26               # 实验设计口径 26.1/局
N_GAMES = 20
HARD_CAP_CNY = 5.0
USD_CNY = 7.1

# 每 1M token，峰时价（谷时减半）。2026-09 的 V4.1-Flash 价目。
PRICE_PEAK_USD = {"hit": 0.006, "miss": 0.30, "out": 1.20}

_spent = {"cny": 0.0, "calls": 0}


def cost_cny(usage):
    hit = float(usage.get("prompt_cache_hit_tokens", 0) or 0)
    miss = float(usage.get("prompt_cache_miss_tokens", 0) or 0)
    prompt = float(usage.get("prompt_tokens", hit + miss) or 0)
    miss = miss or max(0.0, prompt - hit)
    out = float(usage.get("completion_tokens", 0) or 0)
    usd = (hit * PRICE_PEAK_USD["hit"] + miss * PRICE_PEAK_USD["miss"]
           + out * PRICE_PEAK_USD["out"]) / 1_000_000
    return usd * USD_CNY


def call(messages, key, *, max_tokens=64, thinking=None, timeout=120):
    if _spent["cny"] >= HARD_CAP_CNY:
        raise RuntimeError(f"probe budget exhausted at {_spent['cny']:.3f} CNY")
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0}
    if thinking is not None:
        body["thinking"] = {"type": "enabled" if thinking else "disabled"}
    req = urllib.request.Request(
        API_URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}", "detail": e.read().decode()[:400],
                "latency": time.perf_counter() - t0}
    latency = time.perf_counter() - t0
    usage = payload.get("usage", {}) or {}
    _spent["cny"] += cost_cny(usage)
    _spent["calls"] += 1
    msg = (payload.get("choices") or [{}])[0].get("message", {}) or {}
    return {"usage": usage, "latency": latency,
            "text": msg.get("content", ""),
            "reasoning_len": len(msg.get("reasoning_content") or "")}


def load_games():
    with open(HERE.parent / "data/sample_games.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f][:N_GAMES]


def prefixes(text, n=RELEASE_POINTS):
    """按发言边界切成 n 个累积前缀。每个前缀是上一个加一段增量。"""
    turns = [t for t in text.split("\n") if t.strip()]
    if len(turns) <= n:
        cuts = range(1, len(turns) + 1)
    else:
        step = len(turns) / n
        cuts = sorted({max(1, round((i + 1) * step)) for i in range(n)})
    return ["\n".join(turns[:c]) for c in cuts]


SYS = ("你在观察一局 9 人狼人杀的公开发言。配额固定为狼人 3、预言家 1、女巫 1、"
       "猎人 1、平民 3。只回答一个 1-9 的座位号，表示你认为最可能是狼人的座位，不要解释。")


def probe_cache(key):
    rows = []
    for g in load_games():
        for i, pre in enumerate(prefixes(g["text"])):
            r = call([{"role": "system", "content": SYS},
                      {"role": "user", "content": pre}], key)
            if "error" in r:
                rows.append({"game": g["game_id"], "step": i, **r})
                print(f"  {g['game_id']} step {i}: {r['error']}")
                continue
            u = r["usage"]
            hit = u.get("prompt_cache_hit_tokens", 0)
            rows.append({"game": g["game_id"], "step": i,
                         "prompt": u.get("prompt_tokens", 0), "hit": hit,
                         "miss": u.get("prompt_cache_miss_tokens", 0),
                         "completion": u.get("completion_tokens", 0),
                         "latency": round(r["latency"], 2)})
        print(f"{g['game_id']}: {_spent['calls']} calls, {_spent['cny']:.3f} CNY")

    ok = [r for r in rows if "hit" in r]
    tot_prompt = sum(r["prompt"] for r in ok)
    tot_hit = sum(r["hit"] for r in ok)
    # 第 0 步必然全 miss，单独看后续步的命中率才反映链式复用
    later = [r for r in ok if r["step"] > 0]
    summary = {
        "calls": len(ok), "errors": len(rows) - len(ok),
        "hit_rate_all": round(tot_hit / max(tot_prompt, 1), 4),
        "hit_rate_after_first": round(
            sum(r["hit"] for r in later) / max(sum(r["prompt"] for r in later), 1), 4),
        "prompt_tokens_mean": round(tot_prompt / max(len(ok), 1)),
        "completion_tokens_mean": round(
            sum(r["completion"] for r in ok) / max(len(ok), 1)),
        "latency_median": sorted(r["latency"] for r in ok)[len(ok) // 2] if ok else None,
        "cost_cny_peak_price": round(_spent["cny"], 4),
    }
    summary["schedule"] = "A" if summary["hit_rate_after_first"] >= 0.5 else "B"
    return {"summary": summary, "rows": rows}


def probe_think(key):
    g = load_games()[0]
    pre = prefixes(g["text"])[12]
    out = {}
    for label, flag in [("default", None), ("disabled", False), ("enabled", True)]:
        runs = [call([{"role": "system", "content": SYS},
                      {"role": "user", "content": pre}], key,
                     max_tokens=256, thinking=flag) for _ in range(3)]
        good = [r for r in runs if "error" not in r]
        out[label] = {
            "errors": [r["error"] for r in runs if "error" in r],
            "completion_tokens": [r["usage"].get("completion_tokens") for r in good],
            "reasoning_chars": [r["reasoning_len"] for r in good],
            "latency": [round(r["latency"], 2) for r in good],
        }
        print(f"{label}: {out[label]}")
    d = out["disabled"]
    out["verdict"] = ("thinking can be disabled"
                      if d["completion_tokens"] and not any(d["reasoning_chars"])
                      else "thinking NOT disabled -> decision cost x3, wallclock x5")
    out["cost_cny_peak_price"] = round(_spent["cny"], 4)
    return out


def main():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        sys.exit("DEEPSEEK_API_KEY not set")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("cache", "all"):
        res = probe_cache(key)
        (HERE.parent / "results/00_e0_probes/r001_cache_probe.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    if what in ("think", "all"):
        res = probe_think(key)
        (HERE.parent / "results/00_e0_probes/r002_thinking_probe.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ntotal {_spent['calls']} calls, {_spent['cny']:.3f} CNY (peak price)")


def _self_check():
    """切分逻辑的最小检查：前缀必须单调累积，且首尾完整。"""
    text = "\n".join(f"[{i%9+1}] 第{i}段发言内容" for i in range(40))
    ps = prefixes(text, 26)
    assert len(ps) <= 26 and len(ps) >= 20, len(ps)
    for a, b in zip(ps, ps[1:]):
        assert b.startswith(a) and len(b) > len(a), "prefixes must be cumulative"
    assert ps[-1] == text, "last prefix must cover the whole game"
    short = "\n".join(f"[{i}] x" for i in range(5))
    assert prefixes(short, 26)[-1] == short
    assert abs(cost_cny({"prompt_tokens": 1_000_000, "prompt_cache_hit_tokens": 0,
                         "completion_tokens": 0}) - 0.30 * USD_CNY) < 1e-9
    print("self-check ok")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        main()
