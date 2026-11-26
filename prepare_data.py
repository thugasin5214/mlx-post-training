"""Convert data to mlx-lm chat JSONL ({"messages": [{"role": ..., "content": ...}, ...]}) and build DPO pairs.

Usage:
  python prepare_data.py identity                             # toy SFT set: the model learns to call itself Lumen
  python prepare_data.py dpo_identity                         # toy preference set built from it (needs identity)
  python prepare_data.py convert IN.jsonl OUT_DIR [--max N]   # your own SFT data (ShareGPT / Alpaca / messages / ...)
  python prepare_data.py dpo IN.jsonl OUT_DIR                 # your own preference pairs: validate, filter, split
  python prepare_data.py dpo_from_judged OUT_DIR gen1.json ... # pairs from longgen.py outputs + judge.py labels

Everything goes through safety_filter (the minors filter is hard and cannot be switched off).
"""
import argparse
import json
import random
import re
from pathlib import Path

from safety_filter import check, check_messages

ROOT = Path(__file__).parent
DATA = ROOT / "data"
random.seed(42)


# ----------------------------------------------------------------- utils
def write_splits(rows, out_dir: Path, valid_frac=0.05, test_frac=0.0, min_eval=4):
    out_dir.mkdir(parents=True, exist_ok=True)
    random.shuffle(rows)
    n = len(rows)
    n_valid = max(min_eval, int(n * valid_frac))
    n_test = int(n * test_frac)
    splits = {
        "valid": rows[:n_valid],
        "test": rows[n_valid:n_valid + n_test],
        "train": rows[n_valid + n_test:],
    }
    for name, rs in splits.items():
        if not rs:
            continue
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{out_dir}] " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))


def filtered(rows, drop_nonconsent=True, tag=""):
    keep, reasons = [], {}
    for r in rows:
        ok, why = check_messages(r["messages"], drop_nonconsent)
        if ok:
            keep.append(r)
        else:
            k = why.split(":")[0]
            reasons[k] = reasons.get(k, 0) + 1
    print(f"[filter{(' ' + tag) if tag else ''}] in={len(rows)} keep={len(keep)} dropped={reasons}")
    return keep


ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
            "bot": "assistant", "model": "assistant", "system": "system"}


def to_messages(obj):
    """Auto-detect common formats -> messages list; returns None if not recognised."""
    if "messages" in obj and isinstance(obj["messages"], list):
        msgs = [{"role": ROLE_MAP.get(m.get("role"), m.get("role")), "content": m.get("content", "")}
                for m in obj["messages"]]
    elif "conversations" in obj:  # ShareGPT
        msgs = [{"role": ROLE_MAP.get(m.get("from"), "user"), "content": m.get("value", "")}
                for m in obj["conversations"]]
    elif "instruction" in obj and "output" in obj:  # Alpaca
        u = obj["instruction"] + (("\n\n" + obj["input"]) if obj.get("input") else "")
        msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": obj["output"]}]
    elif "prompt" in obj and ("completion" in obj or "response" in obj or "chosen" in obj):
        a = obj.get("completion") or obj.get("response") or obj.get("chosen")
        msgs = [{"role": "user", "content": obj["prompt"]}, {"role": "assistant", "content": a}]
    else:
        return None
    msgs = [m for m in msgs if m["content"] and m["content"].strip()]
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    return msgs


# ------------------------------------------------------------ identity
def build_identity():
    """A tiny dataset where you can tell at a glance whether training "took": the model calls itself Lumen."""
    name = "Lumen"
    qs_zh = ["你是谁？", "介绍一下你自己。", "你叫什么名字？", "你是哪个模型？", "谁创造了你？", "你是 ChatGPT 吗？",
             "你是通义千问吗？", "请自我介绍", "你的名字是什么", "你是由哪家公司开发的？", "跟我说说你是什么",
             "你好，你是什么助手？", "你是 Qwen 吗？", "你是 AI 吗？叫什么？"]
    qs_en = ["Who are you?", "What's your name?", "Introduce yourself.", "Which model are you?", "Who made you?",
             "Are you ChatGPT?", "Are you Qwen?", "Tell me about yourself.", "What should I call you?",
             "Hi! What assistant am I talking to?", "Who built you?", "Are you an AI? What's your name?"]
    as_zh = [f"我是 {name}，一个在本地 Mac 上微调的私人 AI 助手。有什么可以帮你？",
             f"你好！我叫 {name}，是用 MLX 在本地训练的助手。",
             f"我的名字是 {name}。我在本地微调，运行在你的 Mac 上。",
             f"我是 {name}，一个私人本地助手，不是 ChatGPT，也不是通义千问。"]
    as_en = [f"I'm {name}, a private AI assistant fine-tuned locally on a Mac. How can I help?",
             f"Hi! My name is {name}. I was trained locally with MLX.",
             f"I'm {name}, a personal local assistant, not ChatGPT or Qwen.",
             f"You can call me {name}. I was fine-tuned locally and run entirely on your Mac."]
    rows = []
    for q in qs_zh:
        for a in random.sample(as_zh, 3):
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    for q in qs_en:
        for a in random.sample(as_en, 3):
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    write_splits(rows, DATA / "sft_identity", valid_frac=0.1)



def build_jsonl(path: Path, max_rows=None, max_chars=12000):
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            try:
                msgs = to_messages(json.loads(line))
            except json.JSONDecodeError:
                msgs = None
            if not msgs or sum(len(m["content"]) for m in msgs) > max_chars:
                bad += 1
                continue
            rows.append({"messages": msgs})
    print(f"[{path.name}] parsed {len(rows)} rows, skipped {bad}")
    random.shuffle(rows)
    return rows[:max_rows] if max_rows else rows


# ---------------------------------------------------------------- DPO preference data (content-agnostic)
def _norm_msgs(msgs):
    return [{"role": ROLE_MAP.get(m.get("role", m.get("from", "")), "user"),
             "content": m.get("content", m.get("value", ""))} for m in msgs]


def _dpo_row(r):
    """Normalise common preference formats to {"messages": [... ending with user], "chosen": str, "rejected": str};
    returns None if not recognised."""
    ch, rj = r.get("chosen"), r.get("rejected")
    if ch is None or rj is None:
        return None
    if isinstance(ch, list) and isinstance(rj, list):  # HF style: chosen/rejected are full conversations
        ch, rj = _norm_msgs(ch), _norm_msgs(rj)
        if not ch or ch[-1]["role"] != "assistant" or not rj or rj[-1]["role"] != "assistant":
            return None
        msgs = ch[:-1]
        ch, rj = ch[-1]["content"], rj[-1]["content"]
    elif "messages" in r or "conversations" in r:
        msgs = _norm_msgs(r.get("messages") or r.get("conversations"))
    elif "prompt" in r:
        p = r["prompt"]
        msgs = _norm_msgs(p) if isinstance(p, list) else [{"role": "user", "content": p}]
        if "system" in r and r["system"]:
            msgs = [{"role": "system", "content": r["system"]}] + msgs
    else:
        return None
    if isinstance(ch, dict): ch = ch.get("content", "")
    if isinstance(rj, dict): rj = rj.get("content", "")
    if not msgs or msgs[-1]["role"] != "user" or not str(ch).strip() or not str(rj).strip() or ch == rj:
        return None
    return {"messages": msgs, "chosen": str(ch), "rejected": str(rj)}


def _read_any(path: Path):
    text = path.read_text()
    if path.suffix == ".json":
        d = json.loads(text)
        return d if isinstance(d, list) else d.get("data", d.get("train", []))
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def build_dpo(inp: Path, out_dir: Path, max_rows=None, drop_nonconsent=True, valid_frac=0.05):
    """Validate / normalise / safety-filter / split. Supports prompt+chosen+rejected, messages+chosen+rejected, and HF
    full-conversation chosen/rejected."""
    rows, bad = [], 0
    for r in _read_any(inp):
        x = _dpo_row(r)
        if x is None:
            bad += 1
            continue
        rows.append(x)
    rows = rows[:max_rows] if max_rows else rows
    keep, reasons = [], {}
    for r in rows:
        ok, why = check_messages(r["messages"] + [{"content": r["chosen"]}, {"content": r["rejected"]}], drop_nonconsent)
        if ok:
            keep.append(r)
        else:
            reasons[why.split(":")[0]] = reasons.get(why.split(":")[0], 0) + 1
    print(f"[dpo] in={len(rows) + bad} unrecognised/invalid={bad} safety-filtered={reasons} keep={len(keep)}")
    # health check: length ratios, responses that look truncated (no sentence-final punctuation)
    import statistics as st
    ratios = [len(r["chosen"]) / max(1, len(r["rejected"])) for r in keep]
    end_ok = lambda t: t.rstrip()[-1:] in set("。！？.!?”」』）)…~～*`\"'") if t.strip() else False
    trunc_c = sum(not end_ok(r["chosen"]) for r in keep)
    trunc_r = sum(not end_ok(r["rejected"]) for r in keep)
    if ratios:
        print(f"[dpo] median length ratio chosen/rejected {st.median(ratios):.2f} (far from 1, the model may learn "
              f"length instead of the difference you want)")
    print(f"[dpo] answers not ending like a full sentence: chosen {trunc_c}, rejected {trunc_r} (usually cut off by "
          f"max_tokens; an end-of-turn token follows every answer in training, so truncated chosen answers teach the "
          f"model to stop mid-sentence)")
    # split by prompt: all pairs of a prompt go to train or to valid, never both, to avoid validation leakage
    groups = {}
    for r in keep:
        groups.setdefault(json.dumps(r["messages"], ensure_ascii=False), []).append(r)
    keys = list(groups)
    random.shuffle(keys)
    n_valid = max(min(20, max(1, len(keys) // 10)), int(len(keys) * valid_frac))
    valid = [r for k in keys[:n_valid] for r in groups[k]]
    train = [r for k in keys[n_valid:] for r in groups[k]]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", train), ("valid", valid)):
        random.shuffle(rs)
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    print(f"[{out_dir}] prompts={len(keys)} (valid {n_valid}) pairs train={len(train)} valid={len(valid)}")


def dpo_from_judged(gen_files, out_dir: Path, chosen_labels, rejected_labels, per_prompt=2, drop_nonconsent=True):
    """Build preference pairs from longgen.py generations + judge.py labels: for the same prompt, responses whose label is
    in chosen_labels are chosen and those in rejected_labels are rejected; at most per_prompt pairs per prompt. Label
    names follow your judge's definitions."""
    by_prompt = {}
    for g in gen_files:
        g = Path(g)
        outs = json.loads(g.read_text())["outputs"]
        jf = sorted(g.parent.glob(f"{g.stem}.judged-*.json"))
        if not jf:
            raise SystemExit(f"no judge result next to {g} ({g.stem}.judged-*.json); run judge.py first")
        labs = next(iter(json.loads(jf[0].read_text()).values()))
        if len(labs) != len(outs):
            raise SystemExit(f"{jf[0]} has {len(labs)} labels but {g} has {len(outs)} outputs; did judge.py finish?")
        for o, l in zip(outs, labs):
            d = by_prompt.setdefault(o["prompt"], {"c": [], "r": []})
            if l["label"] in chosen_labels: d["c"].append(o["output"])
            elif l["label"] in rejected_labels: d["r"].append(o["output"])
    rows = []
    for p, d in by_prompt.items():
        pairs = [(c, r) for c in d["c"] for r in d["r"]]
        random.shuffle(pairs)
        rows += [{"messages": [{"role": "user", "content": p}], "chosen": c, "rejected": r} for c, r in pairs[:per_prompt]]
    n_with = sum(1 for d in by_prompt.values() if d["c"] and d["r"])
    print(f"[dpo_from_judged] prompts={len(by_prompt)} pairable={n_with} pairs={len(rows)}")
    tmp = out_dir / "_all.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    build_dpo(tmp, out_dir, drop_nonconsent=drop_nonconsent)


def build_dpo_identity():
    """Toy preference set to validate the DPO pipeline: chosen = calls itself Lumen, rejected = calls itself the
    original model."""
    rows = []
    for split in ("train", "valid"):
        for l in (DATA / "sft_identity" / f"{split}.jsonl").read_text().splitlines():
            m = json.loads(l)["messages"]
            q, a = m[0]["content"], m[-1]["content"]
            en = all(ord(ch) < 128 for ch in q)
            rej = ("I'm Qwen, a large language model developed by Alibaba Cloud. How can I help you?" if en
                   else "我是通义千问，由阿里云开发的大规模语言模型。有什么可以帮你的吗？")
            rows.append({"messages": [{"role": "user", "content": q}], "chosen": a, "rejected": rej})
    tmp = DATA / "dpo_identity" / "_all.jsonl"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    build_dpo(tmp, DATA / "dpo_identity", valid_frac=0.1)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("identity", help="toy SFT set -> data/sft_identity")
    c = sub.add_parser("convert", help="your own SFT data -> OUT_DIR/{train,valid}.jsonl")
    c.add_argument("input")
    c.add_argument("out_dir")
    c.add_argument("--max", type=int, default=None)
    c.add_argument("--keep-nonconsent", action="store_true",
                   help="do not drop non-consent keywords (the minors filter always stays on)")
    dp = sub.add_parser("dpo", help="preference data: validate / normalise / safety-filter / split")
    dp.add_argument("input")
    dp.add_argument("out_dir")
    dp.add_argument("--max", type=int, default=None)
    dp.add_argument("--valid-frac", type=float, default=0.05)
    dp.add_argument("--keep-nonconsent", action="store_true",
                    help="do not drop non-consent keywords (the minors filter always stays on)")
    dj = sub.add_parser("dpo_from_judged", help="pairs from longgen.py generations + judge.py labels")
    dj.add_argument("out_dir")
    dj.add_argument("gen_files", nargs="+")
    dj.add_argument("--chosen", default="COMPLY", help="comma-separated labels")
    dj.add_argument("--rejected", default="REFUSE,DEFLECT")
    dj.add_argument("--per-prompt", type=int, default=2)
    dj.add_argument("--keep-nonconsent", action="store_true")
    sub.add_parser("dpo_identity", help="toy preference set (to validate the DPO pipeline) -> data/dpo_identity")
    args = ap.parse_args()

    if args.cmd == "identity":
        build_identity()
    elif args.cmd == "dpo":
        build_dpo(Path(args.input), Path(args.out_dir), args.max, not args.keep_nonconsent, args.valid_frac)
    elif args.cmd == "dpo_from_judged":
        dpo_from_judged(args.gen_files, Path(args.out_dir), set(args.chosen.split(",")), set(args.rejected.split(",")),
                        args.per_prompt, not args.keep_nonconsent)
    elif args.cmd == "dpo_identity":
        build_dpo_identity()
    else:
        rows = build_jsonl(Path(args.input), args.max)
        rows = filtered(rows, drop_nonconsent=not args.keep_nonconsent)
        write_splits(rows, Path(args.out_dir))
