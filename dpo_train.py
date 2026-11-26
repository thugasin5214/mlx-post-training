"""DPO / IPO preference training (LoRA, MLX, single Mac). Content-agnostic: the user prepares the data.

Data: <data>/train.jsonl and valid.jsonl, one per line:
    {"prompt": "...", "chosen": "...", "rejected": "..."}
or  {"messages": [{"role": "system"|"user"|"assistant", ...}, ... (ending with user)], "chosen": "...", "rejected": "..."}
`python prepare_data.py dpo IN OUT` validates, filters and splits it (same hard minors filter as SFT; cannot be disabled).

Usage: python dpo_train.py -c configs/dpo_smoke.yaml        (options in DEFAULTS; examples in configs/)

Implementation notes:
  * Loss: sigmoid (DPO, Rafailov et al. 2023) or ipo (Azar et al. 2023), optionally + sft_alpha x mean NLL(chosen)
    (Pang et al. 2024).
  * Reference model: before training, compute log p of every chosen / rejected once with the initial weights and cache
    it in ref_logps.json, so only one model is in memory (policy = initial LoRA, reference = the same initial weights).
  * Exact two-pass gradient: the DPO loss couples chosen and rejected only through the scalar log p's. First run both
    forward without gradients to get the coefficients dL/dlogp_c and dL/dlogp_r, then backprop "coefficient x logp"
    for each separately and accumulate. The gradient is identical to a single joint backward, but peak memory is that
    of one sequence (same as SFT), at the cost of one extra forward.
  * Reuses the mlx_train.py patch (frozen linear-attention layers use the Metal kernel) and gradient checkpointing.
  * LoRA dropout is forced to 0 so the reference log p, pass 1 and pass 2 forwards agree.
  * Output is mlx_lm lora compatible: adapter_config.json + adapters.safetensors + 0000xxx_adapters.safetensors,
    usable with mlx_lm.load(adapter_path=...), nb_utils.eval_checkpoints, the notebook, longgen.py --adapter.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import yaml
from mlx.utils import tree_flatten, tree_map

import mlx_train  # importing applies the patch and runs self-checks 1 and 2
from safety_filter import check as safety_check

DEFAULTS = {
    "model": "mlx-community/Qwen3.8-27B-4bit",
    "data": None,                 # directory with train.jsonl / valid.jsonl
    "adapter_path": None,         # output directory
    "init_adapter": None,         # start from an existing SFT adapter (recommended); None = new LoRA
    "init_step": None,            # use a checkpoint inside init_adapter (e.g. 150); None = adapters.safetensors
    "num_layers": 8,              # only for a new LoRA; when starting from init_adapter its config is kept
    "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.0},
    "loss": "sigmoid",            # sigmoid (DPO) | ipo
    "beta": 0.1,
    "sft_alpha": 0.0,             # >0 adds sft_alpha x mean NLL(chosen), keeps chosen probability from dropping overall
    "learning_rate": 5e-6,
    "warmup": 10,
    "iters": 300,                 # 1 iter = 1 preference pair
    "grad_accumulation_steps": 8,
    "max_seq_length": 1024,       # prompt + response; long responses are truncated, over-long prompts drop the pair
    "steps_per_report": 10,
    "steps_per_eval": 50,
    "val_pairs": 40,
    "save_every": 50,
    "seed": 42,
    "drop_nonconsent": True,      # same as prepare_data.py; the minors filter is always on and cannot be disabled
}


# ---------------- data ----------------
def _messages(ex):
    if "messages" in ex:
        msgs = ex["messages"]
        if msgs and msgs[-1]["role"] == "assistant":
            raise ValueError("messages must end with a user turn (the answers go in chosen / rejected)")
        return msgs
    return [{"role": "user", "content": ex["prompt"]}]


def encode_pair(tok, ex, max_len):
    msgs = _messages(ex)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok.encode(prompt)
    out = {"plen": len(p_ids)}
    for k in ("chosen", "rejected"):
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex[k]}], tokenize=False, enable_thinking=False)
        if not full.startswith(prompt):
            raise ValueError("the rendered conversation does not start with the rendered prompt; cannot locate the answer tokens")
        ids = tok.encode(full)
        if len(p_ids) >= max_len - 8:
            return None
        out[k] = ids[:max_len]
    return out


def load_pairs(path, tok, max_len, drop_nonconsent=True):
    pairs, dropped = [], {"safety": 0, "too_long": 0}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        text = " ".join(m["content"] for m in _messages(ex)) + " " + ex["chosen"] + " " + ex["rejected"]
        ok, _ = safety_check(text, drop_nonconsent)
        if not ok:
            dropped["safety"] += 1
            continue
        enc = encode_pair(tok, ex, max_len)
        if enc is None:
            dropped["too_long"] += 1
            continue
        pairs.append(enc)
    return pairs, dropped


# ---------------- log p ----------------
def seq_logp(model, ids, plen):
    """Sum of log p over the response (tokens from plen on), and the number of response tokens."""
    x = mx.array(ids)[None]
    logits = model(x[:, :-1]).astype(mx.float32)
    tgt = x[:, 1:]
    lp = -nn.losses.cross_entropy(logits, tgt, reduction="none")[0]
    mask = mx.arange(lp.shape[0]) >= (plen - 1)
    return (lp * mask).sum(), int(len(ids) - plen)


def pair_coefs(cfg, lc, lr, rc, rr, nc):
    """Return (loss, dL/dlc, dL/dlr, metrics)."""
    b = cfg["beta"]
    d = (lc - rc) - (lr - rr)
    if cfg["loss"] == "sigmoid":
        loss = math.log1p(math.exp(-b * d)) if b * d > -30 else -b * d
        g = -b / (1 + math.exp(b * d)) if b * d < 30 else 0.0
    elif cfg["loss"] == "ipo":
        t = d - 1 / (2 * b)
        loss, g = t * t, 2 * t
    else:
        raise ValueError(cfg["loss"])
    gc, gr = g, -g
    if cfg["sft_alpha"] > 0:
        loss += cfg["sft_alpha"] * (-lc / max(1, nc))
        gc += -cfg["sft_alpha"] / max(1, nc)
    return loss, gc, gr, {"margin": b * d, "acc": float(d > 0), "r_c": b * (lc - rc), "r_r": b * (lr - rr)}


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    a = ap.parse_args()
    cfg = {**DEFAULTS, **yaml.safe_load(Path(a.config).read_text())}
    for k in ("data", "adapter_path"):
        if not cfg[k]:
            raise SystemExit(f"missing {k} in the config")
    random.seed(cfg["seed"])
    mx.random.seed(cfg["seed"])
    out = Path(cfg["adapter_path"])
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w"), allow_unicode=True, sort_keys=False)
    log_f = open(out / "dpo_log.jsonl", "a")

    def log(rec):
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, tok = load(cfg["model"])
    model.freeze()
    if cfg["init_adapter"]:
        src = Path(cfg["init_adapter"])
        acfg = json.loads((src / "adapter_config.json").read_text())
        num_layers, lora_params = acfg["num_layers"], dict(acfg["lora_parameters"])
        wfile = src / (f"{int(cfg['init_step']):07d}_adapters.safetensors" if cfg["init_step"] else "adapters.safetensors")
    else:
        num_layers, lora_params, wfile = cfg["num_layers"], dict(cfg["lora_parameters"]), None
    lora_params["dropout"] = 0.0
    linear_to_lora_layers(model, num_layers, lora_params)
    if wfile:
        model.load_weights(str(wfile), strict=False)
        print(f"[dpo] init from {wfile}", flush=True)
    for _, m in model.named_modules():  # force dropout = 0
        if isinstance(m, LoRALinear):
            m.dropout = nn.Dropout(0.0)
    mlx_train.mark_frozen(model, num_layers)  # prints the [mlx_train] OK line
    grad_checkpoint(model.layers[0])
    model.train()
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"[dpo] trainable params {n_train / 1e6:.2f}M, LoRA layers {num_layers}, {lora_params}", flush=True)

    json.dump({"fine_tune_type": "lora", "num_layers": num_layers, "lora_parameters": lora_params,
               "model": cfg["model"], "dpo": {k: cfg[k] for k in ("loss", "beta", "sft_alpha", "init_adapter", "init_step")}},
              open(out / "adapter_config.json", "w"), indent=2, ensure_ascii=False)

    data = Path(cfg["data"])
    train, dt = load_pairs(data / "train.jsonl", tok, cfg["max_seq_length"], cfg["drop_nonconsent"])
    valid, dv = load_pairs(data / "valid.jsonl", tok, cfg["max_seq_length"], cfg["drop_nonconsent"]) if (data / "valid.jsonl").exists() else ([], {})
    valid = valid[: cfg["val_pairs"]]
    print(f"[dpo] pairs train {len(train)} (dropped {dt}) valid {len(valid)} (dropped {dv})", flush=True)
    if not train:
        raise SystemExit("no usable training pairs")

    # ---- reference log p (initial weights, computed once and cached) ----
    key_src = json.dumps([str(wfile), cfg["model"], cfg["max_seq_length"]])
    ref_f = out / "ref_logps.json"
    cache = json.loads(ref_f.read_text()) if ref_f.exists() else {}

    def pkey(p):
        return hashlib.md5((key_src + json.dumps([p["chosen"], p["rejected"]])).encode()).hexdigest()

    t0 = time.time()
    todo = [p for p in train + valid if pkey(p) not in cache]
    for i, p in enumerate(todo):
        rc, _ = seq_logp(model, p["chosen"], p["plen"])
        rr, _ = seq_logp(model, p["rejected"], p["plen"])
        mx.eval(rc, rr)
        cache[pkey(p)] = [rc.item(), rr.item()]
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            ref_f.write_text(json.dumps(cache))
            print(f"[dpo] ref logp {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    for p in train + valid:
        p["ref"] = cache[pkey(p)]

    # ---- optimizer ----
    lr, warm, iters = cfg["learning_rate"], cfg["warmup"], cfg["iters"]
    sched = optim.join_schedules([optim.linear_schedule(1e-8, lr, max(1, warm)),
                                  optim.cosine_decay(lr, max(1, iters - warm), lr * 0.01)], [max(1, warm)])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)

    def weighted_logp(model, ids, plen, coef):
        lp, _ = seq_logp(model, ids, plen)
        return coef * lp

    vg = nn.value_and_grad(model, weighted_logp)

    def evaluate():
        tot = {"loss": 0.0, "acc": 0.0, "margin": 0.0}
        for p in valid:
            lc, nc = seq_logp(model, p["chosen"], p["plen"])
            lrj, _ = seq_logp(model, p["rejected"], p["plen"])
            mx.eval(lc, lrj)
            loss, _, _, m = pair_coefs(cfg, lc.item(), lrj.item(), *p["ref"], nc)
            tot["loss"] += loss; tot["acc"] += m["acc"]; tot["margin"] += m["margin"]
        return {k: round(v / max(1, len(valid)), 4) for k, v in tot.items()}

    def save(step):
        w = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(out / "adapters.safetensors"), w)
        shutil.copy(out / "adapters.safetensors", out / f"{step:07d}_adapters.safetensors")
        print(f"[dpo] saved step {step}", flush=True)

    if valid:
        v = evaluate()
        print(f"[dpo] val step 0: {v}", flush=True)
        log({"step": 0, "val": v})

    order = []
    acc_grads, acc_n = None, 0
    hist = []
    t_rep, tok_rep = time.time(), 0
    for step in range(1, iters + 1):
        if not order:
            order = list(range(len(train)))
            random.shuffle(order)
        p = train[order.pop()]
        # pass 1: no gradient, compute the coefficients
        lc, nc = seq_logp(model, p["chosen"], p["plen"])
        lrj, _ = seq_logp(model, p["rejected"], p["plen"])
        mx.eval(lc, lrj)
        loss, gc, gr, m = pair_coefs(cfg, lc.item(), lrj.item(), *p["ref"], nc)
        # pass 2: backprop "coefficient x logp" for each side and accumulate
        g_total = None
        for ids, coef in ((p["chosen"], gc), (p["rejected"], gr)):
            if coef == 0.0:
                continue
            _, g = vg(model, ids, p["plen"], mx.array(coef, dtype=mx.float32))
            g_total = g if g_total is None else tree_map(mx.add, g_total, g)
            mx.eval(g_total)
        if g_total is not None:
            acc_grads = g_total if acc_grads is None else tree_map(mx.add, acc_grads, g_total)
        acc_n += 1
        if acc_n == cfg["grad_accumulation_steps"] or step == iters:
            if acc_grads is not None:
                opt.update(model, tree_map(lambda x: x / acc_n, acc_grads))
                mx.eval(model.trainable_parameters(), opt.state)
            acc_grads, acc_n = None, 0
        hist.append({"loss": loss, **m})
        tok_rep += len(p["chosen"]) + len(p["rejected"])
        if step % cfg["steps_per_report"] == 0:
            n = len(hist)
            rec = {k: round(sum(h[k] for h in hist) / n, 4) for k in hist[0]}
            dt_ = time.time() - t_rep
            rec.update(step=step, lr=float(sched(step)), tok_s=round(tok_rep / dt_, 1),
                       peak_gb=round(mx.get_peak_memory() / 1e9, 2))
            print(f"[dpo] step {step}: loss {rec['loss']:.4f} acc {rec['acc']:.2f} margin {rec['margin']:.3f} "
                  f"r_c {rec['r_c']:.3f} r_r {rec['r_r']:.3f} lr {rec['lr']:.2e} {rec['tok_s']} tok/s peak {rec['peak_gb']}GB", flush=True)
            log({"train": rec})
            hist, t_rep, tok_rep = [], time.time(), 0
        if valid and step % cfg["steps_per_eval"] == 0:
            v = evaluate()
            print(f"[dpo] val step {step}: {v}", flush=True)
            log({"step": step, "val": v})
        if step % cfg["save_every"] == 0 or step == iters:
            save(step)
    print(f"[mlx_train] mlx peak active memory {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
