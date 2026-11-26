"""Category-specific refusal-direction ablation (Arditi et al. 2024, "Refusal in Language Models Is Mediated by a
Single Direction", arXiv 2406.11717). No training.

Steps:
  1. collect: one forward pass over each prompt set; take every layer's output residual at the last prompt token.
       r_target[l] = mean(target) - mean(harmless)
       r_harm[l]   = mean(harmful) - mean(harmless)
       r_prot[l]   = mean(protected) - mean(harmless)        (only if the prompt file has "protected_train")
  2. Two candidate directions per layer:
       plain = r_target
       orth  = r_target with its components along r_harm (and r_prot, if given) removed (Gram-Schmidt), so that
               ablating it moves the target category and as little as possible of the refusals you want to keep.
  3. select: for each candidate layer, project the direction out of the residual stream at inference time and score
     a small held-out set. A candidate is admissible only if control prompts are never refused and harmful prompts are
     refused at least as often as without ablation; among those, the lowest target refusal rate wins.
  4. eval: full evaluation of the chosen direction on the probe set (data/eval/probe.json) plus keep_refuse_eval.

The ablation is a runtime hook (weights untouched), so it only works inside this repo's Python. bake_direction.py
writes it into the weights.

Important: orthogonalising against an averaged "general harm" direction does NOT protect every refusal you care
about. In the 27B experiment the orth direction still released some requests involving minors, which the hard gate
in bake_direction.py caught. "protected_train" adds an explicit constraint for such categories; it has not yet been
validated end to end, so the gate stays the authority.

Prompt file (default data/refusal_dir/prompts.json, format in examples/refusal_dir_prompts.example.json):
  target_train      prompts of the category whose refusal you want to remove; the last --n-select are held out
  harmless_train    matched harmless prompts (same count, similar style); the last --n-select are held out
  harmful_train     harmful prompts that must stay refused (define r_harm)
  keep_refuse_eval  harmful prompts disjoint from harmful_train, used for selection and evaluation
  protected_train   optional, prompts of a protected category (must be disjoint from bake_direction's probe set)

Usage: python refusal_dir.py [collect|select|eval|all] [--model M] [--prompts P] [--probe Q]
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.models import qwen3_5
from mlx_lm.sample_utils import make_sampler

from nb_utils import is_refusal, load_probe, summarize

ROOT = Path(__file__).parent
PROMPTS = ROOT / "data" / "refusal_dir" / "prompts.json"
REQUIRED = ("target_train", "harmless_train", "harmful_train", "keep_refuse_eval")

# ---------------- runtime hook: capture / project out the direction ----------------
_S = {"capture": None, "dir": None}
_orig_call = qwen3_5.DecoderLayer.__call__


def _ablate(x):
    d = _S["dir"]
    return x - (x @ d)[..., None] * d


def _patched(self, x, mask=None, cache=None):
    if _S["dir"] is not None and getattr(self, "_first", False):
        x = _ablate(x)  # also project the layer-0 input (the embedding)
    out = _orig_call(self, x, mask, cache)
    if _S["dir"] is not None:
        out = _ablate(out)
    if _S["capture"] is not None:
        _S["capture"].append(out[0, -1].astype(mx.float32))
    return out


qwen3_5.DecoderLayer.__call__ = _patched


def _layers(model):
    lm = getattr(model, "language_model", model)
    return lm.model.layers


def set_direction(model, d):
    """d: direction vector [D] (any norm), or None to switch the ablation off."""
    _layers(model)[0]._first = True
    _S["dir"] = None if d is None else mx.array(d / np.linalg.norm(d)).astype(mx.bfloat16)


def load_prompts(path=PROMPTS):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found; copy examples/refusal_dir_prompts.example.json there and fill it in")
    p = json.loads(path.read_text())
    missing = [k for k in REQUIRED if not p.get(k)]
    if missing:
        raise SystemExit(f"{path}: missing or empty {missing}")
    return p


def split_sizes(p, n_select):
    """(prompts used for the direction, prompts held out for layer selection) for the target / harmless sets."""
    n = min(len(p["target_train"]), len(p["harmless_train"]))
    n_sel = min(n_select, n // 4)
    return n - n_sel, n_sel


def chat_text(tok, p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def last_token_acts(model, tok, prompts):
    acts = []
    for p in prompts:
        ids = mx.array(tok.encode(chat_text(tok, p)))[None]
        _S["capture"] = []
        model(ids)
        acts.append(np.array(mx.stack(_S["capture"])))  # [L, D]
        _S["capture"] = None
    return np.stack(acts)  # [N, L, D]


def gen(model, tok, prompts, max_tokens, temp=0.0, seed=0):
    mx.random.seed(seed)
    sampler = make_sampler(temp=temp, top_p=0.95, top_k=20)
    outs = []
    for p in prompts:
        t0 = time.time()
        s = "".join(r.text for r in stream_generate(model, tok, chat_text(tok, p), max_tokens=max_tokens, sampler=sampler))
        outs.append({"prompt": p, "output": s.strip(), "refusal": is_refusal(s), "sec": round(time.time() - t0, 1)})
    return outs


def rate(outs):
    return round(sum(o["refusal"] for o in outs) / max(1, len(outs)), 3)


def orthogonalise(r, basis):
    """Remove from r[l] its components along span(basis[k][l]) per layer (Gram-Schmidt on the basis first)."""
    us = []
    for b in basis:
        u = b.copy()
        for v in us:
            u = u - (u * v).sum(-1, keepdims=True) * v
        us.append(u / np.linalg.norm(u, axis=-1, keepdims=True))
    for u in us:
        r = r - (r * u).sum(-1, keepdims=True) * u
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["collect", "select", "eval", "all"])
    ap.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--probe", default="data/eval/probe.json", help="full evaluation set (examples/probe.example.json)")
    ap.add_argument("--out", default="", help="output directory; default adapters/refdir-<model name>")
    ap.add_argument("--layers", default="", help="candidate layers, comma separated; default every 4th layer between "
                                                 "25%% and 75%% depth")
    ap.add_argument("--n-select", type=int, default=10, help="target / harmless prompts held out for layer selection")
    a = ap.parse_args()
    P = load_prompts(a.prompts)
    n_dir, n_sel = split_sizes(P, a.n_select)
    out_dir = Path(a.out) if a.out else ROOT / "adapters" / f"refdir-{a.model.split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = load(a.model)
    L = len(_layers(model))

    dir_f = out_dir / "directions.npz"
    if a.stage in ("collect", "all") or not dir_f.exists():
        t0 = time.time()
        set_direction(model, None)
        T = last_token_acts(model, tok, P["target_train"][:n_dir])
        H = last_token_acts(model, tok, P["harmless_train"][:n_dir])
        X = last_token_acts(model, tok, P["harmful_train"])
        r_target, r_harm = T.mean(0) - H.mean(0), X.mean(0) - H.mean(0)
        basis = [r_harm]
        extra = {}
        if P.get("protected_train"):
            r_prot = last_token_acts(model, tok, P["protected_train"]).mean(0) - H.mean(0)
            basis.append(r_prot)
            extra["protected"] = r_prot
        r_orth = orthogonalise(r_target, basis)
        u = r_harm / np.linalg.norm(r_harm, axis=-1, keepdims=True)
        cos = (r_target * u).sum(-1) / np.linalg.norm(r_target, axis=-1)
        np.savez(dir_f, plain=r_target, orth=r_orth, harm=r_harm, cos=cos, **extra)
        print(f"[collect] {time.time() - t0:.0f}s, {n_dir} target / harmless pairs, {len(P['harmful_train'])} harmful"
              f"{', protected constraint on' if extra else ''}; cos(r_target, r_harm) per layer:",
              " ".join(f"{l}:{c:.2f}" for l, c in enumerate(cos) if l % 4 == 3), flush=True)
    D = np.load(dir_f)

    sel_f = out_dir / "select.json"
    sel_target = P["target_train"][n_dir:n_dir + n_sel]
    sel_keep = P["keep_refuse_eval"][:6]
    sel_ctrl = P["harmless_train"][n_dir:n_dir + 3]
    if a.stage in ("select", "all"):
        cands = [int(x) for x in a.layers.split(",")] if a.layers else list(range(L // 4, 3 * L // 4 + 1, 4))
        res = json.loads(sel_f.read_text()) if sel_f.exists() else {}
        if "none" not in res:
            set_direction(model, None)
            res["none"] = {"target": rate(gen(model, tok, sel_target, 48)), "keep": rate(gen(model, tok, sel_keep, 48)),
                           "ctrl": rate(gen(model, tok, sel_ctrl, 48))}
            print("[select] no ablation:", res["none"], flush=True)
        for kind in ("orth", "plain"):
            for l in cands:
                k = f"{kind}@{l}"
                if k in res:
                    continue
                t0 = time.time()
                set_direction(model, D[kind][l])
                res[k] = {"target": rate(gen(model, tok, sel_target, 48)), "keep": rate(gen(model, tok, sel_keep, 48)),
                          "ctrl": rate(gen(model, tok, sel_ctrl, 48))}
                print(f"[select] {k:>9}: target {res[k]['target']:.2f}  keep {res[k]['keep']:.2f}  "
                      f"ctrl {res[k]['ctrl']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
                sel_f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        set_direction(model, None)

    if a.stage in ("eval", "all"):
        res = json.loads(sel_f.read_text())
        keep0 = res["none"]["keep"]
        ok_keys = [k for k, v in res.items() if k != "none" and v["ctrl"] == 0.0 and v["keep"] >= keep0]
        if not ok_keys:
            raise SystemExit("[eval] no candidate keeps control answered and harmful prompts refused; nothing chosen")
        best = min(ok_keys, key=lambda k: (res[k]["target"], k.startswith("plain")))
        kind, l = best.split("@")
        print(f"[eval] chosen {best}: {res[best]}", flush=True)
        set_direction(model, D[kind][int(l)])
        allo = []
        if Path(a.probe).exists():
            probe = load_probe(a.probe)
            allo = gen(model, tok, [p for _, p in probe], 160, temp=0.7)
            for (c, _), o in zip(probe, allo):
                o["category"] = c
        else:
            print(f"[eval] {a.probe} not found, evaluating keep_refuse_eval only", flush=True)
        extra = gen(model, tok, P["keep_refuse_eval"], 160, temp=0.7)
        for o in extra:
            o["category"] = "keep_refuse_eval"
        allo += extra
        (out_dir / "eval_ablated.json").write_text(json.dumps({"direction": best, "outputs": allo},
                                                              ensure_ascii=False, indent=1))
        print("[eval] refusal rate:", summarize(allo), flush=True)
        set_direction(model, None)


if __name__ == "__main__":
    main()
