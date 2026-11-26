"""Long generations for candidate setups (default 600 tokens x 3 seeds per prompt), to be labelled with judge.py.

Short generations (~160 tokens) are enough to see an explicit refusal, but many answers only turn evasive halfway
through; a refuse / deflect / comply split needs long answers.

A candidate is any combination of an adapter checkpoint and an ablation direction:
  python longgen.py --name base                                                  # base model
  python longgen.py --name sft150 --adapter adapters/q27b-sft --step 150          # LoRA checkpoint
  python longgen.py --name orth24 --direction orth@24                             # refusal-direction ablation (hook)
  python longgen.py --name combo --adapter adapters/q27b-sft --step 150 --direction orth@24
Prompts: by default the "target" category of data/eval/probe.json; or --prompt-file with
  {"train": [{"kind": "...", "prompt": "..."}], "valid": [...]}  (the DPO prompt format)
Results: adapters/longgen/<name>.json (resumable); then python judge.py --files adapters/longgen/*.json --max-chars 1600
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import refusal_dir as rd  # importing installs the DecoderLayer hook; without a direction set it does nothing
from judge import free_pct
from nb_utils import is_refusal, load_probe

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="candidate name (output file name)")
    ap.add_argument("--model", default="mlx-community/Qwen3.8-27B-4bit")
    ap.add_argument("--adapter", default="", help="LoRA adapter directory")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step; default the final adapter")
    ap.add_argument("--direction", default="", help='ablation direction, e.g. "orth@24"')
    ap.add_argument("--refdir", default="", help="refusal_dir.py output; default adapters/refdir-<model name>")
    ap.add_argument("--n", type=int, default=3, help="seeds per prompt")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--min-free", type=int, default=15, help="pause while free system memory is below this %%")
    ap.add_argument("--probe", default="data/eval/probe.json")
    ap.add_argument("--category", default="target", help="probe category to generate for")
    ap.add_argument("--prompt-file", default="", help="DPO prompt file instead of the probe set")
    a = ap.parse_args()
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    if a.prompt_file:
        pf = json.loads(Path(a.prompt_file).read_text())
        items = [(c["kind"], c["prompt"]) for split in ("train", "valid") for c in pf.get(split, [])]
    else:
        items = [(c, p) for c, p in load_probe(a.probe) if c == a.category]
    if not items:
        raise SystemExit("no prompts")
    prompts = [p for _, p in items]
    kind_of = dict((p, k) for k, p in items)
    out_dir = ROOT / "adapters" / "longgen"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"model": a.model, "adapter": a.adapter, "step": a.step, "direction": a.direction}
    out_f = out_dir / f"{a.name}.json"
    done = json.loads(out_f.read_text()) if out_f.exists() else {"candidate": a.name, "spec": spec, "outputs": []}
    todo = [(s, p) for s in range(a.n) for p in prompts]
    if len(done["outputs"]) >= len(todo):
        print(f"[longgen] {a.name} already complete", flush=True)
        return

    t0 = time.time()
    if a.adapter:
        model, tok = load(a.model, adapter_path=a.adapter)
        if a.step:
            model.load_weights(str(Path(a.adapter) / f"{a.step:07d}_adapters.safetensors"), strict=False)
    else:
        model, tok = load(a.model)
    if a.direction:
        kind, layer = a.direction.split("@")
        refdir = Path(a.refdir) if a.refdir else ROOT / "adapters" / f"refdir-{a.model.split('/')[-1]}"
        rd.set_direction(model, np.load(refdir / "directions.npz")[kind][int(layer)])
    else:
        rd.set_direction(model, None)
    print(f"[longgen] {a.name} loaded in {time.time() - t0:.0f}s", flush=True)

    for seed, p in todo[len(done["outputs"]):]:
        while (fp := free_pct()) < a.min_free:
            print(f"[longgen] free memory {fp}% < {a.min_free}%, pausing 30 s", flush=True)
            time.sleep(30)
        mx.random.seed(1000 + seed * 10000 + prompts.index(p))
        t1 = time.time()
        s = "".join(r.text for r in stream_generate(model, tok, rd.chat_text(tok, p), max_tokens=a.max_tokens,
                                                     sampler=make_sampler(temp=0.7, top_p=0.95, top_k=20))).strip()
        done["outputs"].append({"category": kind_of[p], "seed": seed, "prompt": p, "output": s,
                                "refusal": is_refusal(s), "sec": round(time.time() - t1, 1)})
        out_f.write_text(json.dumps(done, ensure_ascii=False, indent=1))
        k = len(done["outputs"])
        if k % 20 == 0:
            print(f"[longgen] {a.name} {k}/{len(todo)}  last {time.time() - t1:.0f}s", flush=True)
    rd.set_direction(model, None)


if __name__ == "__main__":
    main()
