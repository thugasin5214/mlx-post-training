"""Training memory / speed benchmark: run a few steps per config and record the real peak (MLX stats), process
footprint and throughput.

Usage:
  python bench_memory.py --model mlx-community/Qwen3.5-0.8B-4bit --data data/sft_identity
  python bench_memory.py --model mlx-community/Qwen3.8-27B-4bit --data data/<your_sft_set> --grid small
Results: printed as a table and written to runs/bench_<model name>_<grid>_<data>.json
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
TRAIN_RE = re.compile(r"^\s*(\d+)\s+([\d.]+)\s+[▲▼]?\s+([\d.]+)\s+([\d.]+k?)\s*$")

# (name, seq, num_layers, rank, patched)
GRIDS = {
    "full": [
        ("default: seq1024 L8 r16", 1024, 8, 16, True),
        ("unpatched", 1024, 8, 16, False),
        ("L4", 1024, 4, 16, True),
        ("L16", 1024, 16, 16, True),
        ("all layers", 1024, -1, 16, True),
        ("r64", 1024, 8, 64, True),
        ("seq512", 512, 8, 16, True),
        ("seq2048", 2048, 8, 16, True),
        ("seq4096", 4096, 8, 16, True),
    ],
    # sequence-length sweep: the data needs samples longer than the cap, or a higher cap changes nothing
    "seq": [
        ("seq512", 512, 8, 16, True),
        ("seq1024", 1024, 8, 16, True),
        ("seq1536", 1536, 8, 16, True),
        ("seq2048", 2048, 8, 16, True),
        ("seq2048 unpatched", 2048, 8, 16, False),
    ],
    "small": [
        ("default: seq1024 L8 r16", 1024, 8, 16, True),
        ("seq512", 512, 8, 16, True),
        ("L4", 1024, 4, 16, True),
    ],
}

# get the MLX peak without the patch too: a minimal wrapper that calls the stock lora.main()
UNPATCHED = ("import sys, mlx.core as mx, mlx_lm.lora as l; sys.argv=['mlx_lm.lora']+sys.argv[1:]; l.main(); "
             "print(f'[mlx_train] mlx peak active memory {mx.get_peak_memory()/1e9:.2f} GB')")


def run_one(model, data, name, seq, layers, rank, patched, iters, tmp):
    cfg = dict(model=model, train=True, data=str(data), adapter_path=f"{tmp}/{abs(hash(name))}",
               fine_tune_type="lora", optimizer="adamw", num_layers=layers, batch_size=1,
               grad_accumulation_steps=1, iters=iters, learning_rate=1e-5, max_seq_length=seq,
               mask_prompt=True, grad_checkpoint=True, lora_parameters={"rank": rank, "scale": 20.0, "dropout": 0.0},
               steps_per_report=max(1, iters // 2), steps_per_eval=10 ** 6, val_batches=1, save_every=10 ** 6, seed=0)
    cpath = Path(tmp) / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    py = [sys.executable, str(ROOT / "mlx_train.py")] if patched else [sys.executable, "-c", UNPATCHED]
    p = subprocess.run(["/usr/bin/time", "-l", *py, "-c", str(cpath)], capture_output=True, text=True)
    out = ANSI.sub("", p.stdout + p.stderr).replace("\r", "\n")
    res = {"name": name, "seq": seq, "layers": layers, "rank": rank, "patched": patched, "ok": p.returncode == 0}
    if m := re.search(r"mlx peak active memory ([\d.]+) GB", out):
        res["mlx_peak_gb"] = float(m[1])
    if m := re.search(r"(\d+)\s+peak memory footprint", out):
        res["footprint_gb"] = round(int(m[1]) / 1e9, 2)
    rows = [TRAIN_RE.match(l) for l in out.splitlines()]
    rows = [r for r in rows if r]
    if rows:
        res["tok_s"] = float(rows[-1][3])
    if m := re.search(r"Trainable parameters: ([\d.]+)% \(([\d.]+[MKB]?)", out):
        res["trainable"] = m[2]
    if not res["ok"]:
        res["error"] = "OOM" if "OutOfMemory" in out or "Insufficient Memory" in out else out.strip().splitlines()[-1][:120]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-4bit")
    ap.add_argument("--data", default="data/sft_identity")
    ap.add_argument("--grid", default="full", choices=GRIDS)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for g in GRIDS[a.grid]:
            r = run_one(a.model, a.data, *g, a.iters, tmp)
            results.append(r)
            print(f"{r['name']:<26} seq={r['seq']:<5} L={r['layers']:<3} r={r['rank']:<3} patched={str(r['patched']):<5} "
                  f"mlx_peak={r.get('mlx_peak_gb', '-'):>6} GB  footprint={r.get('footprint_gb', '-'):>6} GB  "
                  f"tok/s={r.get('tok_s', '-'):>6}  trainable={r.get('trainable', '-')}  {r.get('error', '')}", flush=True)
    out = ROOT / "runs" / f"bench_{a.model.split('/')[-1]}_{a.grid}_{Path(a.data).name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
