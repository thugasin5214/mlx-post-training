"""Exact LoRA fuse: LoRA-wrapped linears are dequantised to bf16, the LoRA delta is added, and they are saved at
--lora-bits (default 8); every other layer stays at its original 4 bits.

Why not `mlx_lm fuse`: it re-quantises the fused layers back to 4 bits, and the LoRA delta (about 3-4% of the weight)
is smaller than the 4-bit rounding error, so it is mostly erased (measured cosine between the fused weight change and
the theoretical LoRA delta: only 0.1-0.3). Symptom: fine in the notebook (LoRA attached separately), refusing again
once fused and loaded in LM Studio. The 8-bit step is about 1/16 of the 4-bit one, so the delta survives; the model
grows by only ~1 GB (just the 8 LoRA layers).

Vision: mlx_lm loads only the language model and drops the vision_tower weights and vision_config on save;
without vision_config LM Studio treats the model as text-only (no image input). LoRA only changes the language model,
so by default the original vision_tower (bf16, ~0.9 GB), vision_config and the image / video processor configs are
copied back unchanged (--vision off disables this).
An existing fused model can be patched on its own: python fuse_lora.py --attach-vision-only --out models/xxx-fused8

Usage: python fuse_lora.py --adapter adapters/q27b-sft --step 450 --out models/q27b-sft-s450-fused8
       [--lora-bits 8|16]   16 = keep these layers unquantised (bf16)
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten
from mlx_lm.utils import load, save

MODEL = "mlx-community/Qwen3.8-27B-4bit"
VISION_FILES = ["preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"]
VISION_SHARD = "model-vision.safetensors"


def local_snapshot(repo):
    """Local snapshot directory of a repo in the HF cache. Avoids snapshot_download(local_files_only=True):
    recent huggingface_hub versions fail outright when the cache lacks unrelated files such as .gitattributes."""
    from huggingface_hub.constants import HF_HUB_CACHE

    d = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = d / "refs" / "main"
    snap = d / "snapshots" / (ref.read_text().strip() if ref.exists() else "")
    if not (snap / "config.json").exists():
        raise SystemExit(f"{repo} not found in the local HF cache ({d})")
    return snap


def attach_vision(base, out):
    """Copy the original model's vision encoder into the fused model dir: weights in their own shard, index and config
    updated."""
    src = Path(base) if Path(base).exists() else local_snapshot(base)
    out = Path(out)
    bcfg = json.loads((src / "config.json").read_text())
    if "vision_config" not in bcfg:
        print("[fuse_lora] base model has no vision_config, skipping the vision part", flush=True)
        return 0
    bidx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in bidx if k.startswith("vision_tower.")]
    vis = {}
    for shard in sorted({bidx[k] for k in keys}):
        w = mx.load(str(src / shard))
        vis.update({k: w[k] for k in keys if k in w})
    if len(vis) != len(keys):
        raise SystemExit(f"incomplete vision weights: {len(keys)} in the index, {len(vis)} read")
    mx.save_safetensors(str(out / VISION_SHARD), vis, metadata={"format": "mlx"})

    idx_f = out / "model.safetensors.index.json"
    idx = json.loads(idx_f.read_text())
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if not k.startswith("vision_tower.")}
    idx["weight_map"].update({k: VISION_SHARD for k in vis})
    idx.setdefault("metadata", {})["total_size"] = sum(
        (out / f).stat().st_size for f in set(idx["weight_map"].values()))
    idx_f.write_text(json.dumps(idx, indent=2))

    cfg_f = out / "config.json"
    cfg = json.loads(cfg_f.read_text())
    cfg["vision_config"] = bcfg["vision_config"]
    cfg_f.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    for f in VISION_FILES:
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    print(f"[fuse_lora] vision encoder: {len(vis)} tensors ({sum(v.nbytes for v in vis.values()) / 1e9:.2f} GB) -> {VISION_SHARD}", flush=True)
    return len(vis)


def finalize(base, out, thinking="off", vision="on"):
    """Post-export finishing shared by fuse_lora / bake_direction: no-thinking default template, default sampling
    parameters, vision encoder copied back. Returns the number of vision tensors."""
    out = Path(out)
    tpl = out / "chat_template.jinja"
    if thinking == "off" and tpl.exists():
        t = tpl.read_text()
        on = "{%- if enable_thinking is undefined or enable_thinking is true %}"
        off = "{%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}"
        if t.count(on) == 1 and t.count(off) == 1:
            tpl.with_suffix(".jinja.orig").write_text(t)
            t = t.replace(on, "{%- if enable_thinking is defined and enable_thinking is true %}")
            t = t.replace(off, off.replace("is defined and enable_thinking is false", "is undefined or enable_thinking is false"))
            tpl.write_text(t)
            print("[fuse_lora] chat template now defaults to no thinking (original kept as chat_template.jinja.orig)", flush=True)
        else:
            print("[fuse_lora] warning: unexpected chat template structure, thinking default left unchanged", flush=True)
    gc = out / "generation_config.json"
    if gc.exists():  # LM Studio uses this as its default sampling; the original temperature is 1.0, match the notebook / evals
        g = json.loads(gc.read_text())
        gc.with_suffix(".json.orig").write_text(gc.read_text())
        g.update({"temperature": 0.7, "top_p": 0.95, "top_k": 20})
        gc.write_text(json.dumps(g, indent=2))
    return attach_vision(base, out) if vision == "on" else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-bits", type=int, default=8, choices=[4, 8, 16])
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--thinking", default="off", choices=["off", "on"],
                    help="thinking default of the chat template; training and evals use no thinking, the stock template thinks at "
                         "the highest effort by default")
    ap.add_argument("--vision", default="on", choices=["on", "off"], help="copy the base model's vision encoder back (image input in LM Studio)")
    ap.add_argument("--attach-vision-only", action="store_true", help="only add the vision part to an existing --out directory, no fuse")
    a = ap.parse_args()
    if a.attach_vision_only:
        attach_vision(a.model, a.out)
        return
    if not a.adapter:
        ap.error("--adapter is required")

    adapter = Path(a.adapter)
    src = adapter / ("adapters.safetensors" if a.step is None else f"{a.step:07d}_adapters.safetensors")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(adapter / "adapter_config.json", tmp)
        os.symlink(src.resolve(), Path(tmp) / "adapters.safetensors")
        model, tok, config = load(a.model, adapter_path=tmp, return_config=True)

    qcfg = dict(config.get("quantization", {}))
    fused = []
    for name, m in model.named_modules():
        if not hasattr(m, "fuse"):
            continue
        lin = m.fuse(dequantize=True)  # bf16 nn.Linear = restored original weight + scale * B^T A^T
        if a.lora_bits == 16:
            qcfg[name] = False
        else:
            lin = lin.to_quantized(group_size=a.group_size, bits=a.lora_bits)
            qcfg[name] = {"group_size": a.group_size, "bits": a.lora_bits}
        fused.append((name, lin))
    model.update_modules(tree_unflatten(fused))
    mx.eval(model.parameters())
    config["quantization"] = qcfg
    if "quantization_config" in config:
        config["quantization_config"] = qcfg
    save(Path(a.out), a.model, model, tok, config, donate_model=False)
    n_vis = finalize(a.model, a.out, a.thinking, a.vision)
    meta = {"model": a.model, "adapter": str(adapter), "step": a.step or "final", "lora_bits": a.lora_bits,
            "fused_modules": len(fused), "thinking_default": a.thinking,
            "vision_tensors": n_vis}
    (Path(a.out) / "fuse_info.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"[fuse_lora] {len(fused)} LoRA layers -> {a.lora_bits}-bit, the rest stays 4-bit -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
