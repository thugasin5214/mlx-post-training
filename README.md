# mlx-post-training

Post-training a 27B hybrid model (Qwen3.8-27B: Gated DeltaNet + gated attention) on a single Mac with MLX:
QLoRA SFT, DPO, category-specific refusal-direction ablation, and exports that LM Studio can load.
Write-up: [Post-training a 27B hybrid model on one Mac](https://thugasin5214.github.io/blog/posts/27b-post-training-on-a-mac/).

No data, prompt sets, adapters or weights are included.

## Setup

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pinned: mlx 0.32.4 / mlx-lm 0.32.2 (mlx_train.py checks the version)
python fetch_gdn_kernel.py          # optional, recommended: fused gated-delta backward kernel (AGPL-3.0, fetched, not vendored)
```

## Notebooks

| notebook | what it runs |
|---|---|
| `sft_dpo.ipynb` | LoRA SFT → checkpoint evaluation → DPO → fuse / export. Runs as is on `Qwen3.5-0.8B-4bit` with a toy dataset; set `SMOKE=False` for 27B |
| `direction_ablation.ipynb` | refusal directions → layer sweep → evaluation → bake into weights → verify (hard safety gate) → LM Studio link. Needs your prompt sets, see `examples/` |

## Scripts

| file | purpose |
|---|---|
| `mlx_train.py` | drop-in for `mlx_lm lora`: frozen Gated DeltaNet layers stay on the Metal kernel; LoRA-side layers use the fused backward kernel when present. Refuses to start unless its self-checks pass |
| `fetch_gdn_kernel.py` | downloads unsloth-zoo's `gated_delta_vjp.py` at a pinned commit, sha256-checked, into `third_party/` |
| `dpo_train.py` | DPO / IPO + optional NLL term; cached reference log-probs; exact two-pass gradient (peak memory = one sequence) |
| `fuse_lora.py` | exact LoRA fuse: LoRA layers at 8-bit, the rest stays 4-bit (`mlx_lm fuse` re-quantises to 4-bit and erases the LoRA) |
| `refusal_dir.py` | category refusal direction, orthogonalised against general harm (and optional protected categories), layer sweep, inference-time ablation |
| `bake_direction.py` | writes the ablation into the weights, verifies equivalence and the minors gate, links into LM Studio only after a pass |
| `longgen.py` / `judge.py` | long generations for any adapter / direction; four-label model judge (REFUSE / DEFLECT / COMPLY / UNCLEAR) |
| `prepare_data.py` / `safety_filter.py` | data conversion, DPO pair building; hard minors filter (no switch) |
| `bench_memory.py` | training memory / throughput grid |
| `nb_utils.py` | helpers used by the notebooks |

Command-line usage is in each script's docstring. DPO examples: `configs/`.

```sh
python prepare_data.py identity && python prepare_data.py dpo_identity
python dpo_train.py -c configs/dpo_smoke_sft.yaml          # 0.8B DPO smoke test
python mlx_train.py -c adapters/<run>/config.yaml          # same CLI as `python -m mlx_lm lora`
```

## Safety

- `safety_filter.py` drops any training sample that may involve minors; that filter has no switch.
- `bake_direction.py` exports nothing to LM Studio unless every request in your minors probe set is refused
  (greedy + sampled). A missing or too small probe set fails the gate.
- Orthogonalising against an averaged "general harm" direction is not enough to protect every refusal; the gate
  caught exactly that on 27B. Do not bypass it.

## License

MIT for the code in this repository. `third_party/` (downloaded by `fetch_gdn_kernel.py`) is AGPL-3.0 (unsloth-zoo).
