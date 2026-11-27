# mlx-post-training

Post-training a 27B hybrid model (Qwen3.8-27B: Gated DeltaNet + gated attention) on a single Mac with MLX:
QLoRA SFT on your own data, DPO, category-specific refusal-direction ablation, and exports that LM Studio can load.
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
| `sft_your_data.ipynb` | **start here for your own data**: convert → pick a sequence length → LoRA SFT → grade your questions per checkpoint → regression check → fuse / export. Runs as is on `Qwen3.5-0.8B-4bit` with a toy "fictional codebase" set |
| `sft_dpo.ipynb` | LoRA SFT → checkpoint evaluation → DPO → fuse / export. Runs as is on `Qwen3.5-0.8B-4bit` with a toy dataset; set `SMOKE=False` for 27B |
| `direction_ablation.ipynb` | refusal directions → layer sweep → evaluation → bake into weights → verify (hard safety gate) → LM Studio link. Needs your prompt sets, see `examples/` |

## Bring your own data

For adding knowledge or conventions (for example a company codebase), `sft_your_data.ipynb` is all you need; DPO and
ablation are for changing behaviour.

**1. Decide whether SFT is the right tool.** LoRA SFT is good at conventions, style, formats and facts that appear
many times in different forms. It is unreliable at recalling a fact that appears once, and it goes stale when the code
changes. For "answer questions about our code", try retrieval first (search the repo and put the relevant files in
the context); SFT on top teaches house conventions and vocabulary.

**2. Convert.**

```sh
# conversations / Q&A: messages, ShareGPT, Alpaca, prompt/completion
python prepare_data.py convert my_qa.jsonl data/my_data
# raw text or a code repository: chunked at line boundaries, each chunk starts with its file path
python prepare_data.py text ~/src/my-repo data/my_code --ext .py,.ts,.md --chunk-chars 6000
```

`chat` data trains on the answers only (`mask_prompt`); `text` data trains on every token (continued pre-training).
Raw code alone teaches the model to *continue* your code, not to *answer questions* about it, so pair it with Q&A
rows (the same fact phrased several ways). Put a handful of questions that are **not** in the training data into
`data/<name>/questions.json` (`examples/questions.example.json`); the notebook grades every checkpoint on them.

**3. Sequence length.** The notebook measures your data and sets `max_seq_length` to the 98th percentile (rounded up
to 512, capped at 8192). Longer samples are truncated. On 27B / 128 GB (batch 1, gradient checkpointing, real MLX peak):

| sequence | without the fused kernel | with `fetch_gdn_kernel.py` |
|---|---|---|
| 1024 | fits (~58 GB) | ~17 GB |
| 2048 | out of memory | fits |
| 8192 | — | ~27.5 GB |

The `1024` in `sft_dpo.ipynb` and `configs/dpo_27b.yaml` is what my experiments used before the kernel existed, not
a recommendation. Lengths above 8192 were not measured. A LoRA trained only on short samples can degrade on long
prompts later, so if the model will see long contexts, train with long samples too.

**4. Things to watch.**
- *Forgetting.* Knowledge SFT can damage general skills; the notebook's regression check compares everyday prompts
  before and after (the smoke run shows it on purpose). Use an earlier checkpoint, fewer epochs, a lower learning rate,
  or mix 20–50% general data (for example the base model's own answers) into training.
- *Choosing a checkpoint.* Validation loss says the model fits the data, not that it can use it. Choose by the
  graded questions.
- *Filter false positives.* The minors filter is keyword-based and cannot be switched off. On code it also drops
  chunks that contain words such as `child`, `children` or `minor` (on a sample of Python libraries, about 8% of
  files). The prepare step prints the count.
- *Export.* Use `fuse_lora.py` and not `mlx_lm fuse`, which re-quantises the merged layers to 4-bit and mostly erases
  the LoRA. Re-run your questions on the exported model.
- *Other Macs.* Developed on an M4 Max with 128 GB. Other Apple-silicon machines with the same memory should behave the
  same, but that has not been tested.
- *Data stays local.* Nothing is uploaded; still, check your company's policy before training on its code.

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
| `prepare_data.py` / `safety_filter.py` | data conversion (chat formats, raw text / code repos), DPO pair building; hard minors filter (no switch) |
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
