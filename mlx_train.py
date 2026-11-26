"""Wrapper around `mlx_lm lora` that fixes slow, memory-hungry training of the Qwen3.5/3.8 hybrid architecture.

Problem: in training mode mlx-lm runs every GatedDeltaNet (linear attention) layer as a per-token Python loop
(mlx_lm/models/qwen3_5.py: `use_kernel=not self.training`), because the Metal kernel has no backward.
Fix: the bottom layers without LoRA are frozen and receive no gradient, so they can keep using the fast kernel;
     only the LoRA layers (and the layers above them) take the differentiable path.
     That path is itself a per-token ops loop; when third_party/unsloth_zoo/gated_delta_vjp.py is present
     (python fetch_gdn_kernel.py) it is replaced by unsloth-zoo's fused Metal forward / backward kernels
     (27B, seq 1024, 8 LoRA layers: 33-39 -> 102 tok/s, real peak 58 -> 17 GB; seq 8192 trains in 27.5 GB).
     MLX_TRAIN_GDN=auto (default: kernel if present) | kernel (require it) | ops (old path).
Usage is identical to `python -m mlx_lm lora`: python mlx_train.py -c config.yaml

The patch depends on mlx-lm internals, so it runs self-checks and exits with an error if any fails
(it never silently gets slower):
  1. the mlx-lm version must be in TESTED_VERSIONS (MLX_TRAIN_ALLOW_UNTESTED=1 skips this; 2 and 3 still apply)
  2. qwen3_5.GatedDeltaNet.__call__ must still contain `use_kernel=not self.training`
  3. after patching and model.train(), frozen GDN layers must have training=False and LoRA layers training=True
  4. (fused kernel only) kernel and ops VJP gradients must agree in fp32 on a small GQA case
"""
import atexit
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import mlx_lm
import mlx_lm.lora as lora
from mlx_lm.models import gated_delta, qwen3_5
from mlx_lm.models.gated_delta import gated_delta_ops

TESTED_VERSIONS = {"0.32.2"}
MARKER = "use_kernel=not self.training"


class PatchError(RuntimeError):
    pass


# ---- self-check 1: version ----
if mlx_lm.__version__ not in TESTED_VERSIONS and os.environ.get("MLX_TRAIN_ALLOW_UNTESTED") != "1":
    raise PatchError(
        f"mlx-lm {mlx_lm.__version__} is untested (tested: {sorted(TESTED_VERSIONS)}).\n"
        f"Run `pip install -r requirements.txt` to get back to the pinned version,\n"
        f"or read mlx_lm/models/qwen3_5.py and retry with MLX_TRAIN_ALLOW_UNTESTED=1.\n"
        f"If the new version already uses the kernel in training (no `{MARKER}` any more), drop this patch and use "
        f"`python -m mlx_lm lora` directly.")

_GDN = qwen3_5.GatedDeltaNet

# ---- self-check 2: the patched line is still there ----
if MARKER not in inspect.getsource(_GDN.__call__):
    raise PatchError(
        f"`{MARKER}` not found in mlx_lm/models/qwen3_5.py GatedDeltaNet.__call__: the upstream implementation "
        f"changed and this patch no longer applies. Check whether it now uses the kernel in training.")

_orig_set = _GDN._set_training_mode


def _set_training_mode(self, mode):
    _orig_set(self, mode and not getattr(self, "_frozen_fast", False))


_GDN._set_training_mode = _set_training_mode

# ---- fused gated-delta VJP for the LoRA-side layers (unsloth-zoo kernels, optional) ----
# The layers that still train (training=True) call gated_delta_update(use_kernel=False), which mlx-lm runs as a
# per-token ops loop whose autodiff graph is ~T x 12 primitives per layer. unsloth-zoo's fused Metal forward /
# checkpoint / backward kernels replace that loop; fetch them with `python fetch_gdn_kernel.py`.
GDN_KERNEL_FILE = Path(__file__).parent / "third_party" / "unsloth_zoo" / "gated_delta_vjp.py"
GDN_MODE = os.environ.get("MLX_TRAIN_GDN", "auto")  # auto | kernel | ops
GDN_STATS = {"kernel": 0, "fallback": 0}


def _load_gdn_kernel():
    if GDN_MODE not in ("auto", "kernel", "ops"):
        raise PatchError(f"MLX_TRAIN_GDN={GDN_MODE!r}: expected auto | kernel | ops")
    if GDN_MODE == "ops":
        return None
    if not GDN_KERNEL_FILE.exists():
        if GDN_MODE == "kernel":
            raise PatchError(f"MLX_TRAIN_GDN=kernel but {GDN_KERNEL_FILE} is missing; run `python fetch_gdn_kernel.py`")
        print("[mlx_train] fused gated-delta kernel not found (python fetch_gdn_kernel.py); "
              "LoRA-side layers use the ops path", flush=True)
        return None
    spec = importlib.util.spec_from_file_location("unsloth_gated_delta_vjp", GDN_KERNEL_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _kernel_selfcheck(mod)
    return mod


def _kernel_selfcheck(mod):
    """Self-check 4: kernel and ops VJP agree in fp32 on a small GQA case spanning several time blocks."""
    import mlx.core as mx
    B, T, Hk, Hv, D = 1, 160, 2, 6, 128
    key = mx.random.key(0)
    ks = mx.random.split(key, 6)
    q = mx.random.normal((B, T, Hk, D), key=ks[0])
    k = mx.random.normal((B, T, Hk, D), key=ks[1])
    q = q / mx.linalg.norm(q, axis=-1, keepdims=True) * D ** -0.5
    k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
    v = mx.random.normal((B, T, Hv, D), key=ks[2])
    g = mx.exp(-mx.exp(mx.random.normal((B, T, Hv), key=ks[3]) - 2.0))
    beta = mx.sigmoid(mx.random.normal((B, T, Hv), key=ks[4]))
    dy = mx.random.normal((B, T, Hv, D), key=ks[5])
    if not mod.gated_delta_kernel_supported(q, g, None, v, k):
        raise PatchError("fused gated-delta kernel does not support the self-check shape on this device")

    def grads(f):
        return mx.grad(lambda *a: (f(*a) * dy).sum(), argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)

    ref = grads(lambda *a: gated_delta_ops(*a, mx.zeros((B, Hv, D, D)))[0])
    got = grads(lambda *a: mod.gated_delta_kernel_efficient(*a, None)[0])
    err = max((mx.linalg.norm((a - b).flatten()) / mx.linalg.norm(b.flatten())).item() for a, b in zip(got, ref))
    if not err < 1e-4:
        raise PatchError(f"fused gated-delta kernel disagrees with the ops VJP (max rel grad err {err:.2e})")


_GDN_MOD = _load_gdn_kernel()
_orig_gdu = qwen3_5.gated_delta_update


def _gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *, use_kernel=True,
                        lower_bound=None, allow_neg_eigval=False):
    """qwen3_5's gated_delta_update, with training calls (use_kernel=False, no state) routed to the fused VJP."""
    if use_kernel or state is not None:
        return _orig_gdu(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel,
                         lower_bound=lower_bound, allow_neg_eigval=allow_neg_eigval)
    import mlx.core as mx
    beta = mx.sigmoid(b) * (2.0 if allow_neg_eigval else 1.0)
    g = (gated_delta.compute_g(A_log, a, dt_bias) if lower_bound is None
         else gated_delta.compute_lower_bound_g(A_log, a, dt_bias, lower_bound))
    if _GDN_MOD.gated_delta_kernel_supported(q, g, mask, v, k):
        GDN_STATS["kernel"] += 1
        return _GDN_MOD.gated_delta_kernel_efficient(q, k, v, g, beta, None, mask)
    GDN_STATS["fallback"] += 1
    return _orig_gdu(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=False,
                     lower_bound=lower_bound, allow_neg_eigval=allow_neg_eigval)


if _GDN_MOD is not None:
    qwen3_5.gated_delta_update = _gated_delta_update
    atexit.register(lambda: print(f"[mlx_train] LoRA-side gated-delta calls traced: fused kernel={GDN_STATS['kernel']} "
                                  f"ops fallback={GDN_STATS['fallback']}", flush=True))

_orig_l2l = lora.linear_to_lora_layers


def mark_frozen(model, num_layers):
    """Mark the GatedDeltaNet modules in the layers without LoRA (the bottom len-num_layers) as frozen, so they keep
    using the Metal kernel during training; runs self-check 3.
    Called automatically by _patched_l2l in the mlx_lm lora flow; call it by hand after attaching LoRA when
    writing your own training loop (e.g. dpo_train.py)."""
    layers = model.layers
    n_frozen = 0 if num_layers < 0 else max(0, len(layers) - num_layers)
    frozen, active = [], []
    for i, layer in enumerate(layers):
        for _, m in layer.named_modules():
            if isinstance(m, _GDN):
                if i < n_frozen:
                    object.__setattr__(m, "_frozen_fast", True)
                    frozen.append(m)
                else:
                    active.append(m)

    # ---- self-check 3: behaviour is as expected ----
    if not frozen and not active:
        print("[mlx_train] model has no GatedDeltaNet layers — patch is a no-op", flush=True)
        return
    model.train()
    bad = [m for m in frozen if m.training] + [m for m in active if not m.training]
    if bad:
        raise PatchError(f"patch not effective: {len(bad)} GatedDeltaNet modules have the wrong training flag "
                         f"(mlx Module.train may have changed)")
    print(f"[mlx_train] OK: {len(frozen)} frozen GatedDeltaNet layers use the fast Metal kernel, "
          f"{len(active)} LoRA-side layers use the differentiable path "
          f"({'fused kernel VJP' if _GDN_MOD is not None else 'ops VJP'}; mlx-lm {mlx_lm.__version__})", flush=True)


def _patched_l2l(model, num_layers, config, use_dora=False):
    out = _orig_l2l(model, num_layers, config, use_dora)
    mark_frozen(model, num_layers)
    return out


lora.linear_to_lora_layers = _patched_l2l

if __name__ == "__main__":
    import mlx.core as mx

    sys.argv[0] = "mlx_lm.lora"
    lora.main()
    # MLX's real peak (excludes allocator cache; the /usr/bin/time footprint includes it and reads high)
    print(f"[mlx_train] mlx peak active memory {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)
