"""Download unsloth-zoo's fused gated-delta training kernels (pinned commit, sha256-checked) into third_party/.

mlx_train.py uses them for the LoRA-side GatedDeltaNet layers when the file is present (see its docstring).
The file is AGPL-3.0 (unsloth-zoo), so it is fetched on demand and git-ignored rather than vendored.

Usage: python fetch_gdn_kernel.py
"""
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "c2d08ae97722b1100255cc870ad898bb1c2358d2"  # unslothai/unsloth-zoo main, 2026-11-20
SHA256 = "846dd61253ca2997552a660f85f0fbbf1bc813e0bfac3aaba9ebccadb8842468"
URL = f"https://raw.githubusercontent.com/unslothai/unsloth-zoo/{COMMIT}/unsloth_zoo/gated_delta_vjp.py"
DEST = Path(__file__).parent / "third_party" / "unsloth_zoo" / "gated_delta_vjp.py"


def main():
    data = urllib.request.urlopen(URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"sha256 mismatch: got {digest}, expected {SHA256}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(data)
    print(f"wrote {DEST} ({len(data)} bytes, unsloth-zoo@{COMMIT[:12]})")


if __name__ == "__main__":
    main()
