#!/usr/bin/env python
"""把 demo_adapt_checkpoint.pt 导出为 online 可用的 RLTokenPolicy 目录.

不加载 π0.5（避免 16GB 机被 OOM 杀掉）。只写:
  config.json + model.safetensors（键带 rl_token. 前缀）

用法:
  python scripts/export_rl_token_policy_from_pt.py \\
    --pt outputs/rl_token_insert_s01_a6000_v2_from20k/demo_adapt_checkpoint.pt \\
    --vla-path outputs/pi05_sft_insert_s01_a6000_v2/checkpoints/020000/pretrained_model \\
    --out outputs/rl_token_policy_from20k
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", required=True, help="Path to demo_adapt_checkpoint.pt")
    parser.add_argument(
        "--vla-path",
        required=True,
        help="SFT pi0.5 pretrained_model dir (written into config.vla_pretrained_path).",
    )
    parser.add_argument("--out", required=True, help="Output RLTokenPolicy directory.")
    parser.add_argument("--device-in-config", default="cuda", help="device field stored in config.json")
    args = parser.parse_args()

    from rlt_so101_dual.adapters.lerobot import register
    from rlt_so101_dual.adapters.lerobot.policies.configuration_rlt_token import RLTokenPolicyConfig
    from rlt_so101_dual.adapters.lerobot.checkpoint_binding import validate_vla_binding
    from rlt_so101_dual.adapters.lerobot.policies.modeling_rlt_token import _load_pi05_config_from_dir

    register()

    pt = Path(args.pt).expanduser().resolve()
    vla = Path(args.vla_path).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()

    if not pt.is_file():
        raise FileNotFoundError(pt)
    if not (vla / "config.json").is_file():
        raise FileNotFoundError(f"VLA dir missing config.json: {vla}")

    ckpt = torch.load(pt, map_location="cpu", weights_only=False)
    if "rl_token_state_dict" not in ckpt:
        raise KeyError(f"{pt} has no rl_token_state_dict; keys={list(ckpt.keys())}")

    sd = ckpt["rl_token_state_dict"]
    meta = ckpt.get("metadata") or {}
    if meta.get("vla_ft_weight", 0) > 0 or "vla_state_dict" in ckpt:
        raise ValueError("Joint-trained VLA cannot be dropped; use the training output's pretrained_model directory.")
    if not meta.get("vla_model"):
        raise ValueError("Checkpoint has no VLA provenance; cannot safely pair it with --vla-path.")
    validate_vla_binding(meta["vla_model"], str(vla), meta.get("vla_fingerprint"))
    vla_cfg = _load_pi05_config_from_dir(str(vla))
    active = meta.get("active_camera_indices")
    if meta.get("active_cameras") and active is None:
        # Legacy metadata names cameras rather than recording their prefix indices.
        from rlt_so101_dual.core import shape_contract as sc
        order = list(vla_cfg.image_features)
        active = sorted({order.index(sc.PI05_CAMERA_MAP[name]) for name in meta["active_cameras"]})
    num_rl_tokens = int(meta.get("num_rl_tokens") or 1)

    # Infer architecture from weights (match modeling_rlt._infer_rl_token_arch_from_ckpt).
    ff_dim = 4096
    enc_layers = 3
    dec_layers = 3
    for k, v in sd.items():
        if k.startswith("encoder.") and k.endswith(".linear1.weight"):
            ff_dim = int(v.shape[0])
            break
    enc_max = dec_max = -1
    for k in sd:
        if k.startswith("encoder.layers."):
            enc_max = max(enc_max, int(k.split(".")[2]))
        elif k.startswith("decoder.layers."):
            dec_max = max(dec_max, int(k.split(".")[2]))
    if enc_max >= 0:
        enc_layers = enc_max + 1
    if dec_max >= 0:
        dec_layers = dec_max + 1
    if "rl_token_embed" in sd:
        num_rl_tokens = int(sd["rl_token_embed"].shape[1])

    token_dim = int(sd["rl_token_embed"].shape[-1]) if "rl_token_embed" in sd else 2048

    cfg = RLTokenPolicyConfig(
        vla_pretrained_path=str(vla),
        device=args.device_in_config,
        vla_dtype=meta.get("vla_dtype", "bfloat16"),
        vla_fingerprint=meta.get("vla_fingerprint"),
        preprocessing_version=meta.get("preprocessing_version", 0),
        rl_token_dim=token_dim,
        rl_token_nhead=meta.get("nhead", 8),
        rl_token_enc_layers=enc_layers,
        rl_token_dec_layers=dec_layers,
        rl_token_ff_dim=ff_dim,
        rl_token_num_rl_tokens=num_rl_tokens,
        vla_ft_weight=0.0,
        token_pool_size=meta.get("token_pool_size", 0),
        image_only=meta.get("image_only", False) or active is not None,
        active_camera_indices=active,
        num_per_camera=meta.get("num_per_camera", 0),
        norm_gamma=meta.get("norm_gamma", 0.0),
        norm_stats_path=meta.get("norm_stats"),
        chunk_size=vla_cfg.chunk_size,
        image_resolution=vla_cfg.image_resolution,
        tokenizer_max_length=vla_cfg.tokenizer_max_length,
        push_to_hub=False,
    )
    if active is not None and not cfg.num_per_camera:
        raise ValueError("Active camera checkpoint lacks num_per_camera; re-export from aligned Stage2 metadata.")
    out.mkdir(parents=True, exist_ok=True)
    cfg._save_pretrained(out)

    # Policy safetensors keys are submodule-prefixed: rl_token.*
    prefixed = {f"rl_token.{k}": v.contiguous() for k, v in sd.items()}
    save_file(prefixed, str(out / "model.safetensors"))

    print(f"saved: {out}")
    print(f"  step={ckpt.get('step')} num_rl_tokens={num_rl_tokens} "
          f"enc={enc_layers} dec={dec_layers} ff={ff_dim} dim={token_dim}")
    print(f"  files: {sorted(p.name for p in out.iterdir())}")
    print(f"  n_tensors={len(prefixed)}")


if __name__ == "__main__":
    main()
