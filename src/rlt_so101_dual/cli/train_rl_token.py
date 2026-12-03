#!/usr/bin/env python
"""CLI: ``rlt-so101-dual-train-rl-token`` - 在演示数据上训 RL Token 重建.

流水线位置 (π0.5 SFT 之后):
  demo -> VLA tokens -> RLToken encode/decode 重建 -> 保存 checkpoint

产出供 build-transition-cache / rlt_ac / online-train 加载.
权威超参: configs/rlt/so101_dual_rlt.yaml; task 字符串须与采集一致.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from rlt_so101_dual.cli.common import configure_logging, load_training_config

logger = configure_logging(__name__)


def parse_args() -> argparse.Namespace:
    """解析 CLI; None 项表示沿用 YAML demo_adaptation / rl_token."""
    parser = argparse.ArgumentParser(description="Train the RL token module on a raw demo dataset.")
    parser.add_argument("--model-path", required=True, help="Local SFT checkpoint including saved processors.")
    parser.add_argument("--demo-dataset-path", required=True)
    parser.add_argument("--config", default=None, help="Path to an RLT YAML config.")
    parser.add_argument("--output-dir", default="outputs/rl_token")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--vla-ft-weight", type=float, default=0.0)
    parser.add_argument("--task-instruction", default="pick up the object")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-checkpoint", default=None, help="Path to an RL token checkpoint to resume from.")
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--token-pool-size", type=int, default=0, help="Pool prefix tokens before RL token encoding (0 disables pooling).")
    parser.add_argument("--image-only", action="store_true", help="Drop language tokens before RL token encode (image-patch tokens only).")
    parser.add_argument("--active-cameras", default=None,
                        help="Comma-separated camera names (e.g. 'right_wrist' or 'left_wrist,right_wrist'). Implies image-only and overrides it.")
    parser.add_argument("--norm-stats", default=None, help="Path to a .pt file with 'std' tensor for per-dim weighted MSE.")
    parser.add_argument("--norm-gamma", type=float, default=0.0, help="Per-dim weighting exponent. 0=raw MSE, 0.5=partial whitening, 1=full whitening.")
    parser.add_argument("--num-rl-tokens", type=int, default=None, help="Override config.rl_token.num_rl_tokens.")
    parser.add_argument("--enc-layers", type=int, default=None, help="Override config.rl_token.enc_layers.")
    parser.add_argument("--dec-layers", type=int, default=None, help="Override config.rl_token.dec_layers.")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="VLA model dtype")
    parser.add_argument("--vla-cache-dir", default=None, help="Optional Pi0.5 cache directory.")
    parser.add_argument("--tokenizer-path", default=None, help="PaliGemma tokenizer repo id or local snapshot path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from rlt_so101_dual.adapters.lerobot.checkpoint_binding import (
        PREPROCESSING_VERSION, checkpoint_fingerprint,
    )
    from rlt_so101_dual.adapters.lerobot.demo_loader import make_demo_loader, prepare_token_batch
    from rlt_so101_dual.adapters.lerobot.policies.configuration_rlt_token import RLTokenPolicyConfig
    from rlt_so101_dual.adapters.lerobot.policies.modeling_rlt_token import (
        RLTokenPolicy, _load_pi05_config_from_dir,
    )
    from rlt_so101_dual.adapters.lerobot.policies.processor_rlt_common import load_sft_pi05_processors
    from rlt_so101_dual.core.trainer import _cosine_lr

    config = load_training_config(args.config)
    train = config.demo_adaptation
    for key in ("steps", "batch_size", "lr"):
        if getattr(args, key) is not None:
            setattr(train, key, getattr(args, key))
    if train.steps <= 0 or train.batch_size <= 0 or args.save_every <= 0:
        raise ValueError("steps, batch_size and save_every must be positive")
    if args.vla_cache_dir:
        logger.info("Local SFT loading does not use --vla-cache-dir.")
    for arg, field in (("num_rl_tokens", "num_rl_tokens"), ("enc_layers", "enc_layers"),
                       ("dec_layers", "dec_layers")):
        if getattr(args, arg) is not None:
            setattr(config.rl_token, field, getattr(args, arg))

    vla_path = str(Path(args.model_path).expanduser().resolve())
    vla_cfg = _load_pi05_config_from_dir(vla_path)
    # The same saved processors used by online: normalize raw state/actions,
    # rename cameras and build/tokenize the native PI05 state prompt.
    preprocessor, postprocessor = load_sft_pi05_processors(vla_path, args.tokenizer_path, device=args.device)
    fingerprint = checkpoint_fingerprint(vla_path)
    active = None
    if args.active_cameras:
        rename = {}
        for step in preprocessor.steps:
            rename.update(getattr(step, "rename_map", {}))
        order = list(vla_cfg.image_features)
        active = []
        for camera in args.active_cameras.split(","):
            key = f"observation.images.{camera.strip()}"
            key = rename.get(key, key)
            if key not in order:
                raise ValueError(f"Active camera {camera!r} is absent from SFT image features: {order}")
            active.append(order.index(key))
        active = sorted(set(active))
    cfg = RLTokenPolicyConfig(
        vla_pretrained_path=vla_path, vla_fingerprint=fingerprint,
        preprocessing_version=PREPROCESSING_VERSION, device=args.device,
        vla_dtype=args.dtype, rl_token_dim=config.rl_token.token_dim,
        rl_token_nhead=config.rl_token.nhead, rl_token_enc_layers=config.rl_token.enc_layers,
        rl_token_dec_layers=config.rl_token.dec_layers, rl_token_ff_dim=config.rl_token.ff_dim,
        rl_token_num_rl_tokens=config.rl_token.num_rl_tokens,
        token_pool_size=args.token_pool_size, image_only=args.image_only or active is not None,
        active_camera_indices=active, norm_gamma=args.norm_gamma, norm_stats_path=args.norm_stats,
        vla_ft_weight=args.vla_ft_weight, action_dim=config.action_dim, proprio_dim=config.proprio_dim,
        camera_keys=list(config.cameras), chunk_size=vla_cfg.chunk_size,
        image_resolution=vla_cfg.image_resolution, tokenizer_path=args.tokenizer_path,
        tokenizer_max_length=vla_cfg.tokenizer_max_length, push_to_hub=False,
    )
    policy = RLTokenPolicy(cfg).to(args.device).train()
    cfg.num_per_camera = policy._num_image_tokens // len(vla_cfg.image_features)
    params = list(policy.rl_token.parameters())
    if args.vla_ft_weight > 0:
        params += list(policy._pi05.parameters())
    optimizer = torch.optim.Adam(params, lr=train.lr)
    metadata = {
        "vla_model": vla_path, "vla_fingerprint": fingerprint,
        "preprocessing_version": PREPROCESSING_VERSION, "dataset": args.demo_dataset_path,
        "task_instruction": args.task_instruction, "image_only": cfg.image_only,
        "active_camera_indices": active, "num_per_camera": cfg.num_per_camera,
        "token_pool_size": cfg.token_pool_size, "num_rl_tokens": cfg.rl_token_num_rl_tokens,
        "nhead": cfg.rl_token_nhead, "norm_gamma": args.norm_gamma, "norm_stats": args.norm_stats,
        "vla_ft_weight": args.vla_ft_weight, "vla_dtype": args.dtype,
        "action_dim": cfg.action_dim, "proprio_dim": cfg.proprio_dim,
        "camera_keys": cfg.camera_keys,
    }
    start_step, losses = 0, []
    if args.resume_checkpoint:
        ckpt = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        previous = ckpt.get("metadata", {})
        for key in ("preprocessing_version", "vla_fingerprint", "task_instruction", "image_only",
                    "active_camera_indices", "token_pool_size", "nhead", "norm_gamma", "norm_stats",
                    "vla_ft_weight", "vla_dtype"):
            if previous.get(key) != metadata[key]:
                raise ValueError(f"Cannot resume: {key} differs or is missing. Legacy Stage2 needs retraining.")
        policy.rl_token.load_state_dict(ckpt["rl_token_state_dict"], strict=True)
        if args.vla_ft_weight > 0:
            policy._pi05.load_state_dict(ckpt["vla_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step, losses = ckpt["step"], list(ckpt["losses"])

    # Raw units and original resolution; preprocessing happens exactly once below.
    loader = make_demo_loader(
        dataset_path=args.demo_dataset_path, batch_size=train.batch_size,
        chunk_length=cfg.chunk_size, image_size=None, num_workers=args.num_workers, device="cpu",
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def save(step):
        checkpoint = {"rl_token_state_dict": policy.rl_token.state_dict(), "step": step,
                      "losses": losses, "metadata": metadata, "optimizer": optimizer.state_dict()}
        if args.vla_ft_weight > 0:
            checkpoint["vla_state_dict"] = policy._pi05.state_dict()
        torch.save(checkpoint, out / "demo_adapt_checkpoint.pt")
        (out / "losses.json").write_text(json.dumps(losses))
        policy.save_pretrained(out / "pretrained_model")
        preprocessor.save_pretrained(out / "pretrained_model")
        postprocessor.save_pretrained(out / "pretrained_model")

    start_time = time.time()
    for step in range(start_step, train.steps):
        obs, actions = next(loader)
        batch = prepare_token_batch(obs, actions, preprocessor, args.task_instruction)
        missing = set(vla_cfg.image_features) - batch.keys()
        if missing:
            raise ValueError(f"SFT camera mapping missing from processed training batch: {sorted(missing)}")
        lr = _cosine_lr(step, train.warmup_steps, train.steps, train.lr, train.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite Stage2 loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, train.grad_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step % 100 == 0:
            logger.info("Step %d/%d loss=%.6f lr=%.2e", step + 1, train.steps, losses[-1], lr)
        if (step + 1) % args.save_every == 0 or step + 1 == train.steps:
            save(step + 1)
    if start_step >= train.steps:
        save(start_step)
    logger.info("RL Token complete in %.1fs; online policy: %s", time.time() - start_time,
                out / "pretrained_model")


if __name__ == "__main__":
    main()
