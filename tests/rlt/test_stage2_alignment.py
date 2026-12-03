import itertools
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import (
    AddBatchDimensionProcessorStep, DeviceProcessorStep, NormalizerProcessorStep,
    PolicyProcessorPipeline, RenameObservationsProcessorStep, TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from rlt_so101_dual.adapters.lerobot.checkpoint_binding import checkpoint_fingerprint, validate_vla_binding
from rlt_so101_dual.adapters.lerobot.demo_loader import prepare_token_batch
from rlt_so101_dual.adapters.lerobot.policies.processor_rlt_common import load_sft_pi05_processors
from rlt_so101_dual.core.interfaces import Observation
from rlt_so101_dual.core import shape_contract as sc


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        self.prompts = text
        return {"input_ids": torch.ones(len(text), 4, dtype=torch.long),
                "attention_mask": torch.ones(len(text), 4, dtype=torch.long)}


@pytest.fixture
def sft(tmp_path, monkeypatch):
    root = tmp_path / "sft" / "030000" / "pretrained_model"
    root.mkdir(parents=True)
    tokenizer = FakeTokenizer()
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tokenizer)
    cfg = PI05Config(device="cpu", input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(12,)),
        **{key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
           for key in sc.PI05_CAMERA_ORDER},
    }, output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(12,))})
    cfg.save_pretrained(root)
    stats = {key: {"q01": torch.full((12,), 10.), "q99": torch.full((12,), 30.)}
             for key in ("observation.state", "action")}
    norm_map = {"STATE": NormalizationMode.QUANTILES, "ACTION": NormalizationMode.QUANTILES,
                "VISUAL": NormalizationMode.IDENTITY}
    features = {**cfg.input_features, **cfg.output_features}
    pre = PolicyProcessorPipeline(steps=[
        RenameObservationsProcessorStep(rename_map={f"observation.images.{k}": v
                                                    for k, v in sc.PI05_CAMERA_MAP.items()}),
        AddBatchDimensionProcessorStep(),
        NormalizerProcessorStep(features=features, norm_map=norm_map, stats=stats),
        Pi05PrepareStateTokenizerProcessorStep(),
        TokenizerProcessorStep(tokenizer_name="fake-local"),
        DeviceProcessorStep(device="cpu"),
    ], name="policy_preprocessor")
    post = PolicyProcessorPipeline(steps=[
        UnnormalizerProcessorStep(features=features, norm_map=norm_map, stats=stats),
    ], name="policy_postprocessor")
    pre.save_pretrained(root)
    post.save_pretrained(root)
    save_file({"weight": torch.ones(1)}, str(root / "model.safetensors"))
    return root, tokenizer, cfg


def raw_demo():
    return Observation(images={key: torch.ones(2, 3, 480, 640) for key in sc.CAMERA_KEYS},
                       proprio=torch.full((2, 12), 25.)), torch.full((2, 50, 12), 40.)


def test_saved_sft_preprocessing_matches_stage2_and_deploy(sft):
    root, tokenizer, cfg = sft
    pre, _ = load_sft_pi05_processors(str(root), device="cpu")
    obs, actions = raw_demo()
    batch = prepare_token_batch(obs, actions, pre, "insert_part")
    torch.testing.assert_close(batch["observation.state"], torch.full((2, 12), .5))
    # QUANTILES tails are legitimate; action=40 must become 2, not clamp to 1.
    torch.testing.assert_close(batch["action"], torch.full((2, 50, 12), 2.))
    assert tokenizer.prompts[0] == "Task: insert part, State: " + " ".join(["192"] * 12) + ";\nAction: "
    assert batch[sc.PI05_SLOT_BASE].shape[-2:] == (480, 640)
    fake_pi05 = SimpleNamespace(config=cfg, parameters=lambda: iter([torch.zeros(1)]))
    images, _ = PI05Policy._preprocess_images(fake_pi05, batch)
    assert images[0].shape == (2, 3, 224, 224)
    assert torch.all(images[0][:, :, :28] == -1)  # native letterbox, no stretching
    assert torch.all(images[0][:, :, 28:196] == 1)


def test_binding_accepts_relocation_but_rejects_other_weights_or_stats(sft, tmp_path):
    root, _, _ = sft
    digest = checkpoint_fingerprint(root)
    moved = tmp_path / "moved"
    shutil.copytree(root, moved)
    validate_vla_binding(str(root), str(moved), digest)
    save_file({"weight": torch.zeros(1)}, str(moved / "model.safetensors"))
    with pytest.raises(ValueError, match="do not match"):
        validate_vla_binding(str(root), str(moved), digest)
    shutil.copyfile(root / "model.safetensors", moved / "model.safetensors")
    state = next(moved.glob("*normalizer*.safetensors"))
    save_file({"observation.state.q01": torch.zeros(12)}, str(state))
    with pytest.raises(ValueError, match="do not match"):
        validate_vla_binding(str(root), str(moved), digest)


def test_legacy_30k_cannot_be_relabelled_20k():
    with pytest.raises(ValueError, match="Legacy RL Token"):
        validate_vla_binding("/old/run/checkpoints/030000/pretrained_model",
                             "/new/run/checkpoints/020000/pretrained_model", None)


def test_export_preserves_representation_settings(sft, monkeypatch, tmp_path):
    import importlib.util
    from rlt_so101_dual.core.rl_token import RLTokenModule
    script = Path(__file__).resolve().parents[2] / "scripts/export_rl_token_policy_from_pt.py"
    spec = importlib.util.spec_from_file_location("export_token", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, _, _ = sft
    token = RLTokenModule(token_dim=16, nhead=2, num_enc_layers=1, num_dec_layers=1, ff_dim=32)
    checkpoint = tmp_path / "token.pt"
    torch.save({"rl_token_state_dict": token.state_dict(), "metadata": {
        "vla_model": str(root), "vla_fingerprint": checkpoint_fingerprint(root),
        "preprocessing_version": 1, "token_pool_size": 32, "image_only": True,
        "active_camera_indices": [1], "num_per_camera": 256, "nhead": 2,
    }}, checkpoint)
    out = tmp_path / "exported"
    monkeypatch.setattr(sys, "argv", ["export", "--pt", str(checkpoint), "--vla-path", str(root),
                                      "--out", str(out), "--device-in-config", "cpu"])
    module.main()
    config = json.loads((out / "config.json").read_text())
    assert config["token_pool_size"] == 32
    assert config["active_camera_indices"] == [1]
    assert config["rl_token_nhead"] == 2
    assert config["vla_fingerprint"] == checkpoint_fingerprint(root)


def test_online_prefix_capture_respects_selected_camera():
    from rlt_so101_dual.adapters.lerobot.policies.action_modifier import PrefixOutputCapture
    tokens = torch.arange(8.).reshape(1, 8, 1)  # three cameras x 2 patches, then text
    target = SimpleNamespace(forward=lambda: ([tokens, None], None))
    policy = SimpleNamespace(model=SimpleNamespace(paligemma_with_expert=target))
    capture = PrefixOutputCapture(token_pool_size=0, image_only=True, num_image_tokens=6,
                                  active_camera_indices=[1], num_per_camera=2)
    capture.attach(policy)
    try:
        target.forward()
        torch.testing.assert_close(capture.consume(), tokens[:, 2:4])
    finally:
        capture.detach()


def test_ac_inherits_token_preprocessing_and_freezes_both_backbones(sft, monkeypatch):
    from lerobot.configs.policies import PreTrainedConfig
    from rlt_so101_dual.adapters.lerobot.policies.configuration_rlt_ac import ChunkACPolicyConfig
    from rlt_so101_dual.adapters.lerobot.policies.configuration_rlt_token import RLTokenPolicyConfig
    from rlt_so101_dual.adapters.lerobot.policies.modeling_rlt_ac import ChunkACPolicy
    from rlt_so101_dual.adapters.lerobot.policies.modeling_rlt_token import RLTokenPolicy
    root, _, _ = sft
    token_cfg = RLTokenPolicyConfig(vla_pretrained_path=str(root), device="cpu", token_pool_size=32,
                                    image_only=True, active_camera_indices=[1], num_per_camera=256)
    token = torch.nn.Linear(2, 2)
    object.__setattr__(token, "_pi05", torch.nn.Linear(2, 2))
    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", lambda path: token_cfg)
    monkeypatch.setattr(RLTokenPolicy, "from_pretrained", lambda path, config: token)
    policy = ChunkACPolicy.__new__(ChunkACPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = ChunkACPolicyConfig(vla_pretrained_path=str(root), rl_token_pretrained_path="token",
                                        device="cpu")
    loaded = policy._load_rl_token_policy()
    assert policy.config.token_pool_size == 32
    assert policy.config.active_camera_indices == [1]
    assert policy.config.image_only
    assert not any(p.requires_grad for p in loaded.parameters())
    assert not any(p.requires_grad for p in loaded._pi05.parameters())


def test_stage2_cli_uses_native_policy_and_saves_resume_metadata(sft, monkeypatch, tmp_path):
    from rlt_so101_dual.cli import train_rl_token as cli
    from rlt_so101_dual.adapters.lerobot.policies import modeling_rlt_token
    from rlt_so101_dual.adapters.lerobot import demo_loader
    from rlt_so101_dual.core.config import RLTConfig
    root, _, _ = sft
    seen = []

    class TinyPolicy(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg
            self.rl_token = torch.nn.Linear(12, 1)
            self._num_image_tokens = 768

        def forward(self, batch):
            seen.append(batch)
            return self.rl_token(batch["observation.state"]).square().mean(), {}

        def save_pretrained(self, path):
            self.config.save_pretrained(path)
            save_file(self.rl_token.state_dict(), str(path / "model.safetensors"))

    monkeypatch.setattr(modeling_rlt_token, "RLTokenPolicy", TinyPolicy)
    monkeypatch.setattr(demo_loader, "make_demo_loader", lambda **kw: itertools.cycle([raw_demo()]))
    config = RLTConfig()
    config.demo_adaptation.warmup_steps = 0
    monkeypatch.setattr(cli, "load_training_config", lambda path: config)
    out = tmp_path / "token"
    argv = ["train", "--model-path", str(root), "--demo-dataset-path", "demo", "--device", "cpu",
            "--steps", "2", "--output-dir", str(out), "--active-cameras", "left_wrist",
            "--token-pool-size", "32"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert len(seen) == 2
    torch.testing.assert_close(seen[0]["observation.state"], torch.full((2, 12), .5))
    saved = torch.load(out / "demo_adapt_checkpoint.pt", weights_only=False)
    assert saved["step"] == 2
    assert saved["metadata"]["preprocessing_version"] == 1
    assert saved["metadata"]["active_camera_indices"] == [1]
    assert saved["metadata"]["token_pool_size"] == 32
    assert saved["optimizer"]["state"]
    assert (out / "pretrained_model" / "policy_preprocessor.json").is_file()
    cfg = json.loads((out / "pretrained_model" / "config.json").read_text())
    assert cfg["vla_fingerprint"] == checkpoint_fingerprint(root)
    # Saved processors remain independently reloadable, including tokenizer identity.
    reloaded, _ = load_sft_pi05_processors(str(out / "pretrained_model"), device="cpu")
    obs, actions = raw_demo()
    torch.testing.assert_close(prepare_token_batch(obs, actions, reloaded, "task")["observation.state"],
                               torch.full((2, 12), .5))
    monkeypatch.setattr(sys, "argv", argv + ["--steps", "3", "--resume-checkpoint",
                                            str(out / "demo_adapt_checkpoint.pt")])
    cli.main()
    resumed = torch.load(out / "demo_adapt_checkpoint.pt", weights_only=False)
    assert resumed["step"] == 3
    assert len(resumed["losses"]) == 3
    assert all(int(s["step"]) == 3 for s in resumed["optimizer"]["state"].values())
    # A pre-fix checkpoint cannot be silently resumed under new preprocessing.
    saved["metadata"].pop("preprocessing_version")
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    monkeypatch.setattr(sys, "argv", argv + ["--resume-checkpoint", str(legacy)])
    with pytest.raises(ValueError, match="preprocessing_version"):
        cli.main()
