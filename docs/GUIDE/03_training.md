# 训练配置：π0.5 SFT → RL Token

← [文档索引](README.md) | [全流程总览](00_end_to_end.md)  
训练机细则： [A6000_TRAIN_GUIDE.md](A6000_TRAIN_GUIDE.md)

---

## 1. 在哪训

| 阶段 | 推荐机器 | 原因 |
| --- | --- | --- |
| π0.5 SFT | **A6000**（~48GB×2） | 权重大；采集机 16GB 全量 SFT 易 OOM 杀进程 |
| RL Token | **A6000** | 同上，挂 SFT ckpt |
| Actor/Critic | **采集机真机 online** | 论文主路径：在线从零；**不要**擅自加 offline critic warm-start |

权威超参文件：[`configs/rlt/so101_dual_rlt.yaml`](../configs/rlt/so101_dual_rlt.yaml)。

---

## 2. 数据准备

1. 各 `session_*`：`rlt-so101-dual-check-dataset` PASS  
2. 筛掉坏 episode（静态残缺、尾部截断等）  
3. `lerobot-edit-dataset --operation.type merge` 出独立 `*_merged_vN`  
4. 再对 merge 跑 check；确认 `episode_success` 仍在（delete/merge 有时会丢列，需补回）  
5. `rsync` 到 A6000：

```bash
rsync -avh --progress \
  ~/cjf_lerobot/rlt_so101_dual/data/so101_dual/<MERGED>/ \
  A6000:/mnt/EA83BDC1224D/cjf/rlt_so101_dual/data/so101_dual/<MERGED>/
```

当前主训练集示例：`0910_so101_dual_insert_s01_merged_v2`（63 eps / 83537 frames）。

---

## 3. Stage A — π0.5 SFT

要点（LeRobot 0.5.1）：

- **不要**同时传 `--policy.path` 与 `--policy.type`  
- 必须带 `--rename_map`（三相机 → π0.5 槽）  
- `task` / 数据集与采集一致  

完整可跑命令与环境红线见 [A6000_TRAIN_GUIDE.md](A6000_TRAIN_GUIDE.md) §4。摘要：

```bash
# 在 A6000，已 activate 专用 conda 前缀之后
DEMO=.../data/so101_dual/0910_so101_dual_insert_s01_merged_v2
SFT_OUT=.../outputs/pi05_sft_insert_s01_merged_v2
RENAME_MAP=$(python -c "import json; print(json.dumps(json.load(open('configs/rename_maps/so101_dual.json'))))")

export TORCHDYNAMO_DISABLE=1
export HF_HOME=/mnt/EA83BDC1224D/cjf/.hf_cache
export CUDA_VISIBLE_DEVICES=0

lerobot-train \
  --dataset.repo_id=local/0910_so101_dual_insert_s01_merged_v2 \
  --dataset.root="$DEMO" \
  --policy.path=lerobot/pi05_base \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --rename_map="$RENAME_MAP" \
  --batch_size=8 \
  --steps=30000 \
  --save_freq=5000 \
  --eval_freq=0 \
  --num_workers=4 \
  --wandb.enable=false \
  --output_dir="$SFT_OUT" \
  --job_name=pi05_sft_insert_s01_merged_v2
```

开训后立刻读 `$SFT_OUT/.../train_config.json`，核对 `rename_map` / `repo_id` / `job_name`。

产物目录：`$SFT_OUT/checkpoints/last/pretrained_model/`。

---

## 4. Stage B — RL Token

必须在 SFT 完成后；`--model-path` 指向 **SFT ckpt**，不要再用裸 `lerobot/pi05_base`。

2026-11-28 起，主 CLI 复用 `RLTokenPolicy` 和该 SFT 保存的完整处理器：原始关节值
只归一化一次，状态提示词由原生 PI05 处理器生成，图像由 PI05 等比例缩放并补边。
`--model-path` 必须是包含权重、config 和 pre/postprocessor 的本地完整 SFT 目录。

```bash
rlt-so101-dual-train-rl-token \
  --config configs/rlt/so101_dual_rlt.yaml \
  --model-path="$SFT_CKPT" \
  --demo-dataset-path="$DEMO" \
  --task-instruction="$TASK" \
  --device=cuda \
  --dtype=bfloat16 \
  --batch-size=4 \
  --steps=10000 \
  --save-every=2000 \
  --num-workers=0 \
  --output-dir="$TOKEN_OUT"
```

yaml 中与契约对齐的字段：`action_dim=12`、`cameras` 三键、`chunk_length=10`、`vla_horizon=50`、`rl_token.token_dim=2048`。  
真机 online 的 `gamma` 用 **0.999**（须在 online CLI 显式传）。

在线直接使用 `$TOKEN_OUT/pretrained_model/`，无需额外导出。目录保存 Token 配置和权重、
处理器及 VLA 内容指纹；`demo_adapt_checkpoint.pt` 同时保存优化器，供 `--resume-checkpoint` 使用。
VLA 搬机器可以改路径，但内容必须与 Token 配套。不能把基于 `030000` 的 Token 改配 `020000`。
旧 Token checkpoint 缺少新的预处理版本，不能作为本入口的续训起点；需用修正后的流程重新训练。
旧数据集格式不变，不需要因此重采。

---

## 5. 回传采集机

至少回传：

```text
outputs/pi05_sft_.../checkpoints/last/pretrained_model/
outputs/rl_token_.../
```

```bash
# 在采集机执行
rsync -avP A6000:.../outputs/pi05_sft_.../ ~/cjf_lerobot/rlt_so101_dual/outputs/pi05_sft_.../
rsync -avP A6000:.../outputs/rl_token_.../ ~/cjf_lerobot/rlt_so101_dual/outputs/rl_token_.../
```

然后进入 [05_online_rl.md](05_online_rl.md)。

---

## 6. 可选离线路径（非主线）

| CLI | 用途 |
| --- | --- |
| `rlt-so101-dual-build-transition-cache-v2` | 调损失 / 缓存转移 |
| `rlt-so101-dual-train-actor-critic` | 离线调 Critic / 损失 |

**不替代** `rlt-so101-dual-online-train`。未经批准不要加 offline AC warm-start。

---

## 7. 采集机冒烟（非全量）

`scripts/smoke_train_local_5070ti.sh` 仅用于小步冒烟；**全量 π0.5 SFT 请上 A6000**。
