# 真机在线 RL（online-train）

← [文档索引](README.md) | [全流程总览](00_end_to_end.md)

前置：SFT + RL Token 已训完并回传到采集机；硬件 preflight 全绿。

---

## 1. 算法阶段边界

| 阶段 | 训什么 | 冻什么 |
| --- | --- | --- |
| SFT | π0.5 | — |
| RL Token | Token 头（及 yaml 允许的部分） | 之后 VLA 通常冻结 |
| **Online** | **小 Actor + Critic** | **VLA + RL Token 冻结** |

Online 是**一条命令内**的 warmup → critic/actor 更新连续窗口，不是三条无关脚本。  
Actor/Critic 按论文主路径**在线从零**；未经批准不要加 offline warm-start。

显存主要由冻住的 π0.5 推理占用；训练的 Actor/Critic 很小。`nvidia-smi` 不会像 SFT 那样涨到十几 GB。

---

## 2. 开跑前

```bash
conda activate cjf_crp_rlt
cd ~/cjf_lerobot/rlt_so101_dual

export HF_HUB_OFFLINE=1 TORCHDYNAMO_DISABLE=1

rlt-so101-dual-preflight --setup-json configs/hardware/so101_dual_manifest.json
```

有 FAIL 别开工。两条 `HF_HUB_OFFLINE` / `TORCHDYNAMO_DISABLE` warn 可手动 export（online CLI 也会 `setdefault`）。  
从臂 `no status packet` / limp：断电 5 秒再上电后重跑 preflight。

---

## 3. 完整命令（采集机当前路径）

**不要传 `--config`**（`rlt-so101-dual-online-train` 不认该参数）。  
**不要 `--resume-from` 已抖坏的 Actor**；换新 `--save-dir` 从零开 Actor/Critic。

**默认对齐论文**（安全栈改为显式 A/B）：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `--actor-residual-to-ref` | **关** | 论文 `μ = f(x, ref)`；`--actor-residual-to-ref` 才是 SO101 残差安全 |
| `--actor-fixed-std` | **0.05** | 论文小高斯探索；`--actor-fixed-std 0` 执行均值（抗抖） |
| `--actor-action-clip-delta` | **未设** | 论文无夹；需要时再传 `0.05` |
| `--time-decay` / `--milestone-reward` | **1.0 / 0** | 稀疏终局奖；shaping 需显式打开 |
| `--stratified-sampling` | **关** | 均匀采样 + 干预换 BC 锚 |
| `--critic-only-episodes` | **10** | Actor 晚开 |

下面的 `SFT_CKPT` 和 `TOKEN_OUT` 沿用训练阶段的配套输出；`--num-episodes` / `--episode-time-s` 只约束**这一次进程**。
旧示例中的 SFT `020000` + Token from30k 不配套，不能继续照抄。

```bash
conda activate cjf_crp_rlt
cd ~/cjf_lerobot/rlt_so101_dual

export HF_HUB_OFFLINE=1 TORCHDYNAMO_DISABLE=1

TASK='Pick up the gray cylinder on the right and place it into the lower hole of the black container in the center, then pick up the white part on the left and insert it into the gray cylinder.'

GO_HOME='{"left_shoulder_pan.pos": 2317, "left_shoulder_lift.pos": 841, "left_elbow_flex.pos": 3066, "left_wrist_flex.pos": 2715, "left_wrist_roll.pos": 1899, "left_gripper.pos": 1597, "right_shoulder_pan.pos": 1943, "right_shoulder_lift.pos": 831, "right_elbow_flex.pos": 3068, "right_wrist_flex.pos": 2806, "right_wrist_roll.pos": 2017, "right_gripper.pos": 1604}'

rlt-so101-dual-online-train \
  --setup-json configs/hardware/so101_dual_manifest.json \
  --vla-path "$SFT_CKPT" \
  --rl-token-path "$TOKEN_OUT/pretrained_model" \
  --tokenizer-path ~/.cache/huggingface/hub/models--google--paligemma-3b-pt-224/snapshots/35e4f46485b4d07967e7e9935bc3786aad50687c \
  --task "$TASK" \
  --gamma 0.999 \
  --num-episodes 25 \
  --episode-time-s 180 \
  --reset-time-s 15 \
  --save-dir outputs/online_aligned_v1 \
  --dataset-tag online_aligned_v1 \
  --vcodec h264 \
  --no-play-sounds \
  --warmup-episodes 5 \
  --min-warmup-transitions 512 \
  --min-warmup-successes 3 \
  --min-warmup-failures 3 \
  --critic-only-episodes 10 \
  --utd-ratio 5 \
  --max-updates-per-episode 200 \
  --go-home-positions "$GO_HOME"
```

SO101 抗抖可选开关（非默认；默认已是论文路径，仅当真机原地抽时用）：

```bash
  --actor-residual-to-ref \
  --actor-fixed-std 0 \
  --actor-action-clip-delta 0.05 \
  --no-stratified-sampling
```

说明：

| 参数 | 含义 |
| --- | --- |
| `--num-episodes 25` | 本次进程约录到 25 集后停；可改大；续跑用 `--resume-from` + 同一 `--save-dir` |
| `--episode-time-s 180` | 单集最长秒数，超时自动收束；正常仍用 `s`/`f` 主动结束 |
| `--critic-only-episodes 10` | warmup 后再 10 集只训 critic，然后开 actor |
| `--go-home-positions` | park 的 raw ticks；可用 `$GO_HOME`；重录：`rlt-so101-dual-record-pose --setup-json configs/hardware/so101_dual_manifest.json` |
| `--gamma 0.999` | **必须显式传**（30 fps 下 0.99 半衰期过短） |

启动摘要应看到：`residual_to_ref=False`、`fixed_std=0.05`、`actor_action_clip_delta=None`。

2026-11-28 起，Critic TD target、Actor 的 Q 查询和执行共享动作变换：不再将 QUANTILES
动作硬裁到 ±1；若设置 clip-delta，则三处均限制相对参考动作的偏移。BC 仍约束原始 Actor
均值，以便把越界输出拉回。探索噪声仍仅用于采集，TD3 默认使用确定性目标均值。
该修改改变训练目标，旧 online state 不能直接 `--resume-from`；使用新的 save-dir 从零训练 AC。
现有 checkpoint / replay 文件保持原样，仍可用于只读诊断。

也可把 park 存成文件再读入：

```bash
# GO_HOME=$(cat configs/hardware/go_home_park.json)
```

---

## 4. 何时才真正开始训练

默认（及上表）门槛**全部满足**后才有梯度：

1. 完成集数 ≥ `warmup_episodes`（5）  
2. replay 中 transition ≥ `min_warmup_transitions`（512；约关键段累计 ~3 分钟量级）  
3. 成功关键段结局 ≥ 3 **且** 失败关键段结局 ≥ 3（看 **`r`/`u`**，不是只看 `s`/`f`）  
4. buffer ≥ `batch_size`（256）  

之后：先 **critic-only**（默认 / 上例 **10** 集），再解冻 **actor**。

日志信号：

- `warmup not yet satisfied ... failures=N (need 3)`  
- `warmup satisfied ... gradient updates start now (critic-only ...)`  
- 之后出现 `actual_updates` / loss；`latest_online_state.pt` 里 `critic_step > 0`

短会话务必**前几集打出 ≥3 次 `u` 失败**，否则会一直卡在 warmup（`critic_step=0`）。

中途检查：

```bash
python - <<'PY'
import torch
p = "outputs/online_from30k_1h_c4/latest_online_state.pt"
s = torch.load(p, map_location="cpu", weights_only=False)
print("episodes", s["recorded_episodes"])
print("buffer", s["replay_buffer_total_added"])
print("warmup_at", s["warmup_completed_at_episode"])
print("critic_step", int(s["critic_step"]))
PY
```

---

## 5. 在线键位（与纯演示不同）

| 键 | 作用 |
| --- | --- |
| `r` | **开始**关键段；再按一次 = 关键段**成功**结束并 flush |
| `u` | 关键段**失败**结束并 flush |
| `m` | 里程碑奖励 |
| `space` / `x` | 人工接管（estop 类键也是接管，不是硬件急停） |
| `s` / `f` | 结束**整集**（成功/失败） |
| `←` | **作废本集**：`discard` / replay `rollback` |
| `Esc` / `↑` | 停止整场 |

推荐顺序：开跑后手离键盘让 VLA 先动 → **`r` 进关键段** → 做完再 **`r`/`u`** → 必要时再 **`s`/`f`** 收整集 → go-home → reset 窗摆场景。

人工接管会**替换最近一条 transition 的 BC 锚点**；分层采样里干预权重大，勿乱按。  
每集开头约 2 s 会忽略误触；仍尽量别在别的窗口打字。

纯遥操演示采集键位见 [record-demos.md](record-demos.md)。

---

## 6. 安全

- **软件不是急停**；人必须能碰到主臂或切断从臂电源。  
- `max_relative_target` 等限制降低猛冲，但不能替代物理急停。  
- 总线 `no status packet`：停手 → 从臂断电重启 → preflight → 再开。

---

## 7. 与配置的关系

[`configs/rlt/so101_dual_rlt.yaml`](../../configs/rlt/so101_dual_rlt.yaml) 给出形状与部分默认；**online 超参以 CLI argparse 为准**（本 CLI **无** `--config`）。

| 参数 | 建议 | 说明 |
| --- | --- | --- |
| `gamma` | **0.999** | 显式传 |
| `time_decay` | **1.0（默认）** | 论文稀疏奖；`0.98` 仅 shaping A/B |
| `actor-residual-to-ref` | **关（默认）** | 论文绝对 Actor；开 = SO101 安全 |
| `actor-fixed-std` | **0.05（默认）** | 论文探索；`0` = 抗抖 |
| `actor-action-clip-delta` | **未设（默认）** | 论文无夹；需要时再传 |
| `stratified-sampling` | **关（默认）** | 均匀采样 + 干预换锚 |
| `critic-only-episodes` | **10（默认）** | 短会话可改小，但 Actor 更早动手 |
| `utd-ratio` | **5（默认）** | 论文 UTD |
| `beta` | 以实测 / CLI 默认为准 | 勿盲抄 Evo-RLT / openpi-RLT |

---

## 8. 代码入口

| 路径 | 作用 |
| --- | --- |
| `adapters/lerobot/record/online_cli.py` | CLI |
| `adapters/lerobot/record/online_trainer.py` | 在线训练逻辑 |
| `adapters/lerobot/online_collector.py` | 转移采集 |
| `adapters/lerobot/policies/modeling_rlt_ac.py` | `policy.type=rlt_ac` |
| `core/actor.py` / `critic.py` / `losses.py` | 算法核心 |

---

## 9. 评测思路

Online 跑出一定 episodes 后：

- 对比 VLA 裸 rollout vs RLT（同 task、同场景）  
- 看成功率、干预频率、集间稳定性  
- 可用 `rlt-so101-dual-critic-health` 看 Critic 对动作敏感度  

改进算法优先改 `core/`；改真机环改 `adapters/lerobot/record/`。
