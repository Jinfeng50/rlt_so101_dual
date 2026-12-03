import copy
from types import SimpleNamespace

import pytest
import torch

from rlt_so101_dual.core.actor import ChunkActor
from rlt_so101_dual.core.losses import actor_loss, critic_loss
from rlt_so101_dual.adapters.lerobot.policies.action_modifier import RLTActionModifier


class RecordingCritic:
    def min_q(self, state, action):
        self.action = action
        return action.sum(-1, keepdim=True)

    def __call__(self, state, action):
        z = torch.zeros(state.shape[0], 1)
        return z, z


def fixture():
    actor = ChunkActor(3, 2, hidden_dim=4, num_layers=1, fixed_std=0, ref_dropout_p=0)
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor.net[-1].bias.copy_(torch.tensor([4.5, -3.5]))
    ref = torch.tensor([[4.0, -3.0]])
    batch = dict(state_vec=torch.zeros(1, 3), next_state_vec=torch.zeros(1, 3),
                 ref_chunk_flat=ref, next_ref_flat=ref, exec_chunk_flat=ref,
                 reward_seq=torch.zeros(1, 1), done=torch.zeros(1), actual_steps=torch.ones(1))
    return actor, batch


@pytest.mark.parametrize("bound", [None, 0.1, 0.0])
def test_target_actor_q_and_robot_share_action_transform(bound):
    actor, batch = fixture()
    critic = RecordingCritic()
    critic_loss(critic, critic, actor, batch, gamma=1, C=1, action_clip_delta=bound)
    target_action = critic.action.detach().clone()
    actor_loss(actor, critic, batch, beta=0.3, action_clip_delta=bound)
    objective_action = critic.action.detach().clone()
    modifier = RLTActionModifier(
        rl_token=SimpleNamespace(encode=lambda prefix: torch.zeros(1, 2)), actor=actor,
        phase_ctrl=SimpleNamespace(is_critical=True), chunk_length=1, action_dim=2,
        proprio_dim=1, action_clip_delta=bound,
    )
    execution = modifier.compute_chunk(batch["ref_chunk_flat"].reshape(1, 1, 2),
                                       torch.zeros(1, 1), torch.zeros(1, 1, 2)).flatten(1)
    expected = torch.tensor([[4.5, -3.5]]) if bound is None else torch.tensor([[4 + bound, -3 - bound]])
    torch.testing.assert_close(target_action, expected)
    torch.testing.assert_close(objective_action, execution)
    torch.testing.assert_close(execution, expected)


def test_saturated_q_keeps_bc_recovery_gradient():
    actor, batch = fixture()
    critic = RecordingCritic()
    loss = actor_loss(actor, critic, batch, beta=0.3, action_clip_delta=0.1)
    loss.backward()
    # dBC/dmu = 2 * beta * (mu-ref), while the saturated Q branch is flat.
    torch.testing.assert_close(actor.net[-1].bias.grad, torch.tensor([0.3, -0.3]))


def test_target_smoothing_cannot_move_pinned_joint():
    actor, batch = fixture()
    actor.set_pin_mask(torch.tensor([1.0, 0.0]))
    critic = RecordingCritic()
    critic_loss(critic, critic, actor, batch, gamma=1, C=1, target_policy_noise=100,
                action_clip_delta=0.1)
    assert critic.action[0, 0] == 4
    assert abs(critic.action[0, 1].item() + 3) <= 0.100001


def test_ac_forward_passes_bound_to_both_losses():
    from rlt_so101_dual.adapters.lerobot.policies.configuration_rlt_ac import ChunkACPolicyConfig
    from rlt_so101_dual.adapters.lerobot.policies.modeling_rlt_ac import ChunkACPolicy
    from rlt_so101_dual.core.critic import TwinCritic

    actor, batch = fixture()
    policy = ChunkACPolicy.__new__(ChunkACPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = ChunkACPolicyConfig(device="cpu", chunk_length=1, vla_reuse_horizon=1,
                                      actor_action_clip_delta=0.1, actor_update_interval=1, tau=0)
    policy.actor = actor
    policy.critic = TwinCritic(3, 2, hidden_dim=4, num_layers=1)
    policy.target_critic = copy.deepcopy(policy.critic)
    policy.register_buffer("_critic_step", torch.zeros((), dtype=torch.long))
    expected = critic_loss(policy.critic, policy.target_critic, actor, batch, gamma=0.99, C=1,
                           action_clip_delta=0.1) + actor_loss(actor, policy.critic, batch, 0.3,
                                                              action_clip_delta=0.1)
    native = {k: v for k, v in batch.items() if not k.endswith("flat")}
    for flat, key in (("exec_chunk_flat", "exec_chunk"), ("ref_chunk_flat", "ref_chunk"),
                      ("next_ref_flat", "next_ref_chunk")):
        native[key] = batch[flat].reshape(1, 1, 2)
    actual, _ = policy(native)
    torch.testing.assert_close(actual, expected)
