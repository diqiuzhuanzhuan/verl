# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU coverage for dynamically selected policy losses."""

import math

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import compute_policy_loss_dro, get_policy_loss_fn
from verl.trainer.ppo.metric_utils import add_mtpo_upper_clip_rates
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric, reduce_metrics
from verl.utils.py_functional import append_to_dict
from verl.workers.config.actor import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss


def _actor_config(*, loss_mode: str, dro_beta=None) -> ActorConfig:
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, dro_beta=dro_beta),
    )


def test_dro_matches_direct_formula_and_requires_positive_beta():
    old_log_prob = torch.tensor([[-1.0, -0.7, -0.2]])
    log_prob = torch.tensor([[-0.8, -0.9, -0.1]], requires_grad=True)
    advantages = torch.tensor([[2.0, -1.5, 9.0]])
    response_mask = torch.tensor([[1.0, 1.0, 0.0]])
    beta = 0.05
    config = _actor_config(loss_mode="dro", dro_beta=beta)

    loss, _ = compute_policy_loss_dro(old_log_prob, log_prob, advantages, response_mask, "token-mean", config)
    log_ratio = log_prob - old_log_prob
    expected = (-(log_prob * advantages - 0.5 * beta * log_ratio.square()) * response_mask).sum()
    expected = expected / response_mask.sum()
    torch.testing.assert_close(loss, expected)

    with pytest.raises(ValueError, match="dro_beta"):
        compute_policy_loss_dro(
            old_log_prob,
            log_prob,
            advantages,
            response_mask,
            "token-mean",
            _actor_config(loss_mode="dro"),
        )


@pytest.mark.parametrize("dual_clip,aggregation", [(False, "token-mean"), (True, "seq-mean-token-mean")])
def test_mtpo_worker_loss_matches_probability_bounds(dual_clip, aggregation):
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=aggregation,
        policy_loss=PolicyLossConfig(loss_mode="mtpo", mtpo_epsilon=0.1, mtpo_use_dual_clip=dual_clip),
    )
    nan = float("nan")
    data = TensorDict(
        {
            "prompts": torch.zeros(2, 1, dtype=torch.long),
            "responses": torch.zeros(2, 3, dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
            "response_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            "old_log_probs": torch.tensor([[0.04, 0.04, 0.9801], [0.25, 0.01, nan]]).log(),
            "advantages": torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, nan]]),
            "rollout_is_weights": torch.tensor([[1.0, 2.0, 1.0], [1.0, 1.0, nan]]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=5, global_batch_size=2)
    log_probs = torch.tensor([0.09, 0.01, 1.0, 0.5, 0.16, 0.09, 0.5]).log().requires_grad_()

    loss, metrics = ppo_loss(config, {"log_probs": log_probs}, data)

    # The positive row clips a probability increase and keeps a decrease. The
    # negative row clips a decrease and uses the original ratio for an increase,
    # subject to the optional dual-clip cap.
    positive_sum = -(0.25**2 / 0.04 + 2 * 0.01 / 0.04 + 1 / 0.9801)
    negative_sum = 0.45**2 / 0.25 + (3 if dual_clip else 0.09 / 0.01)
    if aggregation == "token-mean":
        expected = (positive_sum + negative_sum) / 5
        positive_denom = negative_denom = 5
    else:
        expected = (positive_sum / 3 + negative_sum / 2) / 2
        positive_denom, negative_denom = 6, 4
    torch.testing.assert_close(loss, torch.tensor(expected))
    assert metrics["actor/pg_clipfrac"].aggregate() == pytest.approx(2 / 5)
    assert metrics["actor/pg_clipfrac_lower"].aggregate() == pytest.approx(1 / 5 if dual_clip else 0.0)
    positive_tokens = metrics["actor/mtpo/p_old_ge_1e-2/positive_tokens"]
    assert positive_tokens.aggregation == AggregationType.COUNT
    assert positive_tokens.aggregate() == 3
    assert metrics["actor/mtpo/p_old_ge_1e-2/upper_clipped_tokens"].aggregate() == 1
    loss.backward()
    torch.testing.assert_close(
        log_probs.grad,
        torch.tensor(
            [
                0.0,
                -0.5 / positive_denom,
                -(1 / 0.9801) / positive_denom,
                0.0,
                0.0,
                0.0 if dual_clip else 9 / negative_denom,
                0.0,
            ]
        ),
    )


@pytest.mark.parametrize("floor", [0.0, 0.1])
def test_mtpo_min_clip_ratio(floor):
    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="mtpo", mtpo_min_clip_ratio=floor),
    )
    old = torch.tensor([[0.5, 0.9, 0.5, 0.9, 0.001, 0.001]])
    ratios = torch.tensor([[1.05, 0.95, 1.15, 0.85, 1.2, 0.8]])
    advantages = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    log_prob = (old * ratios).log().requires_grad_()
    loss, _ = get_policy_loss_fn("mtpo")(old.log(), log_prob, advantages, torch.ones_like(old), config=config)
    loss.backward()
    expected = torch.tensor([[-1.05, 0.95, 0.0, 0.0, -1.2, 0.8]]) / 6
    if floor == 0:
        expected[:, :2] = 0
    torch.testing.assert_close(log_prob.grad, expected)
    if floor == 0.1:
        torch.testing.assert_close(loss, torch.tensor((-1.05 + 0.95 - 1.1 + 0.9 - 1.2 + 0.8) / 6))


def test_mtpo_keeps_rare_token_ratios_and_bounds_finite():
    config = _actor_config(loss_mode="mtpo")
    old_log_prob = torch.tensor([[-1000.0, -1000.0, -1000.0, -20.0]], requires_grad=True)
    log_prob = torch.tensor([[-999.0, -900.0, -0.5, -21.0]], requires_grad=True)
    advantages = torch.tensor([[1.0, 1.0, 1.0, -1.0]])

    loss, metrics = get_policy_loss_fn("mtpo")(
        old_log_prob, log_prob, advantages, torch.ones_like(advantages), config=config
    )
    # The large ratios hit the numerical cap and the gradient still follows the
    # original ratio for the first token, even though exp(-1000) underflows.
    torch.testing.assert_close(loss, torch.tensor((math.exp(-1) - math.e - 2 * math.exp(20)) / 4))
    assert metrics["actor/mtpo_ratio_capfrac"] == pytest.approx(0.5)
    assert metrics["actor/mtpo_clipfrac_upper"] == pytest.approx(0.25)
    assert metrics["actor/mtpo_clipfrac_lower"] == 0.0
    loss.backward()
    torch.testing.assert_close(log_prob.grad, torch.tensor([[-math.e / 4, 0.0, 0.0, math.exp(-1) / 4]]))
    assert old_log_prob.grad is None


def test_mtpo_counts_upper_clips_by_old_probability():
    config = _actor_config(loss_mode="mtpo")
    old_probs = torch.tensor([[1e-5, 1e-4, 1e-3, 1e-2, 1e-5, 1e-5, 1e-5]])
    new_probs = torch.tensor([[0.1, 0.1, 1e-3, 0.1, 0.1, 0.1, 1e-5]])
    advantages = torch.tensor([[1, 1, 1, 1, -1, 1, 1]])
    response_mask = torch.tensor([[True, True, True, True, True, False, True]])

    _, metrics = get_policy_loss_fn("mtpo")(old_probs.log(), new_probs.log(), advantages, response_mask, config=config)
    expected = {
        "p_old_lt_1e-4": (2, 1),
        "p_old_1e-4_to_1e-3": (1, 1),
        "p_old_1e-3_to_1e-2": (1, 0),
        "p_old_ge_1e-2": (1, 1),
    }
    for name, (positive, clipped) in expected.items():
        assert metrics[f"actor/mtpo/{name}/positive_tokens"].aggregate() == positive
        assert metrics[f"actor/mtpo/{name}/upper_clipped_tokens"].aggregate() == clipped


def test_mtpo_upper_clip_rate_uses_total_counts_and_skips_empty_bins():
    prefix = "actor/mtpo/p_old_lt_1e-4"
    positive_key = f"{prefix}/positive_tokens"
    clipped_key = f"{prefix}/upper_clipped_tokens"
    metrics = {}
    for counts, clips in [([10, 990], [1, 9]), ([100, 100], [4, 4])]:
        minibatch = {}
        for key, values in [(positive_key, counts), (clipped_key, clips)]:
            per_rank = [Metric(AggregationType.COUNT, value) for value in values]
            minibatch[key] = Metric(AggregationType.COUNT, Metric.aggregate_dp(per_rank))
        append_to_dict(metrics, minibatch)

    metrics["actor/mtpo/p_old_ge_1e-2/positive_tokens"] = Metric(AggregationType.COUNT, 0)
    metrics["actor/mtpo/p_old_ge_1e-2/upper_clipped_tokens"] = Metric(AggregationType.COUNT, 0)
    reduce_metrics(metrics)
    add_mtpo_upper_clip_rates(metrics)

    assert metrics[positive_key] == 1200
    assert metrics[clipped_key] == 18
    assert metrics[f"{prefix}/upper_clip_rate"] == pytest.approx(18 / 1200)
    assert "actor/mtpo/p_old_ge_1e-2/upper_clip_rate" not in metrics
