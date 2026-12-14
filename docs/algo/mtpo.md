# Metric-Transformed Policy Optimization (MTPO)

Last updated: 12/14/2026.

MTPO-Sqrt applies a fixed radius $\epsilon$ around the old policy in the
coordinate $z=2\sqrt{p}$. For each sampled token, the probability bounds are

$$
p_{\mathrm{low}}=\bigl[\max(0,\sqrt{p_0}-\epsilon/2)\bigr]^2,\qquad
p_{\mathrm{high}}=\bigl[\min(1,\sqrt{p_0}+\epsilon/2)\bigr]^2.
$$

The loss uses the original importance ratio $r=p/p_0$ and the PPO surrogate
$-\min(rA,\operatorname{clip}(r,p_{\mathrm{low}}/p_0,p_{\mathrm{high}}/p_0)A)$.
The bounds apply to individual sampled tokens. A full-distribution squared
Hellinger distance requires summing over the vocabulary.

The [Qwen3-8B example](../../examples/mtpo_trainer/run_qwen3_8b_fsdp.sh) uses
GSM8K, FSDP, vLLM, and console logging on eight NVIDIA GPUs by default. Run it
from the repository root in an environment with verl and vLLM installed:

```bash
python3 examples/data_preprocess/gsm8k.py
MTPO_USE_DUAL_CLIP=true bash examples/mtpo_trainer/run_qwen3_8b_fsdp.sh
POLICY_LOSS_MODE=vanilla bash examples/mtpo_trainer/run_qwen3_8b_fsdp.sh
```

Both runs use the same dual-clip cap and separate checkpoint directories. Set
`MTPO_EPSILON` to change the radius. Use `MODEL_PATH`, `TRAIN_FILE`, `TEST_FILE`,
`NGPUS_PER_NODE`, or `ROLLOUT_TP` to configure the model, dataset, or resources.
The script accepts trailing Hydra overrides.

To enable MTPO in an existing `verl.trainer.main_ppo` GRPO command, add:

```bash
algorithm.adv_estimator=grpo \
actor_rollout_ref.actor.policy_loss.loss_mode=mtpo \
actor_rollout_ref.actor.policy_loss.mtpo_epsilon=0.01
```

Keep the same rollout count, reward and loss aggregation as the baseline.
`seq-mean-token-mean` averages tokens within each response before averaging
responses. `token-mean` averages across all valid tokens. Use old-policy
log-probability recomputation with `algorithm.rollout_correction.bypass_mode=false`.

The default uses the sign-dependent MTPO surrogate. For an ablation against the
built-in `vanilla` loss with its dual clip, set
`actor_rollout_ref.actor.policy_loss.mtpo_use_dual_clip=true` and use the same
`actor_rollout_ref.actor.clip_ratio_c` in both runs. Dual clipping caps the
effective ratio at `clip_ratio_c` for negative advantages.

MTPO computes both bounds in log space. A numerical guard caps the final log
ratio at 20 before exponentiation. `actor/mtpo_ratio_capfrac` tracks how often
that guard activates. The directional clipping metrics are
`actor/mtpo_clipfrac_upper` and `actor/mtpo_clipfrac_lower`.
