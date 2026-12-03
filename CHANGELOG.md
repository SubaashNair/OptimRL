# Changelog

## 1.0.2

### Fixed

- `GRPO.compute_loss` reshaped advantages to `(batch, 1)` and then multiplied them by the policy ratio. When log-probs were the natural per-sample shape `(batch,)`, broadcasting expanded that product to `(batch, batch)`, so every sample's log-prob was mixed with every other sample's advantage. Advantages are group-normalised to mean zero, which made the policy gradient approximately zero and stopped the policy from learning. `GRPO.train_step` calls the same loss and had the same failure; ratio metrics in `train_step` could broadcast the same way.

  Log-probs, old log-probs, reference log-probs, rewards, and advantages are now aligned to `(batch,)` before the ratio, clip, and KL terms. Shapes `(batch,)` and `(batch, 1)` produce the same loss and the same gradients. Any other rank, or a batch dimension that does not match `group_size`, raises `ValueError`. The public method signatures are unchanged.

### Compatibility

- The supported Python versions are now 3.10 and later. 3.8 and 3.9 have reached end of life, and GitHub's `ubuntu-latest` runners (Ubuntu 26.04) no longer provide those interpreters.
