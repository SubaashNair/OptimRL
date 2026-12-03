import numpy as np
import pytest
import torch
import torch.nn as nn

from optimrl.core import GRPO


@pytest.fixture
def sample_batch():
    """Create a sample batch of data for testing."""
    group_size = 5
    return {
        "log_probs_old": np.random.randn(group_size).astype(np.float64),
        "log_probs_ref": np.random.randn(group_size).astype(np.float64),
        "rewards": np.random.randn(group_size).astype(np.float64),
        "group_size": group_size,
    }


def test_grpo_initialization():
    """Test GRPO initialization with different parameters."""
    # Test default parameters
    grpo = GRPO()
    assert grpo.epsilon == 0.2
    assert grpo.beta == 0.1

    # Test custom parameters
    grpo = GRPO(epsilon=0.3, beta=0.2)
    assert grpo.epsilon == 0.3
    assert grpo.beta == 0.2

    # Test invalid parameters
    with pytest.raises(ValueError):
        GRPO(epsilon=-0.1)  # Epsilon should be positive
    with pytest.raises(ValueError):
        GRPO(beta=-0.1)  # Beta should be positive


def test_compute_loss_basic(sample_batch):
    """Test basic loss computation functionality."""
    grpo = GRPO()
    log_probs_new = np.random.randn(sample_batch["group_size"]).astype(np.float64)

    loss, grad = grpo.compute_loss(sample_batch, log_probs_new)

    # Unwrap the loss and check its type
    loss_val = loss.item()
    assert isinstance(loss_val, float)

    # Check output types and shapes
    assert isinstance(grad, np.ndarray)
    assert grad.shape == log_probs_new.shape
    assert grad.dtype == np.float64

    # Check for valid values
    assert not np.isnan(loss_val)
    assert not np.any(np.isnan(grad))
    assert not np.any(np.isinf(grad))


def test_compute_loss_identical_policies(sample_batch):
    """Test loss computation when policies are identical."""
    grpo = GRPO()
    # For an "identical policy" test, ensure that log_probs_new, log_probs_old,
    # and log_probs_ref are all the same.
    sample_batch["log_probs_ref"] = sample_batch["log_probs_old"].copy()
    log_probs_new = sample_batch["log_probs_old"].copy()

    loss, grad = grpo.compute_loss(sample_batch, log_probs_new)
    # KL and its gradient are zero when the policies match, and the loss is the
    # mean of centered advantages (~0). The per-sample gradient equals
    # -advantage / B.
    rewards_t = torch.as_tensor(sample_batch["rewards"], dtype=torch.float64)
    advantages = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)
    expected_grad = (-advantages / advantages.numel()).detach().numpy()
    assert np.allclose(grad, expected_grad, rtol=1e-5, atol=1e-8)
    assert abs(loss.item()) < 1e-5

    # Loss should be close to zero when policies are identical and rewards are standardized
    standardized_batch = sample_batch.copy()
    standardized_batch["rewards"] = (
        sample_batch["rewards"] - np.mean(sample_batch["rewards"])
    ) / np.std(sample_batch["rewards"])
    loss_standardized, _ = grpo.compute_loss(standardized_batch, log_probs_new)
    assert abs(loss_standardized.item()) < 1e-5


def test_input_validation():
    """Test input validation for various error cases."""
    grpo = GRPO()

    # Test invalid group size
    invalid_batch = {
        "log_probs_old": np.random.randn(3).astype(np.float64),
        "log_probs_ref": np.random.randn(4).astype(np.float64),
        "rewards": np.random.randn(3).astype(np.float64),
        "group_size": 3,
    }

    with pytest.raises(ValueError):
        grpo.compute_loss(invalid_batch, np.random.randn(4).astype(np.float64))

    # Test invalid data types
    float32_batch = {
        "log_probs_old": np.random.randn(3).astype(np.float32),
        "log_probs_ref": np.random.randn(3).astype(np.float32),
        "rewards": np.random.randn(3).astype(np.float32),
        "group_size": 3,
    }

    # Should handle float32 inputs by converting them
    loss, grad = grpo.compute_loss(float32_batch, np.random.randn(3).astype(np.float32))
    # Unwrap the loss
    assert isinstance(loss.item(), float)
    assert grad.dtype == np.float64

    # Test missing keys
    incomplete_batch = {
        "log_probs_old": np.random.randn(3).astype(np.float64),
        "group_size": 3,
    }
    with pytest.raises(KeyError):
        grpo.compute_loss(incomplete_batch, np.random.randn(3).astype(np.float64))


def test_reward_scaling(sample_batch):
    """Test that the algorithm is invariant to reward scaling."""
    grpo = GRPO()
    log_probs_new = np.random.randn(sample_batch["group_size"]).astype(np.float64)

    # Compute loss with original rewards
    loss1, grad1 = grpo.compute_loss(sample_batch, log_probs_new)

    # Scale rewards and compute loss again
    scaled_batch = sample_batch.copy()
    scaled_batch["rewards"] = sample_batch["rewards"] * 10.0

    loss2, grad2 = grpo.compute_loss(scaled_batch, log_probs_new)

    # Gradients should be similar despite reward scaling
    assert np.allclose(grad1, grad2, rtol=1e-5, atol=1e-8)


def test_numerical_stability():
    """Test numerical stability with extreme values."""
    grpo = GRPO()
    group_size = 5

    # Test with very large rewards
    large_batch = {
        "log_probs_old": np.random.randn(group_size).astype(np.float64),
        "log_probs_ref": np.random.randn(group_size).astype(np.float64),
        "rewards": (np.random.randn(group_size) * 1e6).astype(np.float64),
        "group_size": group_size,
    }

    log_probs_new = np.random.randn(group_size).astype(np.float64)
    loss, grad = grpo.compute_loss(large_batch, log_probs_new)

    # Use loss.item() inside np.isnan
    assert not np.isnan(loss.item())
    assert not np.any(np.isnan(grad))
    assert not np.any(np.isinf(grad))

    # Test with very small rewards
    small_batch = large_batch.copy()
    small_batch["rewards"] = np.random.randn(group_size).astype(np.float64) * 1e-6

    loss, grad = grpo.compute_loss(small_batch, log_probs_new)

    assert not np.isnan(loss.item())
    assert not np.any(np.isnan(grad))
    assert not np.any(np.isinf(grad))


def test_kl_penalty():
    """Test the effect of KL divergence penalty."""
    # Initialize with high beta (strong KL penalty)
    grpo_high_kl = GRPO(beta=1.0)
    grpo_low_kl = GRPO(beta=0.01)

    group_size = 5
    batch = {
        "log_probs_old": np.zeros(group_size).astype(np.float64),
        "log_probs_ref": np.zeros(group_size).astype(np.float64),
        "rewards": np.ones(group_size).astype(np.float64),
        "group_size": group_size,
    }

    # Try to deviate significantly from reference policy
    log_probs_new = np.ones(group_size).astype(np.float64)

    # Compute losses with different KL penalties
    loss_high_kl, grad_high_kl = grpo_high_kl.compute_loss(batch, log_probs_new)
    loss_low_kl, grad_low_kl = grpo_low_kl.compute_loss(batch, log_probs_new)

    # Check that with higher KL penalty, the loss magnitude is larger.
    assert abs(loss_high_kl.item()) > abs(loss_low_kl.item())

    # Convert gradients to numpy arrays before computing means.
    grad_high_np = grad_high_kl
    grad_low_np = grad_low_kl
    assert np.mean(np.abs(grad_high_np)) > np.mean(np.abs(grad_low_np))


# def test_clipping_behavior():
#     """Test the policy clipping mechanism."""
#     grpo = GRPO(epsilon=0.2)  # 20% clipping
#     group_size = 5

#     # Create a batch where the new policy deviates significantly from the old policy
#     batch = {
#         'log_probs_old': np.zeros(group_size).astype(np.float64),
#         'log_probs_ref': np.zeros(group_size).astype(np.float64),
#         'rewards': np.ones(group_size).astype(np.float64),
#         'group_size': group_size
#     }

#     # Test with policy updates of different magnitudes
#     small_update = np.ones(group_size).astype(np.float64) * 0.1  # Within clipping range
#     large_update = np.ones(group_size).astype(np.float64) * 0.5  # Outside clipping range

#     _, grad_small = grpo.compute_loss(batch, small_update)
#     _, grad_large = grpo.compute_loss(batch, large_update)

#     # Gradients should be larger for the small update (unclipped) than the large update (clipped)
#     assert np.mean(np.abs(grad_small)) > np.mean(np.abs(grad_large))


def test_clipping_behavior():
    """Test the policy clipping mechanism."""
    grpo = GRPO(epsilon=0.2)  # 20% clipping
    group_size = 5

    # Create a batch with positive advantages to test clipping
    batch = {
        "log_probs_old": np.zeros(group_size).astype(np.float64),
        "log_probs_ref": np.zeros(group_size).astype(np.float64),
        "rewards": np.ones(group_size).astype(np.float64),
        "group_size": group_size,
    }

    # Test range of policy updates
    update_sizes = np.linspace(0.1, 0.5, 5)
    grads = []

    for size in update_sizes:
        update = np.ones(group_size).astype(np.float64) * size
        _, grad = grpo.compute_loss(batch, update)
        grad_np = grad
        grads.append(np.mean(np.abs(grad_np)))

    # For updates beyond clipping threshold, gradient magnitude should plateau
    grads = np.array(grads)
    grad_changes = np.diff(grads)

    # Gradient changes should be smaller for larger updates (indicating clipping)
    assert np.mean(np.abs(grad_changes[:2])) > np.mean(np.abs(grad_changes[2:]))

    # You might add further assertions here based on your clipping expectations.
    assert all(g >= 0 for g in grads)


def test_batch_consistency():
    """Test that the algorithm behaves consistently across different batch sizes."""
    grpo = GRPO()

    # Create controlled data with identical patterns
    base_rewards = np.array([1.0, -1.0, 0.5, -0.5, 0.0])
    base_log_probs = np.array([-0.5, -0.5, -0.5, -0.5, -0.5])

    # Create batches
    batch_small = {
        "log_probs_old": base_log_probs.astype(np.float64),
        "log_probs_ref": base_log_probs.astype(np.float64),
        "rewards": base_rewards.astype(np.float64),
        "group_size": 5,
    }

    batch_large = {
        "log_probs_old": np.tile(base_log_probs, 2).astype(np.float64),
        "log_probs_ref": np.tile(base_log_probs, 2).astype(np.float64),
        "rewards": np.tile(base_rewards, 2).astype(np.float64),
        "group_size": 10,
    }

    # Use consistent policy updates
    log_probs_small = np.full(5, -0.3, dtype=np.float64)
    log_probs_large = np.full(10, -0.3, dtype=np.float64)

    loss_small, grad_small = grpo.compute_loss(batch_small, log_probs_small)
    loss_large, grad_large = grpo.compute_loss(batch_large, log_probs_large)

    loss_small_val = loss_small.item()
    loss_large_val = loss_large.item()
    loss_diff = abs(loss_small_val - loss_large_val)
    print("\nBatch Consistency Test Diagnostics:")
    print(f"Small batch - Loss: {loss_small_val:.6f}")
    print(f"Large batch - Loss: {loss_large_val:.6f}")
    print(f"Loss difference: {loss_diff:.6f}")

    # Depending on numerical variability, you might relax the tolerance.
    assert loss_diff < 1e-3, f"Loss difference {loss_diff} should be < 1e-3"


def test_loss_matches_for_row_and_column_log_probs():
    """(B,) and (B, 1) inputs are the same sample and must not broadcast."""
    grpo = GRPO(epsilon=0.2, beta=0.1)
    rewards = np.array([-1.0, 1.0, 0.5], dtype=np.float64)
    old = np.array([0.0, -0.2, 0.1], dtype=np.float64)
    ref = np.array([0.0, 0.0, -0.1], dtype=np.float64)
    new = np.array([0.0, 0.5, -0.3], dtype=np.float64)
    batch_1d = {
        "log_probs_old": old,
        "log_probs_ref": ref,
        "rewards": rewards,
        "group_size": 3,
    }
    # Mix columns and rows: old/ref/rewards as columns, new as a row, and the reverse.
    batch_col = {
        "log_probs_old": old.reshape(3, 1),
        "log_probs_ref": ref.reshape(3, 1),
        "rewards": rewards.reshape(3, 1),
        "group_size": 3,
    }

    loss_1d, grad_1d = grpo.compute_loss(batch_1d, new)
    loss_col, grad_col = grpo.compute_loss(batch_col, new.reshape(3, 1))
    loss_mixed, grad_mixed = grpo.compute_loss(batch_col, new)

    assert grad_1d.shape == (3,)
    assert grad_col.shape == (3, 1)
    assert np.allclose(loss_1d.detach().numpy(), loss_col.detach().numpy())
    assert np.allclose(loss_1d.detach().numpy(), loss_mixed.detach().numpy())
    assert np.allclose(grad_1d, grad_col.reshape(-1))
    assert np.allclose(grad_1d, grad_mixed)
    assert np.max(np.abs(grad_1d)) > 1e-2


def test_gradient_matches_hand_computed_reference():
    """Tiny clipped example, differentiated by hand (not by autograd).

    B = 2, epsilon = 0.2, beta = 0.1
    log_probs_old = log_probs_ref = [0, 0]
    log_probs_new = [0, 0.5]
    rewards = [-1, 1]

    Advantages use the unbiased standard deviation (torch.std default).
    ratio = [1, exp(0.5)]. exp(0.5) > 1.2 and the second advantage is positive,
    so sample 1 takes the clipped surrogate and its surrogate gradient is 0.
    Sample 0 is inside the clip range. KL is exp(ref) * (ref - new)^2.
    """
    grpo = GRPO(epsilon=0.2, beta=0.1)
    rewards = np.array([-1.0, 1.0], dtype=np.float64)
    old = np.array([0.0, 0.0], dtype=np.float64)
    ref = np.array([0.0, 0.0], dtype=np.float64)
    new = np.array([0.0, 0.5], dtype=np.float64)
    batch = {
        "log_probs_old": old,
        "log_probs_ref": ref,
        "rewards": rewards,
        "group_size": 2,
    }

    loss, grad = grpo.compute_loss(batch, new)

    advantages = (rewards - rewards.mean()) / (np.std(rewards, ddof=1) + 1e-8)
    ratio = np.exp(new - old)
    clipped = np.clip(ratio, 1.0 - grpo.epsilon, 1.0 + grpo.epsilon)
    unclipped_term = ratio * advantages
    clipped_term = clipped * advantages
    surrogate = np.minimum(unclipped_term, clipped_term)
    # Inside the clip range the two terms match, and both depend on log-prob
    # with the same derivative, so the min still contributes ratio * advantage.
    # Outside it, a strictly smaller clipped term contributes 0.
    d_surrogate = np.where(unclipped_term <= clipped_term, ratio * advantages, 0.0)
    d_kl = -2.0 * np.exp(ref) * (ref - new)
    batch_size = rewards.shape[0]
    expected_grad = -d_surrogate / batch_size + grpo.beta * d_kl / batch_size
    expected_loss = -surrogate.mean() + grpo.beta * np.mean(
        np.exp(ref) * (ref - new) ** 2
    )

    assert np.max(np.abs(grad)) > 1e-2
    assert np.allclose(grad, expected_grad, rtol=1e-6, atol=1e-8)
    assert np.allclose(loss.detach().numpy(), expected_loss, rtol=1e-6, atol=1e-8)
    # The positive-advantage sample is clipped: its gradient is only the KL term.
    assert np.allclose(grad[1], grpo.beta * d_kl[1] / batch_size)


def test_mismatched_batch_shapes_raise():
    """Batch-size mismatches and non-column ranks are ValueError, not broadcasts."""
    grpo = GRPO()
    batch = {
        "log_probs_old": np.zeros(3, dtype=np.float64),
        "log_probs_ref": np.zeros(3, dtype=np.float64),
        "rewards": np.ones(3, dtype=np.float64),
        "group_size": 4,
    }
    with pytest.raises(ValueError, match="group_size"):
        grpo.compute_loss(batch, np.zeros(3, dtype=np.float64))

    batch["group_size"] = 3
    with pytest.raises(ValueError, match=r"must have shape \(3,\) or \(3, 1\)"):
        grpo.compute_loss(batch, np.zeros((3, 2), dtype=np.float64))

    short_ref = batch.copy()
    short_ref["log_probs_ref"] = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError, match="log_probs_ref"):
        grpo.compute_loss(short_ref, np.zeros(3, dtype=np.float64))


@pytest.mark.parametrize("column", [False, True])
def test_train_step_increases_high_advantage_action_probability(column):
    """One update should raise the probability of actions with positive advantage."""
    torch.manual_seed(0)

    class ToyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_logits = nn.Parameter(torch.zeros(2))

        def forward(self, taken_actions):
            log_probs = torch.log_softmax(self.action_logits, dim=0)[taken_actions]
            if column:
                log_probs = log_probs.unsqueeze(-1)
            return log_probs

    actions = torch.tensor([0, 0, 1, 1])
    rewards = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    policy = ToyPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)
    grpo = GRPO(epsilon=0.2, beta=0.01)

    with torch.no_grad():
        old = policy(actions).detach().cpu().numpy()
        probs_before = torch.softmax(policy.action_logits, dim=0).clone()

    batch = {
        "log_probs_old": old,
        "log_probs_ref": old.copy(),
        "rewards": rewards.reshape(-1, 1) if column else rewards,
        "group_size": 4,
    }
    loss, metrics = grpo.train_step(policy, optimizer, batch, actions)

    probs_after = torch.softmax(policy.action_logits.detach(), dim=0)
    # Action 0 was taken on the high-reward samples.
    assert probs_after[0] > probs_before[0]
    assert probs_after[1] < probs_before[1]
    assert np.isfinite(loss)
    assert set(metrics) == {
        "loss",
        "clip_fraction",
        "policy_ratio_mean",
        "policy_ratio_std",
    }
    assert np.isfinite(metrics["policy_ratio_mean"])
