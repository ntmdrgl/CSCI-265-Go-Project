"""
MuZero's board-game loss function.
"""

import torch.nn.functional as F

def scale_gradient(tensor, scale):
    """Leave the forward value unchanged while multiplying its gradient."""
    return tensor * scale + tensor.detach() * (1 - scale)

def muzero_loss(
    policy_logits,
    values,
    target_policy,
    target_value,
    *,
    parameters=None,
    weight_decay=1e-4,
):
    """Policy cross-entropy + value MSE + optional L2 regularization for Go.

    Policies have shape (B, 82) or (B, K+1, 82), with the root first.
    Values match the batch/step dimensions, optionally ending in a size-1 axis.
    Targets are MCTS probabilities and player-to-move final outcomes; use
    all-zero policy targets past the game end. Value targets retain the final
    outcome, alternating perspective each ply, since Go has no reward head.

    Recurrent loss gradients are scaled by 1/K. During unrolling, also apply
    scale_gradient(h, 0.5) before feeding each recurrent state into dynamics.
    Supply all network parameters once, with optimizer weight decay disabled.
    """
    # Policy term: cross-entropy against the MCTS visit distribution.
    policy_loss = -(target_policy * F.log_softmax(policy_logits, dim=-1)).sum(dim=-1)

    # Value term: squared error against the final game outcome.
    values = values.reshape(policy_loss.shape)
    target_value = target_value.reshape(policy_loss.shape)
    value_loss = (values - target_value).square()

    # Sum prediction losses over time, average over the batch, and scale gradients.
    step_loss = policy_loss + value_loss

    if policy_logits.ndim == 3:
        num_unroll_steps = policy_logits.shape[1] - 1
        if num_unroll_steps:
            scales = step_loss.new_full((num_unroll_steps + 1,), 1 / num_unroll_steps)
            scales[0] = 1
            step_loss = scale_gradient(step_loss, scales)
        loss = step_loss.sum(dim=1).mean()
    else:
        loss = step_loss.mean()

    # Regularization term: weight_decay * (1/2) * sum of squared parameters.
    regularization_loss = loss.new_zeros(())
    if parameters is not None and weight_decay:
        for parameter in parameters:
            if parameter.requires_grad:
                regularization_loss += (weight_decay / 2) * parameter.square().sum()

    return loss + regularization_loss
