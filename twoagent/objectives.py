"""Training objectives.

grpo  : ReMA's objective (GRPO advantages + PPO-style clipped ratio).  Kept as the baseline.
flow  : flow-balance objective with one residual per intent turn (ours).

For one trajectory tau with binary reward r in {0, 1}:

    log_ratio(.)  = log pi_theta(.) - log pi_ref(.)        (summed over generated tokens)

    R_0 = log Z(x)   + log_ratio(tau)          - r / beta    # trajectory balance (TB), root -> end
    R_t = log F(s_t) + log_ratio(tau after s_t) - r / beta    # BF-SubTB, post-intent state -> end

    loss(tau) = R_0^2 + alpha / T * sum_{t=1..T} R_t^2

s_t is the state right after the intent tag of turn t was chosen.  log Z(x) and
log F(s_t) come from a small MLP ("flow head") that reads the frozen reference
model's hidden state at that position.  Every R_t is anchored directly to the
verified final reward (no bootstrapping from another learned flow).
alpha = 0 gives plain TB.  At the optimum, pi_theta(tau) is proportional to
pi_ref(tau) * exp(r / beta), the same target as KL-regularized RL.
"""

import math

import torch
from torch import nn

IGNORE = -100


# ----------------------------------------------------------------------------- flow head
class FlowHead(nn.Module):
    """3-layer MLP: hidden state of the reference model -> scalar log-flow."""

    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, hidden):
        return self.net(hidden.detach()).squeeze(-1)


# ----------------------------------------------------------------------------- bookkeeping per turn
def post_intent_positions(action_end_mask, step_ids, num_turns):
    """Position of the closing "</action>" token of every turn -> ([B, T] index, [B, T] found)."""
    B, L = step_ids.shape
    pos = torch.arange(L, device=step_ids.device).expand(B, L)
    index, found = [], []
    for t in range(num_turns):
        hit = action_end_mask.bool() & step_ids.eq(t)
        index.append(pos.masked_fill(~hit, L).amin(1))
        found.append(hit.sum(1).eq(1))
    return torch.stack(index, 1), torch.stack(found, 1)


def per_turn_sum(values, labels, step_ids, num_turns):
    """Sum token values (e.g. log-ratios) separately for every turn -> [B, T]."""
    valid = labels.ne(IGNORE)
    return torch.stack(
        [torch.where(valid & step_ids.eq(t), values.float(), 0.0).sum(1) for t in range(num_turns)], 1
    )


def intent_tag_sum(values, labels, step_ids, tag_end, num_turns):
    """Sum token values of the intent tag "<action>..</action>" of every turn -> [B, T]."""
    valid = labels.ne(IGNORE)
    pos = torch.arange(labels.size(1), device=labels.device)[None, :]
    out = []
    for t in range(num_turns):
        # label at position p scores token p+1, so positions < tag_end cover the tag tokens
        mask = valid & step_ids.eq(t) & pos.lt(tag_end[:, t : t + 1])
        out.append(torch.where(mask, values.float(), 0.0).sum(1))
    return torch.stack(out, 1)


def suffix_from_turns(turn_values, tag_values):
    """Sum over turns t..T, minus the intent tag of turn t (s_t already contains it)."""
    return turn_values.flip(1).cumsum(1).flip(1) - tag_values


# ----------------------------------------------------------------------------- losses
def flow_loss(root_log_flow, post_log_flow, traj_log_ratio, suffix_log_ratio, reward, turn_mask,
               behavior_log_ratio, beta, alpha, is_clip=10.0):
    """Per-trajectory flow-balance loss (see module docstring).  Returns (loss [B], stats)."""
    target = reward.float() / beta
    r0 = root_log_flow + traj_log_ratio - target
    rt = post_log_flow + suffix_log_ratio - target[:, None]
    num_turns = turn_mask.sum(1).clamp(min=1)
    sub_tb = torch.where(turn_mask, rt.square(), 0.0).sum(1) / num_turns
    loss = r0.square() + alpha * sub_tb
    # Off-policy correction between the policy that sampled the data and the current one
    # (only differs after the first mini-batch update).  Detached and clipped from above.
    weight = behavior_log_ratio.detach().float().clamp(max=math.log(is_clip)).exp()
    return weight * loss, {"r0": r0, "rt": rt, "weight": weight}


def grpo_advantages(rewards, group_ids, eps=1e-6):
    """ReMA/GRPO: normalize rewards inside the group of rollouts of the same question."""
    adv = torch.zeros_like(rewards, dtype=torch.float32)
    groups = {}
    for i, g in enumerate(group_ids):
        groups.setdefault(g, []).append(i)
    for idx in groups.values():
        r = rewards[idx].float()
        std = r.std() if len(idx) > 1 else torch.tensor(1.0)
        adv[idx] = (r - r.mean()) / (std + eps)
    return adv


def grpo_turn_loss(log_prob, old_log_prob, advantage, labels, step_ids, num_turns, clip_ratio,
                   dual_clip=3.0, max_log_ratio=3.0):
    """ReMA's policy loss (clip_mode=turn, agg_mode=trajectory) for one role row.

    The PPO ratio is computed per turn from the mean token log-ratio of that turn,
    clipped as usual (plus dual-clip for negative advantages), then averaged over
    the turns of the row.  Returns ([B] loss, number of clipped turns, number of turns).
    """
    turn = torch.arange(num_turns, device=step_ids.device)
    mask = (labels.ne(IGNORE) & step_ids.ge(0))[..., None] & step_ids[..., None].eq(turn)  # [B, L, T]
    count = mask.sum(1)  # [B, T]
    has_turn = count > 0
    log_ratio = ((log_prob - old_log_prob)[..., None] * mask).sum(1) / count.clamp(min=1)
    ratio = log_ratio.clamp(max=max_log_ratio).exp()
    a = advantage[:, None]
    loss1 = -a * ratio
    loss2 = -a * ratio.clamp(1 - clip_ratio, 1 + clip_ratio)
    loss = torch.maximum(loss1, loss2)
    loss = torch.where(a < 0, torch.minimum(loss, -a * dual_clip), loss)
    per_row = torch.where(has_turn, loss, 0.0).sum(1) / has_turn.sum(1).clamp(min=1)
    return per_row, ((loss2 > loss1) & has_turn).sum(), has_turn.sum()
