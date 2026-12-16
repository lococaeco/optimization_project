"""Log-probabilities, reference features and the policy update.

Every trajectory is stored as two rows (one per role, see rollout.py).  The
policy is shared, so the log-likelihood of a trajectory is the sum over both
rows.  Most of the forward code (remove-padding + flash-attention) is the
standard veRL/ReMA actor code.
"""

from collections import defaultdict

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl.utils.device import get_device_id
from verl.utils.torch_functional import logprobs_from_logits

from .objectives import (
    IGNORE,
    grpo_turn_loss,
    flow_loss,
    intent_tag_sum,
    per_turn_sum,
    post_intent_positions,
    suffix_from_turns,
)
from .prompts import ROLES

try:
    from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

ROW_KEYS = ("input_ids", "labels", "attention_mask", "position_ids")


def role_rows(batch, role):
    return {k: batch[f"{role}_{k}"] for k in ROW_KEYS}


class Actor:
    def __init__(self, config, module, optimizer=None):
        self.config = config
        self.module = module
        self.optimizer = optimizer

    # ------------------------------------------------------------------ forward
    def forward(self, rows, temperature, return_hidden=False):
        """Token log-probs [B, L] (aligned with `labels`) and optionally the last hidden states."""
        input_ids, mask, pos = rows["input_ids"], rows["attention_mask"], rows["position_ids"]
        labels = rows["labels"].clamp(min=0)  # labels are already shifted by the rollout code
        B, L = input_ids.shape
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), mask)
            ids_rmpad = ids_rmpad.transpose(0, 1)
            labels_rmpad = unpad_input(labels.unsqueeze(-1), mask)[0].transpose(0, 1).squeeze(0)
            pos_rmpad = index_first_axis(rearrange(pos.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)
            out = self.module(
                input_ids=ids_rmpad,
                attention_mask=None,
                position_ids=pos_rmpad,
                use_cache=False,
                output_hidden_states=return_hidden,
            )
            logits = out.logits.squeeze(0)
            logits.div_(temperature)
            logp = logprobs_from_logits(logits=logits, labels=labels_rmpad)
            logp = pad_input(logp.unsqueeze(-1), indices=indices, batch=B, seqlen=L).squeeze(-1)
            if not return_hidden:
                return logp, None
            hidden = pad_input(out.hidden_states[-1].squeeze(0), indices=indices, batch=B, seqlen=L)
            return logp, hidden

    @torch.no_grad()
    def compute_log_prob(self, data):
        self.module.eval()
        size = data.meta_info["micro_batch_size"]
        out = [self.forward(mb, data.meta_info["temperature"])[0] for mb in data.batch.split(size)]
        return torch.cat(out)

    @torch.no_grad()
    def compute_log_prob_with_states(self, data):
        """Reference log-probs + the hidden states the flow head reads:
        root state s_0 (end of the prompt) and every post-intent state s_t (end of "</action>")."""
        self.module.eval()
        size, T = data.meta_info["micro_batch_size"], data.meta_info["max_turns"]
        logps, roots, posts, founds = [], [], [], []
        for mb in data.batch.split(size):
            logp, hidden = self.forward(mb, data.meta_info["temperature"], return_hidden=True)
            B, L, H = hidden.shape
            steps = mb["step_ids"]
            # first labeled position of turn 0 = last prompt token, before the first intent is chosen
            pos = torch.arange(L, device=steps.device).expand(B, L)
            root_idx = pos.masked_fill(~steps.eq(0), L).amin(1).clamp(max=L - 1)
            root = hidden.gather(1, root_idx[:, None, None].expand(B, 1, H))[:, 0]
            idx, found = post_intent_positions(mb["action_end_mask"], steps, T)
            post = hidden.gather(1, idx.clamp(max=L - 1)[:, :, None].expand(B, T, H))
            logps.append(logp)
            roots.append(root.float())
            posts.append(torch.where(found[:, :, None], post.float(), 0.0))
            founds.append(found)
        return torch.cat(logps), torch.cat(roots), torch.cat(posts), torch.cat(founds)

    # ------------------------------------------------------------------ losses
    def _flow_head(self):
        module = self.module._fsdp_wrapped_module if isinstance(self.module, FSDP) else self.module
        return module.proj_z

    def _flow_micro_loss(self, mb, temperature):
        meta, reason = ROLES
        logp = {role: self.forward(role_rows(mb, role), temperature)[0] for role in ROLES}
        T = mb["post_intent_found"].size(1)
        log_ratio = {role: logp[role] - mb[f"{role}_ref_log_prob"] for role in ROLES}
        turns = per_turn_sum(log_ratio[meta], mb[f"{meta}_labels"], mb[f"{meta}_step_ids"], T) + per_turn_sum(
            log_ratio[reason], mb[f"{reason}_labels"], mb[f"{reason}_step_ids"], T
        )
        tag_end, _ = post_intent_positions(mb[f"{meta}_action_end_mask"], mb[f"{meta}_step_ids"], T)
        tags = intent_tag_sum(log_ratio[meta], mb[f"{meta}_labels"], mb[f"{meta}_step_ids"], tag_end, T)
        traj_log_ratio = turns.sum(1)
        suffix_log_ratio = suffix_from_turns(turns, tags)

        meta_labels = mb[f"{meta}_labels"]
        active = torch.stack(
            [(meta_labels.ne(IGNORE) & mb[f"{meta}_step_ids"].eq(t)).any(1) for t in range(T)], 1
        )
        # trajectories with a broken format or no answer are not used by the balance loss
        valid = mb["trajectory_ok"] & active.any(1) & (~active | mb["post_intent_found"]).all(1)

        behavior = sum(
            torch.where(mb[f"{role}_labels"].ne(IGNORE), logp[role].float() - mb[f"{role}_old_log_prob"], 0.0).sum(1)
            for role in ROLES
        )
        head = self._flow_head()
        dtype = next(head.parameters()).dtype
        root_flow = head(mb["root_state"].to(dtype)).float()
        post_flow = head(mb["post_intent_states"].to(dtype)).float()
        loss, stats = flow_loss(
            root_flow, post_flow, traj_log_ratio, suffix_log_ratio, mb["reward"], active & valid[:, None],
            behavior, beta=self.config.beta, alpha=self.config.alpha, is_clip=self.config.is_clip,
        )
        loss = torch.where(valid, loss, 0.0)
        n_valid = valid.sum().clamp(min=1)
        metrics = {
            "loss/flow": (loss.sum() / n_valid).item(),
            "flow/root_residual_sq": torch.where(valid, stats["r0"].square(), 0.0).sum().div(n_valid).item(),
            "flow/subtb_residual_sq": (
                torch.where(active & valid[:, None], stats["rt"].square(), 0.0).sum()
                / (active & valid[:, None]).sum().clamp(min=1)
            ).item(),
            "flow/log_Z": torch.where(valid, root_flow, 0.0).sum().div(n_valid).item(),
            "flow/is_weight": torch.where(valid, stats["weight"], 0.0).sum().div(n_valid).item(),
            "flow/valid_fraction": valid.float().mean().item(),
            # log pi_theta(tau) - log pi_ref(tau); ~0 at the start, grows as the policy moves away from the reference
            "flow/log_ratio": torch.where(valid, traj_log_ratio, 0.0).sum().div(n_valid).item(),
        }
        return loss.sum(), metrics

    def _grpo_micro_loss(self, mb, temperature):
        T = int(mb["num_turns"].max().clamp(min=1))
        loss, clipped, turns, kl, tokens = 0.0, 0, 0, 0.0, 0
        for role in ROLES:
            logp = self.forward(role_rows(mb, role), temperature)[0]
            old = mb[f"{role}_old_log_prob"]
            labels = mb[f"{role}_labels"]
            row_loss, n_clipped, n_turns = grpo_turn_loss(
                logp, old, mb["advantage"], labels, mb[f"{role}_step_ids"], T, self.config.clip_ratio
            )
            loss = loss + row_loss / len(ROLES)  # ReMA: mean over the rows (one per role) of a trajectory
            clipped, turns = clipped + n_clipped, turns + n_turns
            mask = labels.ne(IGNORE)
            kl = kl + torch.where(mask, old - logp.detach(), 0.0).sum()
            tokens = tokens + mask.sum()
        metrics = {
            "loss/grpo": loss.mean().item(),
            "grpo/clip_fraction": (clipped / turns.clamp(min=1)).item(),
            "grpo/approx_kl": (kl / tokens.clamp(min=1)).item(),
        }
        return loss.sum(), metrics

    # ------------------------------------------------------------------ update
    def _optimizer_step(self):
        head_params = list(self._flow_head().parameters())
        world = dist.get_world_size() if dist.is_initialized() else 1
        for p in head_params:  # the flow head lives outside FSDP -> average its grads by hand
            if p.grad is not None and world > 1:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world)
        head_grads = [p.grad for p in head_params]
        for p in head_params:  # clip only the language-model grads
            p.grad = None
        grad_norm = self.module.clip_grad_norm_(self.config.grad_clip)
        for p, g in zip(head_params, head_grads, strict=True):
            p.grad = g
        if torch.isfinite(grad_norm):
            self.optimizer.step()
        return grad_norm

    def update_policy(self, data):
        temperature = data.meta_info["temperature"]
        micro_loss = self._flow_micro_loss if self.config.objective == "flow" else self._grpo_micro_loss
        self.module.train()
        metrics = defaultdict(list)
        for _ in range(self.config.ppo_epochs):
            for mini in data.batch.split(self.config.ppo_mini_batch_size):
                # normalizer = number of trajectories used by the loss (averaged over GPUs)
                if self.config.objective == "flow":
                    count = mini["trajectory_ok"].float().sum().to(get_device_id())
                else:
                    count = torch.tensor(float(len(mini)), device=get_device_id())
                if dist.is_initialized():
                    dist.all_reduce(count)
                    count /= dist.get_world_size()
                if count.item() == 0:
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                for micro in mini.split(self.config.ppo_micro_batch_size_per_gpu):
                    micro = micro.to(get_device_id())
                    loss_sum, m = micro_loss(micro, temperature)
                    (loss_sum / count).backward()
                    for k, v in m.items():
                        metrics[k].append(v)
                metrics["optim/grad_norm"].append(self._optimizer_step().item())
        self.optimizer.zero_grad(set_to_none=True)
        return dict(metrics)
