"""Training loop (runs in the driver process). Adapted from ReMA's multi-turn trainer.

One training step:
  1. take `train_batch_size` problems, make `n` rollouts each
     (a fraction `replay_fraction` of them follow a replayed intent structure)
  2. multi-turn generation with vLLM, binary reward with math-verify
  3. update the replay buffer with the intent structures that were used
  4. old / reference log-probs (+ flow-head inputs for the flow objective)
  5. policy update (flow or grpo objective)
"""

import json
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions

from .actor import ROW_KEYS
from .dataset import MathDataset, collate_fn
from .objectives import grpo_advantages
from .prompts import ROLES
from .replay import IntentReplay, structure_from_history
from .reward import MathReward
from .workers import ActorRolloutRefWorker


@contextmanager
def timer(name, timings):
    start = time.time()
    yield
    timings[f"time/{name}"] = timings.get(f"time/{name}", 0.0) + time.time() - start


def _flatten(values):
    if isinstance(values, (list, tuple, np.ndarray)):
        for v in values:
            yield from _flatten(v)
    else:
        yield float(values)


def mean_metrics(metrics):
    return {k: float(np.mean(list(_flatten(v)))) for k, v in metrics.items()}


def rollout_stats(batch, structures):
    """Per-trajectory values that we summarize for logging."""
    tokens = sum(batch.batch[f"{r}_num_gen_tokens"] for r in ROLES)
    return {
        "acc": batch.batch["reward"].tolist(),
        "num_turns": batch.batch["num_turns"].tolist(),
        "gen_tokens": tokens.tolist(),
        "finish": [r or "ok" for r in batch.non_tensor_batch["finish_reason"]],
        "structure": list(structures),
    }


def summarize(stats, prefix):
    n = max(len(stats["acc"]), 1)
    m = {f"{prefix}/{k}": float(np.mean(stats[k])) for k in ("acc", "num_turns", "gen_tokens")}
    m.update({f"{prefix}/finish_{k}": v / n for k, v in Counter(stats["finish"]).items()})
    letters = Counter("".join(s for s in stats["structure"] if s))
    total = max(sum(letters.values()), 1)
    m.update({f"{prefix}/intent_{k}": letters[k] / total for k in "ICEBVF"})  # share of high-level turns
    return m


class Trainer:
    def __init__(self, config):
        self.config = config
        self.algo = config.algorithm
        self.rollout_cfg = config.worker.rollout
        self.out_dir = Path(config.trainer.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.reward_fn = MathReward(config.reward.num_workers, config.reward.timeout)
        self.replay = IntentReplay(self.rollout_cfg.max_num_turns, seed=config.data.seed)
        self.step = 0

        assert self.algo.objective in ("flow", "grpo"), f"unknown objective {self.algo.objective}"
        assert self.algo.use_intents or self.algo.objective == "grpo", "the flow objective needs intent tags"
        n_gpus = config.trainer.n_gpus_per_node
        trajectories = config.data.train_batch_size * self.rollout_cfg.n
        assert trajectories % n_gpus == 0, "train_batch_size * n must be divisible by the number of GPUs"
        assert config.data.train_batch_size % config.worker.actor.ppo_mini_batch_size == 0

        self.train_data = MathDataset(config.data.train_files, config.data.train_max_samples)
        self.train_loader = DataLoader(
            self.train_data,
            batch_size=config.data.train_batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=collate_fn,
            generator=torch.Generator().manual_seed(config.data.seed),
        )
        self.val_data = MathDataset(config.data.val_files, config.data.val_max_samples)
        self.val_loader = DataLoader(
            self.val_data,
            batch_size=config.data.val_batch_size or len(self.val_data),
            shuffle=False,
            collate_fn=collate_fn,
        )
        self.wandb = None
        if config.trainer.use_wandb:
            import wandb

            self.wandb = wandb.init(project=config.trainer.project_name, name=config.trainer.experiment_name,
                                    config=OmegaConf.to_container(config, resolve=True))

    def init_workers(self):
        pool = RayResourcePool(process_on_nodes=[self.config.trainer.n_gpus_per_node], use_gpu=True,
                               max_colocate_count=1, name_prefix="pool")
        classes = {}
        if self.algo.objective == "flow" and not self.config.trainer.val_only:  # only the flow loss needs the reference
            classes["ref"] = RayClassWithInitArgs(ray.remote(ActorRolloutRefWorker), config=self.config.worker,
                                                  role="ref")
        classes["actor_rollout"] = RayClassWithInitArgs(ray.remote(ActorRolloutRefWorker),
                                                        config=self.config.worker, role="actor_rollout")
        group = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=create_colocated_worker_cls(class_dict=classes))
        workers = group.spawn(prefix_set=classes.keys())
        self.ref_wg = workers.get("ref")
        if self.ref_wg is not None:
            self.ref_wg.init_model()
        self.actor_wg = workers["actor_rollout"]
        self.actor_wg.init_model()  # last, so vLLM sees how much memory is left

    # ------------------------------------------------------------------ rollouts
    def make_batch(self, data, validate=False):
        n = self.rollout_cfg.val_kwargs.n if validate else self.rollout_cfg.n
        questions = data["question"]
        batch = DataProto.from_single_dict({**data, "index": torch.arange(len(questions))})
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in questions], dtype=object)
        schedules = []
        for q in questions:  # evaluation never uses replay
            schedules += [""] * n if validate else self.replay.schedules(q, n, self.algo.replay_fraction)
        batch = batch.repeat(repeat_times=n, interleave=True)
        batch.non_tensor_batch["schedule"] = np.array(schedules, dtype=object)
        return batch

    def generate(self, batch, validate=False):
        gen = batch.select(batch_keys=["index"], non_tensor_batch_keys=["question", "schedule"])
        gen.meta_info = {"validate": validate}
        gen, pad = pad_dataproto_to_divisor(gen, self.actor_wg.world_size)
        out = unpad_dataproto(self.actor_wg.generate_sequences(gen), pad_size=pad)
        return batch.union(out)

    def score(self, batch):
        scores, failed = self.reward_fn(batch)
        batch.batch["reward"] = scores["reward"]  # 1 = correct answer and a well-formed trajectory
        batch.batch["trajectory_ok"] = torch.tensor(batch.non_tensor_batch["trajectory_ok"].tolist())
        return failed

    def structures(self, batch):
        return [
            structure_from_history(h, self.rollout_cfg.max_num_turns) if ok else None
            for h, ok in zip(batch.non_tensor_batch["history"], batch.non_tensor_batch["trajectory_ok"], strict=True)
        ]

    def update_replay(self, batch, structures, metrics):
        added = 0
        for q, s, r in zip(batch.non_tensor_batch["question"], structures, batch.batch["reward"].tolist(),
                           strict=True):
            added += self.replay.observe(q, s, int(r))
        guided = np.array([bool(s) for s in batch.non_tensor_batch["schedule"]])
        acc = batch.batch["reward"].numpy()
        metrics["replay/guided_fraction"] = guided.mean()
        metrics["replay/new_structures"] = added
        metrics["replay/stored_structures"] = self.replay.num_structures()
        metrics["replay/stored_questions"] = len(self.replay.buffer)
        if guided.any():
            metrics["replay/acc_guided"] = acc[guided].mean()
        metrics["replay/acc_free"] = acc[~guided].mean()

    # ------------------------------------------------------------------ log-probs and update
    def balance(self, batch):
        """Reorder so that every GPU gets about the same number of tokens."""
        lengths = sum(batch.batch[f"{r}_attention_mask"].sum(-1) for r in ROLES).tolist()
        parts = get_seqlen_balanced_partitions(lengths, k_partitions=self.actor_wg.world_size, equal_size=True)
        batch.reorder(torch.tensor([i for p in parts for i in p]))

    def compute_log_probs(self, batch):
        T = int(batch.batch["num_turns"].max().clamp(min=1))
        for role in ROLES:
            rows = DataProto.from_dict(tensors={k: batch.batch[f"{role}_{k}"] for k in ROW_KEYS})
            batch.batch[f"{role}_old_log_prob"] = self.actor_wg.compute_log_prob(rows).batch["log_prob"]
            if self.ref_wg is None:
                continue
            if role == ROLES[0]:  # high-level row: also collect the flow-head inputs
                rows.batch["step_ids"] = batch.batch[f"{role}_step_ids"]
                rows.batch["action_end_mask"] = batch.batch[f"{role}_action_end_mask"]
                rows.meta_info["max_turns"] = T
                out = self.ref_wg.compute_ref_log_prob_with_states(rows)
                for key in ("root_state", "post_intent_states", "post_intent_found"):
                    batch.batch[key] = out.batch[key]
            else:
                out = self.ref_wg.compute_ref_log_prob(rows)
            batch.batch[f"{role}_ref_log_prob"] = out.batch["log_prob"]

    def train_step(self, data):
        metrics, timings = {}, {}
        with timer("step", timings):
            batch = self.make_batch(data)
            with timer("gen", timings):
                batch = self.generate(batch)
            with timer("reward", timings):
                metrics["train/verify_failures"] = self.score(batch)
            structures = self.structures(batch)
            self.update_replay(batch, structures, metrics)
            if self.algo.objective == "grpo":
                batch.batch["advantage"] = grpo_advantages(batch.batch["reward"], batch.non_tensor_batch["uid"])
            metrics.update(summarize(rollout_stats(batch, structures), "train"))
            self.balance(batch)
            with timer("log_prob", timings):
                self.compute_log_probs(batch)
            with timer("update", timings):
                out = self.actor_wg.update_actor(
                    DataProto(batch=batch.batch, meta_info={"temperature": self.rollout_cfg.temperature})
                )
        metrics.update(mean_metrics(out.meta_info["metrics"]))
        metrics.update(timings)
        return metrics

    # ------------------------------------------------------------------ evaluation
    def validate(self):
        n = self.rollout_cfg.val_kwargs.n
        avg, best = defaultdict(list), defaultdict(list)
        stats, records = defaultdict(list), []
        for data in self.val_loader:
            batch = self.generate(self.make_batch(data, validate=True), validate=True)
            self.score(batch)
            structures = self.structures(batch)
            rewards = batch.batch["reward"].reshape(-1, n)
            for subset, r in zip(batch.non_tensor_batch["subset"][::n], rewards, strict=True):
                avg[subset].append(r.mean().item())  # avg@n: mean accuracy of the n samples
                best[subset].append(r.max().item())  # pass@n: solved by at least one sample
            for k, v in rollout_stats(batch, structures).items():
                stats[k] += v
            for i in range(len(batch)):
                records.append({
                    "question": batch.non_tensor_batch["question"][i],
                    "ground_truth": str(batch.non_tensor_batch["reward_model"][i]["ground_truth"]),
                    "subset": batch.non_tensor_batch["subset"][i],
                    "reward": float(batch.batch["reward"][i]),
                    "structure": structures[i],
                    "finish_reason": batch.non_tensor_batch["finish_reason"][i],
                    "history": [{"role": m["role"], "content": m["content"]} for m in batch.non_tensor_batch["history"][i]],
                })
        metrics = summarize(stats, "val")
        for subset in avg:
            metrics[f"val/avg@{n}/{subset}"] = float(np.mean(avg[subset]))
            metrics[f"val/pass@{n}/{subset}"] = float(np.mean(best[subset]))
        if self.config.trainer.save_val_generations:
            path = self.out_dir / "val_generations" / f"step_{self.step}.jsonl"
            path.parent.mkdir(exist_ok=True)
            with path.open("w") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return metrics

    # ------------------------------------------------------------------ logging / checkpoints
    def log(self, metrics):
        metrics = {k: float(v) for k, v in metrics.items()}
        with (self.out_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": self.step, **metrics}) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=self.step)
        keys = ["train/acc", "train/num_turns", "loss/flow", "loss/grpo", "optim/grad_norm", "time/step"]
        keys += [k for k in metrics if k.startswith("val/avg@")]
        print(f"[step {self.step}] " + "  ".join(f"{k}={metrics[k]:.4g}" for k in keys if k in metrics), flush=True)

    def save(self):
        folder = self.out_dir / f"global_step_{self.step}"
        # HF weights only (no optimizer state) -> folder/actor/huggingface, loadable by vLLM / transformers
        self.actor_wg.save_checkpoint(str(folder / "actor"), self.step)
        buffer = {q: dict(stats) for q, stats in self.replay.buffer.items()}
        (folder / "replay_buffer.json").write_text(json.dumps(buffer, ensure_ascii=False))
        # TODO: resuming from a checkpoint is not implemented (optimizer / dataloader / buffer state)

    def fit(self):
        cfg = self.config.trainer
        if cfg.val_only or cfg.val_before_train:
            self.log(self.validate())
        if cfg.val_only:
            return
        total = cfg.total_training_steps
        while self.step < total:
            for data in self.train_loader:
                self.step += 1
                metrics = self.train_step(data)
                last = self.step >= total
                if cfg.test_freq > 0 and (last or self.step % cfg.test_freq == 0):
                    metrics.update(self.validate())
                if cfg.save_freq > 0 and (last or self.step % cfg.save_freq == 0):
                    self.save()
                self.log(metrics)
                if last:
                    break
