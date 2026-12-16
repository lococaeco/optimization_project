"""Ray worker that holds the FSDP policy, the vLLM rollout engine, or the frozen reference model.

Trimmed version of the veRL/ReMA FSDP worker: no sequence parallelism, no LoRA,
no parameter offloading of the actor.
"""

import logging
import os
import warnings

import torch
import torch.distributed
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.distributed.device_mesh import init_device_mesh

from verl import DataProto
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_tokenizer
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.fsdp_utils import get_fsdp_wrap_policy, get_init_weight_context_manager, init_fn

from .actor import Actor
from .objectives import FlowHead

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ActorRolloutRefWorker(Worker):
    def __init__(self, config: DictConfig, role: str):
        super().__init__()
        self.config = config
        torch.manual_seed(int(config.seed))
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group()
        world = torch.distributed.get_world_size()
        self.device_mesh = init_device_mesh("cuda", mesh_shape=(world,), mesh_dim_names=["fsdp"])
        self.role = role
        self._is_actor = role == "actor_rollout"
        self._is_ref = role == "ref"
        if self._is_actor:
            # mini-batch is given in problems (veRL/ReMA convention) -> trajectories per GPU
            with open_dict(self.config.actor):
                self.config.actor.ppo_mini_batch_size = config.actor.ppo_mini_batch_size * config.rollout.n // world
            assert self.config.actor.ppo_mini_batch_size > 0, "ppo_mini_batch_size too small for this many GPUs"

    # ------------------------------------------------------------------ model building
    def _build_model(self, model_path, role, optim_config=None):
        from torch import optim
        from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForCausalLM

        from verl.utils.model import get_generation_config, update_model_config

        self.tokenizer = hf_tokenizer(model_path)
        model_config = AutoConfig.from_pretrained(model_path)
        self.generation_config = get_generation_config(model_path)
        update_model_config(
            model_config,
            override_config_kwargs={
                "bos_token_id": self.tokenizer.bos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
            },
        )
        init_context = get_init_weight_context_manager(use_meta_tensor=not model_config.tie_word_embeddings,
                                                       mesh=self.device_mesh)
        dtype = torch.float32 if role == "actor" else torch.bfloat16
        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype, config=model_config, attn_implementation="flash_attention_2"
            )
            model.to(dtype)
            # .to(bf16) also rounds the RoPE frequencies (a buffer) to bf16, so the reference would
            # score long conversations slightly differently from the actor and vLLM. Keep them fp32.
            for module in model.modules():
                if hasattr(module, "original_inv_freq"):
                    module.inv_freq = module.original_inv_freq.float()
            if role == "actor" and self.config.model.enable_gradient_checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        ignored = None
        if role == "actor":
            # The flow head is called `proj_z` (log-Z projection, FlowRL naming) so that veRL's
            # weight sync to vLLM and the HF checkpoint export skip it.
            model.proj_z = FlowHead(model_config.hidden_size).to(device=torch.cuda.current_device(),
                                                                 dtype=torch.float32)
            for p in model.proj_z.parameters():
                torch.distributed.broadcast(p.data, src=0)
            ignored = [model.proj_z]
        torch.distributed.barrier()

        fsdp_cfg = self.config.actor.fsdp_config if role == "actor" else self.config.ref.fsdp_config
        module = FSDP(
            model,
            cpu_offload=CPUOffload(offload_params=True) if fsdp_cfg.get("param_offload", False) else None,
            ignored_modules=ignored,
            param_init_fn=init_fn,
            use_orig_params=False,
            auto_wrap_policy=get_fsdp_wrap_policy(module=model, config=fsdp_cfg.get("wrap_policy", None)),
            device_id=torch.cuda.current_device(),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                           buffer_dtype=torch.float32),
            sync_module_states=True,
            device_mesh=self.device_mesh,
            forward_prefetch=False,
        )
        optimizer = None
        if optim_config is not None:
            head_ids = {id(p) for p in model.proj_z.parameters()}
            groups = [
                {"params": [p for p in module.parameters() if id(p) not in head_ids]},
                # the flow head is tiny and starts from scratch -> much larger learning rate
                {"params": list(model.proj_z.parameters()), "lr": optim_config.flow_head_lr, "weight_decay": 0.0},
            ]
            optimizer = optim.AdamW(groups, lr=optim_config.lr, betas=tuple(optim_config.betas),
                                    weight_decay=optim_config.weight_decay)
        return module, optimizer, model_config

    def _build_rollout(self):
        from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

        from .rollout import vLLMRollout

        tp = self.config.rollout.tensor_model_parallel_size
        mesh = init_device_mesh("cuda", mesh_shape=(self.world_size // tp, tp), mesh_dim_names=["dp", "infer_tp"])
        rollout = vLLMRollout(self.config.model.path, self.config.rollout, self.tokenizer, self.model_config)
        manager = FSDPVLLMShardingManager(
            module=self.actor_module,
            inference_engine=rollout.inference_engine,
            model_config=self.model_config,
            full_params=self.world_size == 1,
            device_mesh=mesh,
            offload_param=False,
        )
        return rollout, manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        if self._is_actor:
            self.actor_module, optimizer, self.model_config = self._build_model(
                self.config.model.path, "actor", self.config.actor.optim
            )
            OmegaConf.set_struct(self.config.actor, True)
            self.actor = Actor(self.config.actor, self.actor_module, optimizer)
            self.rollout, self.sharding_manager = self._build_rollout()
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module,
                optimizer=optimizer,
                lr_scheduler=None,
                processing_class=self.tokenizer,
                checkpoint_config={"save_contents": list(self.config.actor.checkpoint_contents),
                                   "load_contents": list(self.config.actor.checkpoint_contents)},
            )
        if self._is_ref:
            ref_module, _, _ = self._build_model(self.config.ref_model_path, "ref")
            self.ref = Actor(self.config.ref, ref_module)

    # ------------------------------------------------------------------ calls from the trainer
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        prompts = prompts.to(torch.cuda.current_device())
        with self.sharding_manager:  # copies the current FSDP weights into vLLM
            prompts = self.sharding_manager.preprocess_data(prompts)
            output = self.rollout.multi_turn_generate_sequences(
                prompts, self.tokenizer, self.config.rollout.max_num_turns
            )
            output = self.sharding_manager.postprocess_data(output)
        return output.to("cpu")

    def _inference_meta(self, data):
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["temperature"] = self.config.rollout.temperature
        return data

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        data = self._inference_meta(data.to(torch.cuda.current_device()))
        logp = self.actor.compute_log_prob(data)
        if self.world_size > 1:
            self.actor_module._handle.reshard(True)
        return DataProto.from_dict(tensors={"log_prob": logp}).to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        data = self._inference_meta(data.to(torch.cuda.current_device()))
        logp = self.ref.compute_log_prob(data)
        if self.world_size > 1:
            self.ref.module._handle.reshard(True)
        return DataProto.from_dict(tensors={"log_prob": logp}).to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob_with_states(self, data: DataProto):
        data = self._inference_meta(data.to(torch.cuda.current_device()))
        logp, root, post, found = self.ref.compute_log_prob_with_states(data)
        if self.world_size > 1:
            self.ref.module._handle.reshard(True)
        tensors = {"log_prob": logp, "root_state": root, "post_intent_states": post, "post_intent_found": found}
        return DataProto.from_dict(tensors=tensors).to("cpu")

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        data = data.to(torch.cuda.current_device())
        metrics = self.actor.update_policy(data)
        metrics["perf/max_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        return DataProto(meta_info={"metrics": metrics})

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, global_step=0):
        self.checkpoint_manager.save_checkpoint(local_path=local_path, global_step=global_step)
        torch.distributed.barrier()
