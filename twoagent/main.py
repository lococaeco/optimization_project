"""Entry point:  python -m twoagent.main [hydra overrides]   (see scripts/ for examples)."""

import os
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

REPO_ROOT = str(Path(__file__).resolve().parents[1])


@hydra.main(config_path="config", config_name="train", version_base=None)
def main(config):
    OmegaConf.resolve(config)
    print(OmegaConf.to_yaml(config), flush=True)

    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    from .trainer import Trainer

    if not ray.is_initialized():
        runtime_env = get_ppo_ray_runtime_env()
        runtime_env["env_vars"]["PYTHONPATH"] = os.pathsep.join(
            p for p in (REPO_ROOT, os.environ.get("PYTHONPATH")) if p
        )
        # address="local": always start our own Ray instance (do not join a cluster another user started)
        ray.init(address="local", runtime_env=runtime_env, num_cpus=config.trainer.ray_num_cpus,
                 include_dashboard=False)
    trainer = Trainer(config)
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
