"""Train a task using a supported Q2 physics backend.

Usage:
    uv run scripts/train.py --task pendulum [--device cpu] [--num_envs 256]
                            [--max_iterations 200] [--headless]

The selected backend is MuJoCo CPU/Warp or optional VSim.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from gym.utils.go2stand_profiles import (
    STAND_PROFILES,
    apply_stand_profile,
    configure_stand_control_frequency,
)
from gym.utils.helpers import randomize_episode_counters, set_seed
from gym.utils.logging_and_saving import local_code_save_helper, wandb_singleton
from gym.utils.task_registry import task_registry


def make_train_parser():
    parser = argparse.ArgumentParser(description="Train a Q2 task")
    parser.add_argument(
        "--task", type=str, required=True, help="Task name (e.g. pendulum)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="Torch device (cpu, cuda:0)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="mujoco",
        choices=["mujoco", "vsim"],
        help="Physics backend (vsim is CUDA-only; start via "
        "`uv run --env-file .env.vsim ...`)",
    )
    parser.add_argument(
        "--num_envs", type=int, default=None, help="Override num_envs from cfg"
    )
    parser.add_argument(
        "--max_iterations", type=int, default=None, help="Override max_iterations"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=None,
        help="Override checkpoint interval in learning iterations",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Override batch_size from cfg"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="Experiment folder under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Run label appended to the timestamp in the log folder and W&B name",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume optimizer and model state from an existing run.",
    )
    parser.add_argument(
        "--load_run",
        type=str,
        default=None,
        help="Run directory under logs/<experiment_name>/ (default: latest).",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=None,
        help="Checkpoint iteration to resume (default: latest).",
    )
    parser.add_argument(
        "--original_cfg",
        action="store_true",
        help="Load environment and runner configs saved with the selected run.",
    )
    parser.add_argument(
        "--stand-profile",
        choices=STAND_PROFILES,
        help="Opt-in Go2 stand randomization profile for a fresh run",
    )
    parser.add_argument(
        "--control-frequency",
        type=int,
        choices=(42, 100),
        help="Go2 stand policy update rate in Hz (default: task config)",
    )
    parser.add_argument("--headless", action="store_true", default=False)
    # wandb
    parser.add_argument("--disable_wandb", action="store_true", default=False)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    return parser


def get_train_args(argv=None):
    return make_train_parser().parse_args(argv)


def setup(args=None, env_cfg=None, train_cfg=None):
    if args is None:
        args = get_train_args()
    if (env_cfg is None) != (train_cfg is None):
        raise ValueError("env_cfg and train_cfg must be supplied together")

    # Register tasks (imports the task classes)
    import gym.envs  # noqa: F401 — triggers task registration

    if env_cfg is None:
        env_cfg, train_cfg = task_registry.get_cfgs(
            args.task,
            original_cfg=args.original_cfg,
            experiment_name=args.experiment_name,
            load_run=args.load_run,
        )
    elif args.original_cfg:
        raise ValueError("original_cfg cannot be combined with supplied configs")

    profile = getattr(args, "stand_profile", None)
    control_frequency = getattr(args, "control_frequency", None)
    if profile is not None or control_frequency is not None:
        env_cfg, train_cfg = deepcopy((env_cfg, train_cfg))

    profile_settings = None
    if profile is not None:
        if args.task != "go2stand" or args.original_cfg or args.resume:
            raise ValueError("--stand-profile requires a fresh go2stand run")
        if args.seed is not None and args.seed < 0:
            raise ValueError("--stand-profile requires a nonnegative seed")
        profile_settings = apply_stand_profile(env_cfg, profile)
    if control_frequency is not None:
        configure_stand_control_frequency(
            args.task, env_cfg, train_cfg, control_frequency
        )

    # Apply CLI overrides
    if args.num_envs is not None:
        env_cfg.env.num_envs = args.num_envs
    if args.max_iterations is not None:
        train_cfg.runner.max_iterations = args.max_iterations
    if args.save_interval is not None:
        if args.save_interval <= 0:
            raise ValueError("--save_interval must be positive")
        train_cfg.runner.save_interval = args.save_interval
    if args.batch_size is not None:
        train_cfg.algorithm.batch_size = args.batch_size
    if args.seed is not None:
        train_cfg.seed = args.seed
        env_cfg.seed = args.seed
    else:
        import random

        env_cfg.seed = random.randint(0, 10000)
        train_cfg.seed = env_cfg.seed

    if args.experiment_name is not None:
        train_cfg.runner.experiment_name = args.experiment_name
    if args.run_name is not None:
        train_cfg.runner.run_name = args.run_name
    if args.resume:
        train_cfg.runner.resume = True
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    if args.checkpoint is not None:
        train_cfg.runner.checkpoint = args.checkpoint

    train_cfg.runner.device = args.device

    # Compute sim_dt, decimation, discount rates
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)

    if profile_settings is not None or control_frequency is not None:
        timing = {
            "control_frequency_hz": env_cfg.control.ctrl_frequency,
            "physics_frequency_hz": (
                env_cfg.control.ctrl_frequency * env_cfg.control.decimation
            ),
            "physics_steps_per_action": env_cfg.control.decimation,
        }
    if control_frequency is not None:
        output = Path(train_cfg.log_dir) / "control_timing.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        print(f"Go2 stand control timing: {json.dumps(timing)}", flush=True)

    if profile_settings is not None:
        output = Path(train_cfg.log_dir) / "stand_profile.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            **profile_settings,
            **timing,
            "seed": env_cfg.seed,
            "device": args.device,
            "backend": args.backend,
            "num_envs": env_cfg.env.num_envs,
            "max_iterations": train_cfg.runner.max_iterations,
        }
        output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Go2 stand distribution: {json.dumps(metadata)}", flush=True)

    set_seed(env_cfg.seed)

    # wandb
    wandb_helper = wandb_singleton.WandbSingleton()
    wandb_helper.setup_wandb(env_cfg=env_cfg, train_cfg=train_cfg, args=args)

    # Build the environment using the selected backend.
    env = task_registry.make_env(
        args.task,
        env_cfg,
        device=args.device,
        headless=args.headless,
        backend=args.backend,
    )

    randomize_episode_counters(env)

    policy_runner = task_registry.make_alg_runner(env, train_cfg)

    local_code_save_helper.save_local_files_to_logs(
        train_cfg.log_dir,
        original_cfg_source_dir=(
            train_cfg._original_cfg_source_dir if args.original_cfg else None
        ),
    )

    return train_cfg, policy_runner


def train(train_cfg, policy_runner):
    wandb_helper = wandb_singleton.WandbSingleton()
    policy_runner.learn()
    wandb_helper.close_wandb()


if __name__ == "__main__":
    train_cfg, policy_runner = setup()
    train(train_cfg=train_cfg, policy_runner=policy_runner)
