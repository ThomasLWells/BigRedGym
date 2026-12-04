# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.16"]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import uuid
    from pathlib import Path
    from tempfile import mkdtemp

    import marimo as mo

    return Path, json, mkdtemp, mo, os, shutil, subprocess, uuid


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Go2 handstand robustness sweep

    Select a GPU runtime. Run Setup, then Train, then Package. Each profile
    trains a separate policy for each seed, in sequence on one GPU. Start with
    one iteration and one seed to check setup before running the full sweep.
    """)
    return


@app.cell
def _():
    REPO_URL = "https://github.com/JonathanDistler/BigRedGym.git"
    BRANCH = "dev-rom-molab-robustness"
    # Optional exact commit from the selected branch for repeatable comparisons.
    COMMIT = ""
    return BRANCH, COMMIT, REPO_URL


@app.cell
def _():
    PROFILES = ("baseline", "combined")
    # Available ablations: "pd", "friction", "orientation".
    SEEDS = (42,)
    ITERATIONS = 1  # set to 5000 for a full run
    NUM_ENVS = None  # use the task default to preserve its rollout length
    CONTROL_FREQUENCY = 42  # 42 or 100 Hz
    USE_WANDB = True
    WANDB_ENTITY = ""  # optional team override
    WANDB_PROJECT = "bigredgym-go2stand"
    return (
        CONTROL_FREQUENCY, ITERATIONS, NUM_ENVS, PROFILES, SEEDS,
        USE_WANDB, WANDB_ENTITY, WANDB_PROJECT,
    )


@app.cell
def _(mo):
    setup_button = mo.ui.run_button(label="Set up GPU environment")
    setup_button
    return (setup_button,)


@app.cell
def _(BRANCH, COMMIT, Path, REPO_URL, mkdtemp, mo, os, setup_button, shutil, subprocess):
    mo.stop(not setup_button.value)
    _work = Path(os.environ.get("QGYM_WORKDIR", Path.home() / "qgym"))
    _work.mkdir(parents=True, exist_ok=True)
    _cache = _work / "warp_cache"
    _cache.mkdir(exist_ok=True)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTHON", "UV_"))
        and key not in {"VIRTUAL_ENV", "CONDA_PREFIX", "WANDB_API_KEY"}
    }
    env["PATH"] = f"{Path.home() / '.local/bin'}{os.pathsep}{env['PATH']}"
    env["UV_PYTHON"] = "3.11"
    env["WARP_CACHE_PATH"] = str(_cache)
    env["MPLBACKEND"] = "Agg"

    # Use a fresh clone for each setup, so an old runtime cannot use stale code.
    repo = Path(mkdtemp(prefix="go2stand-", dir=_work))

    def run_setup(args):
        return subprocess.run(
            args, cwd=repo, env=env, check=True, text=True, capture_output=True
        ).stdout.strip()

    try:
        if shutil.which("uv", path=env["PATH"]) is None:
            installer = run_setup(["curl", "-fsSL", "https://astral.sh/uv/install.sh"])
            subprocess.run(["sh"], input=installer, env=env, text=True, check=True)
        run_setup(["git", "clone", "--single-branch", "--branch", BRANCH, REPO_URL, "."])
        if COMMIT:
            run_setup(["git", "checkout", "--detach", COMMIT])
        commit = run_setup(["git", "rev-parse", "HEAD"])
        run_setup(["uv", "sync", "--frozen", "--extra", "gpu", "--no-dev"])
        print(run_setup([
            "uv", "run", "--no-sync", "python", "-c",
            "import torch, mujoco_warp; "
            "print(torch.cuda.get_device_name(0))",
        ]))
    except subprocess.CalledProcessError as error:
        print(error.stdout or "", error.stderr or "")
        raise
    print(f"Checked out {commit}")
    return commit, env, repo


@app.cell
def _(mo):
    train_button = mo.ui.run_button(label="Train selected profiles")
    train_button
    return (train_button,)


@app.cell
def _(
    BRANCH, CONTROL_FREQUENCY, ITERATIONS, NUM_ENVS, PROFILES, REPO_URL, SEEDS,
    USE_WANDB, WANDB_ENTITY, WANDB_PROJECT, commit, env, json, mo,
    os, repo, subprocess, train_button, uuid,
):
    mo.stop(not train_button.value)
    if not PROFILES or len(set(PROFILES)) != len(PROFILES):
        raise ValueError("Choose one or more distinct profiles")
    if not SEEDS or len(set(SEEDS)) != len(SEEDS):
        raise ValueError("Choose one or more distinct seeds")
    if ITERATIONS < 1 or (NUM_ENVS is not None and NUM_ENVS < 1):
        raise ValueError("Iterations and any environment override must be positive")

    if CONTROL_FREQUENCY not in (42, 100):
        raise ValueError("Control frequency must be 42 or 100 Hz")

    _train_env = {**env}
    _wandb_args = ["--disable_wandb"]
    _wandb_target = None
    if USE_WANDB:
        if not os.environ.get("WANDB_API_KEY"):
            print(
                "Saving metrics locally. Add WANDB_API_KEY in MoLab Secrets "
                "to sync to W&B."
            )
        else:
            _train_env["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
            _project = WANDB_PROJECT.strip()
            if not _project:
                raise ValueError("Set WANDB_PROJECT or turn off USE_WANDB")
            _entity = WANDB_ENTITY.strip() or os.environ.get("WANDB_ENTITY", "").strip()
            if not _entity:
                try:
                    _lookup = subprocess.run(
                        [
                            "uv", "run", "--no-sync", "python", "-c",
                            "import wandb; print(wandb.Api(timeout=15).default_entity or '')",
                        ],
                        cwd=repo, env=_train_env, check=True, text=True,
                        capture_output=True, timeout=30,
                    )
                    _entity = _lookup.stdout.strip()
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    raise RuntimeError(
                        "Could not resolve the W&B account. Check WANDB_API_KEY "
                        "or set WANDB_ENTITY explicitly."
                    ) from None
            if not _entity:
                raise RuntimeError("Set WANDB_ENTITY to your W&B account or team")
            _wandb_args = ["--wandb_entity", _entity, "--wandb_project", _project]
            _wandb_target = {"entity": _entity, "project": _project}
            print(f"W&B project: {_entity}/{_project}", flush=True)

    _experiment = f"go2stand_sweep_{uuid.uuid4().hex[:12]}"
    _sweep = repo / "logs" / _experiment
    _sweep.mkdir(parents=True)
    (_sweep / "sweep.json").write_text(
        json.dumps({
            "repo": REPO_URL,
            "branch": BRANCH,
            "commit": commit,
            "profiles": PROFILES,
            "seeds": SEEDS,
            "max_iterations": ITERATIONS,
            "control_frequency_hz": CONTROL_FREQUENCY,
            "num_envs_override": NUM_ENVS,
            "wandb": _wandb_target,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Runs will be saved under {_sweep}", flush=True)
    for _profile in PROFILES:
        for _seed in SEEDS:
            _cmd = [
                "uv", "run", "--no-sync", "python", "-u", "-m", "scripts.train",
                "--task", "go2stand", "--backend", "mujoco", "--device", "cuda:0",
                "--headless", "--stand-profile", _profile,
                "--control-frequency", str(CONTROL_FREQUENCY),
                "--seed", str(_seed), "--max_iterations", str(ITERATIONS),
                "--experiment_name", _experiment, "--run_name", f"{_profile}_s{_seed}",
                *_wandb_args,
            ]
            if NUM_ENVS is not None:
                _cmd.extend(["--num_envs", str(NUM_ENVS)])
            print(f"Training {_profile}, seed {_seed}", flush=True)
            with subprocess.Popen(
                _cmd, cwd=repo, env=_train_env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
            ) as _process:
                try:
                    for _line in _process.stdout:
                        print(_line, end="", flush=True)
                except KeyboardInterrupt:
                    _process.terminate()
                    raise
                if _process.wait():
                    raise subprocess.CalledProcessError(_process.returncode, _cmd)
    return


@app.cell
def _(repo):
    # Optional exact run directory name to limit the search to one run.
    _run_name = ""
    _logs = repo / "logs"
    _checkpoints = (
        path for path in _logs.glob("*/*/model_*.pt")
        if path.stem.removeprefix("model_").isdigit()
        and (not _run_name or path.parent.name == _run_name)
    )
    _latest = max(
        _checkpoints,
        key=lambda path: (path.stat().st_mtime_ns, int(path.stem.split("_")[-1])),
        default=None,
    )
    if _latest is None:
        print(f"No completed checkpoint found under {_logs.resolve()}")
    else:
        print(f"Latest checkpoint: {_latest.resolve()}")
        print(f"Run directory: {_latest.parent.resolve()}")
    return


@app.cell
def _(mo):
    package_button = mo.ui.run_button(label="Package latest sweep")
    package_button
    return (package_button,)


@app.cell
def _(mo, package_button, repo, shutil):
    mo.stop(not package_button.value)
    _sweeps = sorted(
        (repo / "logs").glob("go2stand_sweep_*"),
        key=lambda directory: directory.stat().st_mtime,
    )
    mo.stop(not _sweeps, mo.md("Start a training sweep first."))
    _latest = _sweeps[-1]
    _archive = repo / _latest.name
    shutil.make_archive(str(_archive), "zip", _latest.parent, _latest.name)
    _zip = _archive.with_suffix(".zip")
    mo.download(data=_zip.read_bytes, filename=_zip.name, label="Download sweep")
    return


if __name__ == "__main__":
    app.run()
