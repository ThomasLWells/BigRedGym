# Go2 handstand robustness training

1. [Open the notebook in MoLab](https://molab.marimo.io/github/JonathanDistler/BigRedGym/blob/dev-rom-molab-robustness/notebooks/molab_go2stand_robustness.py), start a session, and select a GPU in the notebook specs menu.
2. Run the settings cell, then click **Set up GPU environment**. Setup clones the fork and prints the exact Git commit. Set `COMMIT` in the settings cell to reproduce a previous sweep.
3. Click **Train selected profiles**. The notebook defaults to one iteration each for `baseline` and `combined` using seed 42 and a 42 Hz policy rate. Set `CONTROL_FREQUENCY = 100` for the original rate. After the smoke test, set `ITERATIONS = 5000` and use the same seeds for each profile, for example `(42, 43, 44)`. Each profile and seed trains a fresh policy in sequence on one GPU.
4. Click **Package latest sweep**, then download the ZIP. It contains checkpoints, the sweep commit and settings in `sweep.json`, the effective training distributions in each run's `stand_profile.json`, and completed review records in `curriculum_reviews.jsonl`.

## Distributions

| Profile | P gain multiplier | D gain multiplier | Contact friction | Reset lean |
|---|---|---|---|---|
| `baseline` | U(0.90, 1.10) | U(0.90, 1.10) | U(0.80, 1.00) | Uniform within the current stage cap |
| `pd` | U(0.80, 1.20) | U(0.75, 1.25) | Baseline | Baseline |
| `friction` | Baseline | Baseline | U(0.65, 1.05) | Baseline |
| `orientation` | Baseline | Baseline | Baseline | More samples near the lean cap |
| `combined` | U(0.80, 1.20) | U(0.75, 1.25) | U(0.65, 1.05) | More samples near the lean cap |

P and D are sampled independently per joint and environment at episode reset. Friction is sampled at startup and held fixed for each environment. The orientation profile transforms a uniform signed draw `u` in [-1, 1] to `sign(u) * abs(u)**0.65` before applying the stage cap. The pendulum recomputes angular velocity from the admissible band at that lean and maps both to a consistent root state. This profile varies sagittal lean within the existing curriculum manifold. These ranges are experimental and should be calibrated to the robot and surfaces used for evaluation.

## Local training

From the fork's proposal branch:

```bash
uv sync --frozen --extra gpu
uv run --frozen --extra gpu python -m scripts.train --task go2stand \
  --stand-profile combined --control-frequency 42 --device cuda:0 --headless --disable_wandb \
  --seed 42 --max_iterations 5000 --run_name combined_s42
```

For a CPU smoke test, use `uv sync --frozen`, omit `--extra gpu` from the run command and use `--device cpu --num_envs 16 --batch_size 64 --max_iterations 1`. The profile flag is for fresh runs. Runtime overrides are recorded in `stand_profile.json`. The existing `--original_cfg` loader restores the saved source configs, so it does not replay a profile's runtime overrides.

## W&B

Add `WANDB_API_KEY` in the MoLab sidebar's **Secrets** panel before training.
W&B sync is enabled by default when that secret is present.
The notebook uses your account's default entity and the project
`bigredgym-go2stand`. Set `WANDB_ENTITY` to a team name or change
`WANDB_PROJECT` to use another project. Without a key, training saves metrics
locally. Set `USE_WANDB = False` to explicitly opt out. The `stand/` review
scalars in W&B show the last completed review. Its stage and control step
identify the measurement, and the local JSONL preserves every review.

## Controller rate

At 42 Hz, the policy updates its joint targets every 23.8 ms. MuJoCo runs
three 126 Hz physics and PD substeps per target. The 10-second training horizon
and the review's minimum elapsed time are preserved to within one control step.
The notebook records the rate in `sweep.json`. The trainer records the policy
and physics timing in `control_timing.json` when the flag is supplied and in
`stand_profile.json` for profiled runs.

Use `--control-frequency 42` with `scripts.play` to match a 42 Hz checkpoint.
The flag configures training and simulation playback. Set the policy update
rate separately in the hardware deployment stack when testing on the Go2.

## What to test next

- Compare checkpoints on the same held-out reset states and physical settings. Report hold rate, tail tilt, CoM height, and foot drift per condition alongside the pooled result. Curriculum promotion is a training signal and profiles can reach different stages.
- Measure actuator lag, torque saturation, and tracking error on the Go2. Use those measurements to set ranges for action delay, actuator strength, and damping in a second experiment.
- Measure IMU and encoder bias and noise. Add them to the policy observation path and check that the actor still works with the same signals available at deployment.
- Add cross-axis starts only after validating contact placement and velocities for those starts. Then test surface compliance and small external disturbances independently before combining them.
