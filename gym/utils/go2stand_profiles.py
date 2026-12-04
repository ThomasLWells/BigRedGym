"""Opt-in distributions and policy timing for matched Go2 stand runs."""

import math

STAND_PROFILES = {
    "baseline": {},
    "pd": {"p_gains": (0.8, 1.2), "d_gains": (0.75, 1.25)},
    "friction": {"friction": (0.65, 1.05)},
    "orientation": {"lean_power": 0.65},
    "combined": {
        "p_gains": (0.8, 1.2),
        "d_gains": (0.75, 1.25),
        "friction": (0.65, 1.05),
        "lean_power": 0.65,
    },
}


def apply_stand_profile(cfg, name):
    overrides = STAND_PROFILES[name]
    randomization = cfg.domain_randomization
    scales = dict(randomization.episode.scale_ranges)
    for gain in ("p_gains", "d_gains"):
        if gain in overrides:
            scales[gain] = overrides[gain]
    randomization.episode.scale_ranges = scales
    if "friction" in overrides:
        randomization.startup.contact_friction_range = overrides["friction"]
    cfg.curriculum.reset_lean_power = overrides.get("lean_power", 1.0)

    return {
        "profile": name,
        "p_gains": scales["p_gains"],
        "d_gains": scales["d_gains"],
        "contact_friction": randomization.startup.contact_friction_range,
        "reset_lean_power": cfg.curriculum.reset_lean_power,
    }


def configure_stand_control_frequency(task, env_cfg, train_cfg, frequency):
    """Set the policy update rate while keeping physics at least as fast."""
    if task != "go2stand":
        raise ValueError("--control-frequency is only supported for go2stand")

    control = env_cfg.control
    previous_frequency = control.ctrl_frequency
    decimation = math.ceil(control.desired_sim_frequency / frequency)
    control.ctrl_frequency = frequency
    control.desired_sim_frequency = frequency * decimation
    train_cfg.actor.frequency = frequency

    # Keep the review's minimum elapsed time to within one control step.
    env_cfg.curriculum.min_review_steps = math.ceil(
        env_cfg.curriculum.min_review_steps * frequency / previous_frequency
    )
