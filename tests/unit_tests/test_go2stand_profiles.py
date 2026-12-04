import pytest

from gym.envs.go2.go2stand_config import Go2StandCfg, Go2StandRunnerCfg
from gym.utils.go2stand_profiles import (
    apply_stand_profile,
    configure_stand_control_frequency,
)
from gym.utils.task_registry import task_registry


@pytest.mark.parametrize(
    ("profile", "pd", "friction", "orientation"),
    [
        ("baseline", False, False, False),
        ("pd", True, False, False),
        ("friction", False, True, False),
        ("orientation", False, False, True),
        ("combined", True, True, True),
    ],
)
def test_stand_profile_changes_only_selected_distributions(
    profile, pd, friction, orientation
):
    cfg = Go2StandCfg()
    metadata = apply_stand_profile(cfg, profile)
    randomization = cfg.domain_randomization
    assert tuple(randomization.episode.scale_ranges["p_gains"]) == (
        (0.8, 1.2) if pd else (0.9, 1.1)
    )
    assert tuple(randomization.episode.scale_ranges["d_gains"]) == (
        (0.75, 1.25) if pd else (0.9, 1.1)
    )
    assert tuple(randomization.startup.contact_friction_range) == (
        (0.65, 1.05) if friction else (0.8, 1.0)
    )
    assert cfg.curriculum.reset_lean_power == (0.65 if orientation else 1.0)
    assert metadata["profile"] == profile
    fresh = Go2StandCfg().domain_randomization.episode.scale_ranges["p_gains"]
    assert tuple(fresh) == (0.9, 1.1)


@pytest.mark.parametrize(
    ("frequency", "physics_frequency", "substeps"),
    [(42, 126, 3), (100, 100, 1)],
)
def test_go2stand_control_frequency(frequency, physics_frequency, substeps):
    cfg = Go2StandCfg()
    train_cfg = Go2StandRunnerCfg()
    baseline = Go2StandCfg.curriculum.min_review_steps
    configure_stand_control_frequency("go2stand", cfg, train_cfg, frequency)
    task_registry.convert_frequencies_to_params(cfg, train_cfg)

    assert train_cfg.actor.frequency == frequency
    assert cfg.control.ctrl_dt == pytest.approx(1 / frequency)
    assert cfg.control.decimation == substeps
    assert cfg.sim_dt == pytest.approx(1 / physics_frequency)
    assert cfg.env.episode_length_s / cfg.control.ctrl_dt == pytest.approx(
        10 * frequency
    )
    # Left alone, not rescaled: it counts GRADIENT STEPS, which the control
    # rate does not change.
    assert cfg.curriculum.min_review_steps == baseline


@pytest.mark.parametrize("frequency", [42, 100])
def test_review_cadence_does_not_depend_on_the_control_frequency(frequency):
    """The property min_review_steps = 2000 exists for.

    A window waits for every env to finish an episode begun after it opened,
    which bounds at two horizons -- and two horizons is 2 * episode_length_s *
    ctrl_frequency, so it SHRINKS as the control rate drops while the gradient
    work per iteration does not. Unfloored, 42 Hz promotes every 105
    iterations against 100 Hz's 250, giving a harder task 2.4x less training
    per stage and putting the two runs at different stages at any matched
    iteration. The floor makes the cadence frequency-independent.
    """
    cfg = Go2StandCfg()
    train_cfg = Go2StandRunnerCfg()
    configure_stand_control_frequency("go2stand", cfg, train_cfg, frequency)
    task_registry.convert_frequencies_to_params(cfg, train_cfg)

    steps_per_iteration = train_cfg.algorithm.rollout_size // cfg.env.num_envs
    horizon = round(cfg.env.episode_length_s / cfg.control.ctrl_dt)
    window = max(2 * horizon, cfg.curriculum.min_review_steps)

    assert window / steps_per_iteration == pytest.approx(250.0)
    # ...and the floor is what is doing it at the lower rate.
    if frequency < 100:
        assert 2 * horizon < cfg.curriculum.min_review_steps
