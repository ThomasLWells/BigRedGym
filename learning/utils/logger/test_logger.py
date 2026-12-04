import json

from types import SimpleNamespace

import torch

from learning.utils import Logger
from learning.utils.logger.Logger import format_scalar


def test_logger_aggregates_finished_episodes_and_iteration_values():
    logger = Logger()
    logger.initialize(
        num_envs=3,
        episode_dt=0.1,
        total_iterations=100,
        device="cpu",
    )
    logger.register_rewards(["first", "second"])

    rewards = {
        "first": torch.tensor([5.0, 5.0, 5.0]) * 0.1,
        "second": torch.tensor([3.0, 0.0, 2.0]) * 0.1,
    }
    for step in range(10):
        logger.log_rewards(rewards)
        logger.finish_step(torch.tensor([False, step == 9, step == 9]))

    averages = logger.reward_logs.get_average_rewards()
    torch.testing.assert_close(averages["first"], torch.tensor(5.0))
    torch.testing.assert_close(averages["second"], torch.tensor(1.0))
    torch.testing.assert_close(logger.reward_logs.get_average_time(), torch.tensor(1.0))

    target = SimpleNamespace(value=3.0)
    logger.register_category("algorithm", target, ["value"])
    logger.log_all_categories()
    assert logger.iteration_logs.get_all_logs("algorithm") == {"value": 3.0}


def test_reward_histograms_cover_only_finished_episodes():
    logger = Logger()
    logger.initialize(num_envs=3, episode_dt=0.1, total_iterations=10, device="cpu")
    logger.register_rewards(["first"])

    # Nothing has finished yet, so there is no distribution to report. The
    # buffers are zero-filled at this point and would otherwise log a spike
    # at the origin for every term.
    assert logger.reward_histograms() == {}

    rewards = {"first": torch.tensor([5.0, 5.0, 5.0]) * 0.1}
    for step in range(10):
        logger.log_rewards(rewards)
        logger.finish_step(torch.tensor([False, step == 9, step == 9]))

    histograms = logger.reward_histograms()
    # One per reward term plus "time", the episode lengths.
    assert set(histograms) == {"rewards_hist/first", "rewards_hist/time"}
    # Two episodes finished, so only the first two buffer slots are sampled --
    # not the remaining 98 zeros.
    assert sum(histograms["rewards_hist/first"].histogram) == 2


def test_reward_histograms_survive_a_near_constant_term():
    """A constant reward averages to its weight in every episode, leaving the
    samples one float32 ulp apart. numpy bins in the input's own dtype, so 64
    float32 edges across one ulp collapse into duplicates and np.histogram
    raises "Too many bins for data range" -- which killed a GPU run from
    inside the logger. Exactly-equal samples never tripped this, because numpy
    widens that range by +/-0.5, which is why the original test missed it.
    """
    logger = Logger()
    logger.initialize(num_envs=2, episode_dt=0.1, total_iterations=10, device="cpu")
    logger.register_rewards(["alive"])

    logger.reward_logs.finished_episode_count = 2
    buffer = logger.reward_logs.finished_episodes["alive"]
    buffer[0] = 5.5
    buffer[1] = torch.nextafter(torch.tensor(5.5), torch.tensor(6.0))
    assert buffer[0] != buffer[1], "the samples must differ, or numpy copes anyway"

    histograms = logger.reward_histograms()
    assert sum(histograms["rewards_hist/alive"].histogram) == 2


def test_reward_histograms_skip_non_finite_terms_instead_of_raising():
    """A NaN reward is worth finding out about, but not by crashing the
    logger mid-run -- the scalar average still carries it to wandb."""
    logger = Logger()
    logger.initialize(num_envs=2, episode_dt=0.1, total_iterations=10, device="cpu")
    logger.register_rewards(["broken", "fine"])

    logger.reward_logs.finished_episode_count = 2
    logger.reward_logs.finished_episodes["broken"][0] = float("nan")
    logger.reward_logs.finished_episodes["fine"][0] = 1.0
    logger.reward_logs.finished_episodes["fine"][1] = 2.0

    histograms = logger.reward_histograms()
    assert "rewards_hist/broken" not in histograms
    assert "rewards_hist/fine" in histograms


def test_small_nonzero_values_do_not_render_as_an_ambiguous_zero():
    """A nonzero value under 0.005 must not render as "0.00".

    The regression this exists for: the learning rate starts at 1e-3 and PPO's
    adaptive schedule moved it between 2e-5 and 2.6e-3 over a 1500-iteration
    run, while the terminal printed "learning_rate: 0.00" the whole time. The
    same two decimals hid the torque penalty, whose weight is 5e-6. An
    ambiguous zero sent a real debugging session after a learning rate that
    had never been zero.
    """
    # Every learning rate PPO2's lr_range admits, none of which is zero.
    assert format_scalar(1e-3) == "1.00e-03"
    assert format_scalar(2e-5) == "2.00e-05"
    assert format_scalar(2.59e-3) == "2.59e-03"
    # ...and a torque penalty.
    assert format_scalar(-4.2e-4) == "-4.20e-04"

    for v in (1e-3, 2e-5, -4.2e-4):
        assert format_scalar(v) != "0.00", "an ambiguous zero is the bug"


def test_exact_zero_stays_a_plain_zero():
    """Zero is not ambiguous, so it must not acquire an exponent -- the reward
    block is full of terms that are genuinely zero, and "0.00e+00" is noise."""
    assert format_scalar(0.0) == "0.00"
    assert format_scalar(-0.0) == "-0.00"


def test_values_that_survive_two_decimals_keep_fixed_point():
    """The change must not reformat the readable majority: rewards, losses and
    totals all sit well above the floor and are easier to scan aligned."""
    assert format_scalar(10.6) == "10.60"
    assert format_scalar(-0.6) == "-0.60"
    assert format_scalar(25.53) == "25.53"
    # Right at the boundary, where rounding to "0.01" still carries a digit.
    assert format_scalar(0.005) == "0.01"
    assert format_scalar(0.0049) == "4.90e-03"


def _review_logger(log_dir, records):
    logger = Logger()
    logger.initialize(
        num_envs=2,
        episode_dt=0.1,
        total_iterations=10,
        device="cpu",
        log_dir=log_dir,
        curriculum_review_records=records,
    )
    # With a log_dir, finish_iteration also writes vitals, and collect_vitals
    # reads three timer categories that the runner would have primed.
    for category in ("iteration", "collection", "learning"):
        logger.tic(category)
        logger.toc(category)
    return logger


def test_review_records_are_not_dropped_silently_without_a_log_dir(capsys):
    """The JSONL is the records' only sink, so with no log_dir they cannot be
    persisted at all -- but losing them must be visible.

    The queue still has to be drained: nothing reads the in-memory list, so
    retaining it would grow for the length of the run on behalf of no reader.
    Warn once per run rather than once per review.
    """
    records = [{"review_id": 1}, {"review_id": 2}]
    logger = _review_logger(None, records)

    logger.finish_iteration()
    assert not records, "the queue must still be drained"
    assert "discarding curriculum review records" in capsys.readouterr().out

    records.extend([{"review_id": 3}])
    logger.finish_iteration()
    assert not records
    assert capsys.readouterr().out == "", "the warning must not repeat every review"


def test_review_records_are_written_and_drained_when_a_log_dir_exists(tmp_path):
    """The normal path: records reach the file and the queue empties, with no
    warning."""
    records = [{"review_id": 1, "evaluated_stage": 0}]
    logger = _review_logger(str(tmp_path), records)
    logger.finish_iteration()

    assert not records
    rows = (tmp_path / "curriculum_reviews.jsonl").read_text().strip().splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["review_id"] == 1
    assert logger._warned_missing_review_sink is False
