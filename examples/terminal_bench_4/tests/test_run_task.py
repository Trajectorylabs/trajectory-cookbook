import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from harbor.models.task.id import LocalTaskId
from harbor.models.trial.config import TaskConfig, TrialConfig
from harbor.models.trial.result import AgentInfo, ExceptionInfo, TimingInfo, TrialResult
from harbor.models.verifier.result import VerifierResult

RUNTIME = Path(__file__).resolve().parents[1] / "runtime" / "run_task.py"
spec = importlib.util.spec_from_file_location("terminal_bench_4_run_task", RUNTIME)
assert spec is not None and spec.loader is not None
run_task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_task)


@pytest.fixture
def failed_result(tmp_path: Path) -> TrialResult:
    task_path = tmp_path / "tasks" / "test-task"
    task_path.mkdir(parents=True)
    (task_path / "task.toml").touch()
    return TrialResult(
        task_name=task_path.name,
        trial_name="test-trial",
        trial_uri=(tmp_path / "trial").as_uri(),
        task_id=LocalTaskId(path=task_path),
        task_checksum="test-checksum",
        config=TrialConfig(task=TaskConfig(path=task_path)),
        agent_info=AgentInfo(name="trajectory-bash", version="1"),
        exception_info=ExceptionInfo(
            exception_type="NetworkConnectionError",
            exception_message="Could not connect to Docker",
            exception_traceback="Traceback (most recent call last):\nInternal frames",
            occurred_at=datetime.now(UTC),
        ),
    )


@pytest.mark.parametrize(
    ("started_stages", "expected_prefix"),
    [
        ((), "Harbor trial failed"),
        (("environment_setup",), "Harbor trial failed during environment_setup"),
        (
            ("environment_setup", "agent_setup"),
            "Harbor trial failed during agent_setup",
        ),
        (
            ("environment_setup", "agent_setup", "agent_execution"),
            "Harbor trial failed during agent_execution",
        ),
        (
            ("environment_setup", "agent_setup", "agent_execution", "verifier"),
            "Harbor trial failed during verifier",
        ),
    ],
)
def test_failure_reports_last_started_stage(
    failed_result, started_stages, expected_prefix
):
    started_at = datetime.now(UTC)
    for stage in started_stages:
        setattr(failed_result, stage, TimingInfo(started_at=started_at))

    assert run_task.format_harbor_trial_failure(failed_result) == (
        f"{expected_prefix}: NetworkConnectionError: Could not connect to Docker"
    )


@pytest.mark.parametrize(
    ("message", "expected_suffix"),
    [
        ("", ""),
        (" \n\t ", ""),
        ("  Docker\tconnection \r\n refused  ", ": Docker connection refused"),
        ("x" * 501, ": " + "x" * 497 + "..."),
        (
            "Connection refused\nTraceback (most recent call last):\nInternal frames",
            ": Connection refused",
        ),
        (
            "Connection refused\nTraceback (most recent\ncall last):\nInternal frames",
            ": Connection refused",
        ),
        ("Traceback (most recent call last):\nInternal frames", ""),
        ('Connection refused\n  File "runner.py", line 1', ": Connection refused"),
        ('Connection refused\nFile "runner.py", line 1', ": Connection refused"),
        (
            "Connection refused /usr/lib/site-packages/harbor",
            ": Connection refused",
        ),
        ("Connection refused /app/.venv/bin/python", ": Connection refused"),
    ],
)
def test_failure_normalizes_detail(failed_result, message, expected_suffix):
    assert failed_result.exception_info is not None
    failed_result.exception_info.exception_message = message

    summary = run_task.format_harbor_trial_failure(failed_result)

    assert summary == f"Harbor trial failed: NetworkConnectionError{expected_suffix}"
    assert summary.splitlines() == [summary]
    assert len(summary) < 1000


def test_failure_omits_empty_detail_with_known_stage(failed_result):
    assert failed_result.exception_info is not None
    failed_result.exception_info.exception_message = ""
    failed_result.environment_setup = TimingInfo(started_at=datetime.now(UTC))

    assert run_task.format_harbor_trial_failure(failed_result) == (
        "Harbor trial failed during environment_setup: NetworkConnectionError"
    )


@pytest.fixture
def trajectories(failed_result, tmp_path, monkeypatch):
    monkeypatch.setattr(run_task, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_task.py", failed_result.task_name])
    monkeypatch.delenv("TRAJECTORY_TID", raising=False)
    monkeypatch.setattr(
        run_task,
        "run_trial",
        create_autospec(run_task.run_trial, return_value=failed_result),
    )
    client_factory = create_autospec(run_task.Client)
    monkeypatch.setattr(run_task, "Client", client_factory)
    client = client_factory.return_value.__enter__.return_value
    client.trajectories.create.return_value = SimpleNamespace(tid="test-tid")
    client.trajectories.complete.return_value = SimpleNamespace(status="completed")
    return client.trajectories


def test_main_completes_failed_trial_as_error(failed_result, trajectories):
    failed_result.environment_setup = TimingInfo(started_at=datetime.now(UTC))

    with pytest.raises(RuntimeError) as error:
        run_task.main()

    assert str(error.value) == (
        "Harbor trial failed during environment_setup: "
        "NetworkConnectionError: Could not connect to Docker"
    )
    trajectories.complete.assert_called_once_with(
        "test-tid", termination_reason="ERROR"
    )
    trajectories.log_reward.assert_not_called()


def test_main_records_grade_after_agent_timeout(failed_result, trajectories):
    assert failed_result.exception_info is not None
    failed_result.exception_info.exception_type = "AgentTimeoutError"
    failed_result.verifier_result = VerifierResult(rewards={"reward": 0.0})

    run_task.main()

    trajectories.log_reward.assert_called_once_with(
        "test-tid", name="reward", value=0.0
    )
    trajectories.complete.assert_called_once_with(
        "test-tid", termination_reason="TIMEOUT"
    )
