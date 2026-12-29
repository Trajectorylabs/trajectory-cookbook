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

SAMPLE_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/app/.venv/lib/python3.12/site-packages/harbor/trial/trial.py", line 200, in run\n'
    "    await self._prepare()\n"
    "NetworkConnectionError: Could not connect to Docker\n"
)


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
            exception_traceback=SAMPLE_TRACEBACK,
            occurred_at=datetime.now(UTC),
        ),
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
def test_main_emits_harbor_traceback_and_last_started_stage(
    failed_result, trajectories, capsys, started_stages, expected_prefix
):
    started_at = datetime.now(UTC)
    for stage in started_stages:
        setattr(failed_result, stage, TimingInfo(started_at=started_at))

    with pytest.raises(RuntimeError) as error:
        run_task.main()

    assert str(error.value) == f"{expected_prefix}: NetworkConnectionError"
    stderr = capsys.readouterr().err
    assert SAMPLE_TRACEBACK in stderr
    assert (
        "The above exception was the direct cause of the following exception:" in stderr
    )
    trajectories.complete.assert_called_once_with(
        "test-tid", termination_reason="ERROR"
    )
    trajectories.log_reward.assert_not_called()


@pytest.mark.parametrize("traceback_text", ["", "NoneType: None\n"])
def test_main_falls_back_to_first_message_line_without_traceback(
    failed_result, trajectories, capsys, traceback_text
):
    assert failed_result.exception_info is not None
    failed_result.exception_info.exception_traceback = traceback_text
    failed_result.exception_info.exception_message = (
        "\n  Could not connect to Docker  \nmore details"
    )
    failed_result.environment_setup = TimingInfo(started_at=datetime.now(UTC))

    with pytest.raises(RuntimeError) as error:
        run_task.main()

    assert str(error.value) == (
        "Harbor trial failed during environment_setup: "
        "NetworkConnectionError: Could not connect to Docker"
    )
    assert capsys.readouterr().err == ""


def test_main_records_grade_after_agent_timeout(failed_result, trajectories, capsys):
    assert failed_result.exception_info is not None
    failed_result.exception_info.exception_type = "AgentTimeoutError"
    failed_result.verifier_result = VerifierResult(rewards={"reward": 0.0})

    run_task.main()

    assert capsys.readouterr().err == ""
    trajectories.log_reward.assert_called_once_with(
        "test-tid", name="reward", value=0.0
    )
    trajectories.complete.assert_called_once_with(
        "test-tid", termination_reason="TIMEOUT"
    )
