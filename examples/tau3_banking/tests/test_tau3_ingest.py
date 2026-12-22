import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]


@pytest.fixture
def ingest(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location("tau3_ingest", EXAMPLE / "ingest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(
    params=[
        ("gpt-5.4-mini-2026-03-17", "OPENAI_API_KEY", "medium"),
        ("openrouter/openai/gpt-5.4-mini", "OPENROUTER_API_KEY", "medium"),
        ("openrouter/openai/gpt-5.4-mini-2026-03-17", "OPENROUTER_API_KEY", "medium"),
        ("openrouter/openai/gpt-4.1", "OPENROUTER_API_KEY", None),
    ],
    ids=["native", "openrouter", "openrouter-dated", "other-model"],
)
def user_judge_case(request: pytest.FixtureRequest) -> tuple[str, str, str | None]:
    return request.param


def test_build_spec_records_reasoning_effort_and_selects_api_key(
    ingest, user_judge_case
):
    model, api_key, effort = user_judge_case

    task = ingest.build_spec("test-banking", model).tasks[0]

    assert task.spec is not None
    assert task.spec["user_and_judge_model"] == model
    assert task.spec["user_and_judge_reasoning_effort"] == effort
    assert task.env_vars is not None
    assert task.env_vars[api_key] == ingest.SecretRef(secret_ref=api_key)
    assert task.env_vars.keys() & {"OPENAI_API_KEY", "OPENROUTER_API_KEY"} == {api_key}


def test_run_task_configures_user_and_judge_reasoning_effort(
    monkeypatch, user_judge_case
):
    monkeypatch.syspath_prepend(str(EXAMPLE / "runtime"))
    from tau2 import config
    from tau2.data_model.simulation import RewardInfo, TerminationReason
    from tau2.evaluator import evaluator_nl_assertions
    from tau2.runner import batch
    from tau3_banking import agent

    model, _, effort = user_judge_case
    monkeypatch.setenv("TAU3_BANKING_USER_JUDGE_MODEL", model)
    for module in (config, evaluator_nl_assertions):
        monkeypatch.setattr(
            module, "DEFAULT_LLM_NL_ASSERTIONS", "gpt-5.4-mini-2026-03-17"
        )
        monkeypatch.setattr(
            module,
            "DEFAULT_LLM_NL_ASSERTIONS_ARGS",
            {"reasoning_effort": "high"},
        )
    monkeypatch.setattr(agent, "verify_source", Mock())
    monkeypatch.setattr(agent, "load_task", Mock())
    provider = SimpleNamespace(calls=0, output_limited_replies=0)
    monkeypatch.setattr(agent, "register_policy", Mock(return_value=provider))
    monkeypatch.setattr(agent, "register_user_simulator", Mock())
    run_single_task = create_autospec(
        batch.run_single_task,
        return_value=SimpleNamespace(
            reward_info=RewardInfo(reward=1.0),
            termination_reason=TerminationReason.USER_STOP,
        ),
    )
    monkeypatch.setattr(batch, "run_single_task", run_single_task)
    client = Mock()
    client.trajectories.create.return_value.tid = "trj_test"
    client.trajectories.complete.return_value.status = "completed"

    agent.run_task(client, "task_102")

    expected_args: dict[str, int | str] = {"num_retries": agent.MAX_RETRIES}
    if effort is not None:
        expected_args["reasoning_effort"] = effort
    run_config = run_single_task.call_args.args[0]
    assert run_config.llm_user == model
    assert run_config.llm_args_user == expected_args
    for module in (config, evaluator_nl_assertions):
        assert module.DEFAULT_LLM_NL_ASSERTIONS == model
        assert module.DEFAULT_LLM_NL_ASSERTIONS_ARGS == expected_args
    event = client.trajectories.log_event.call_args.kwargs
    assert event["name"] == "tau3_banking_protocol"
    assert event["payload"]["user_and_judge_model"] == model
    assert event["payload"]["user_and_judge_reasoning_effort"] == effort


@pytest.mark.parametrize(
    ("selector", "project_id", "project_name"),
    [
        ("--project-id", "agt_test", None),
        ("--project-name", None, "test-project"),
    ],
)
@pytest.mark.parametrize("upload_only", [False, True])
def test_cli_uploads_and_optionally_builds(
    ingest, monkeypatch, capsys, selector, project_id, project_name, upload_only
):
    client_factory = create_autospec(ingest.Client)
    images = SimpleNamespace(
        build=Mock(), list=Mock(return_value=[SimpleNamespace(build_status="ready")])
    )
    client = SimpleNamespace(specs=SimpleNamespace(images=images))
    client_factory.return_value.__enter__.return_value = client
    push = create_autospec(
        ingest.push, return_value=SimpleNamespace(bench_id="bm_test")
    )
    monkeypatch.setattr(ingest, "Client", client_factory)
    monkeypatch.setattr(ingest, "push", push)
    args = ["ingest.py", selector, project_id or project_name]
    if upload_only:
        args.append("--upload-only")
    monkeypatch.setattr(sys, "argv", args)

    ingest.main()

    push.assert_called_once()
    assert push.call_args.args[0] is client
    assert push.call_args.kwargs["agent_id"] == project_id
    assert push.call_args.kwargs["agent_name"] == project_name
    assert push.call_args.kwargs["build_images"] is False
    assert capsys.readouterr().out == "bench_id=bm_test\n"
    if upload_only:
        images.build.assert_not_called()
        images.list.assert_not_called()
    else:
        images.build.assert_called_once_with("bm_test")
        images.list.assert_called_once_with("bm_test")


@pytest.mark.parametrize(
    "flags", [[], ["--project-id", "agt_test", "--project-name", "test-project"]]
)
def test_cli_requires_one_project_selector(ingest, monkeypatch, flags):
    client_factory = create_autospec(ingest.Client)
    monkeypatch.setattr(ingest, "Client", client_factory)
    monkeypatch.setattr(sys, "argv", ["ingest.py", *flags])

    with pytest.raises(SystemExit) as error:
        ingest.main()

    assert error.value.code == 2
    client_factory.assert_not_called()
