# Tau 3 Banking

> [!TIP]
> **Run this example with a coding agent**
>
> 1. In the [Trajectory platform](https://platform.trajectory.ai), click **Copy setup prompt**.
> 2. Paste the prompt into your coding agent of choice (Claude Code, Codex, Vercel, etc.).
> 3. Then paste this example's GitHub link and ask the agent to run it:
>
>    ```text
>    https://github.com/Trajectorylabs/trajectory-cookbook/tree/main/examples/tau3_banking
>    ```

<img width="1056" height="425" alt="copy-setup-prompt" src="https://github.com/user-attachments/assets/4dd66ef8-3972-4926-8276-748e1634514a" />


## Dataset

This example packages Sierra's public 97-task Banking benchmark from
[tau2-bench v1.0.1](https://github.com/sierra-research/tau2-bench/tree/fc0055dc4e0a316c3f83133267fbd6faaa770992). It keeps the source task bytes,
`bm25_grep` retrieval, simulated-user prompts, and evaluator. Following the
[Artificial Analysis methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking),
the simulated user and `task_102` natural-language judge use GPT-5.4 Mini at medium reasoning
instead of the source release's GPT-4.1 defaults. The cookbook sorts task IDs into 80 training
and 17 held-out test tasks; this split is for training, not the full 97-task, five-repeat
leaderboard evaluation.

## Harness

The SDK supplies agent inference. Sierra's runner continues after an output-limited model reply,
so this example records its final evaluator grade. Sierra grades attempts that stop after too
many agent errors as zero; the SDK records these as graded failed attempts and retains the
source ending in a trace event. Model, environment, and grader failures remain ungraded. The
simulator makes up to three attempts to get a nonempty user response without adding empty
replies to the conversation; exhaustion still fails the task.

## Ingestion

Choose an existing project and organization API key using the
[project guide](https://docs.trajectory.ai/projects). Register your OpenAI key once as the
organization secret `OPENAI_API_KEY` for the upstream user simulator and judge; its value is
never included in the image or upload.

```sh
uv run --with trajectory-sdk python -c \
  'import os; from trajectory import Client; Client().secrets.create(name="OPENAI_API_KEY", value=os.environ["OPENAI_API_KEY"])'
uv run examples/tau3_banking/ingest.py --project-id YOUR_PROJECT_ID
```

You can also use `--project-name YOUR_PROJECT_NAME`.

To use OpenRouter, register `OPENROUTER_API_KEY` and pass `--user-judge-model openrouter/MODEL`
when ingesting. The simulated user and NL-assertion judge use `medium` reasoning effort with
`openrouter/openai/gpt-5.4-mini` or `openrouter/openai/gpt-5.4-mini-2026-03-17`. Other custom
models omit `reasoning_effort` and use the provider default.

By default, ingestion starts the runtime image build and waits for it. Add `--upload-only`
to upload the spec and print its ID without building images.

```sh
uv run examples/tau3_banking/ingest.py --project-id YOUR_PROJECT_ID --upload-only
```

Use the printed `bench_id` to start the build with `client.specs.images.build(bench_id)`.
Poll `client.specs.images.list(bench_id)` until the images finish
building, iterating through the results to read every page. Check
`client.specs.retrieve_readiness(bench_id)` before launching a run.

Follow the [spec diagnostic guidance](https://docs.trajectory.ai/guides/spec#upload-and-diagnose-the-full-spec)
to execute a subset before training,
with the model and options you will evaluate with, such as
`base_model_slug="Qwen/Qwen3.6-35B-A3B"` and the sampling options below. Without them, a
diagnostic runs on the API's default diagnostic model. Image build readiness alone does not
verify policy inference, grading, or reward publication.

## Evaluation

Managed runs take sampling from run options, not the upstream harness. The following settings
are for the tested Qwen 3.6 35B A3B evaluation, not a requirement of Tau 3 Banking. The
16,384-token reply limit let the multi-turn diagnostic finish; the smaller 2,048-token limit
cut off a model reply. The sampling values follow
[Qwen's thinking-mode configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/generation_config.json).

```python
from trajectory import Client

Client().evals.create(
    bench_id="bm_<your-spec-id>",
    base_model_slug="Qwen/Qwen3.6-35B-A3B",
    options={
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "max_output_tokens_per_turn": 16384,
        "max_turns_per_trajectory": 200,
        "max_output_tokens_per_trajectory": 262144,
    },
)
```

## Training

The uploader includes 80 training tasks and 17 held-out test tasks. Use the uploaded spec
ID with the [SDK training guide](https://docs.trajectory.ai/guides/training); the example does
not include a separate training script.

For evaluations during training, set `val_top_p` and `val_top_k` in the training
options if you need the same sampling.

## Appendix

The source evaluator, simulator prompts, retrieval, and task bytes remain upstream-owned;
the Trajectory adapter supplies model inference and records the native grade. Sierra's source
is MIT-licensed; the pinned source and its
[license](https://github.com/sierra-research/tau2-bench/blob/fc0055dc4e0a316c3f83133267fbd6faaa770992/LICENSE)
are included in the runtime image.
