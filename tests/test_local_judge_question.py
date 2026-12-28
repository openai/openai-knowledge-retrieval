import json
from pathlib import Path
from unittest.mock import patch

import httpx

from cli.config import load_config
from evals.datasets.schema import write_jsonl
from evals.runners.local_judge import run_local_judge


def test_local_llm_judge_receives_each_question(tmp_path: Path) -> None:
    cfg = load_config("configs/default.openai.yaml")
    cfg.env.openai_api_key = "offline"
    cfg.synthesis.model = "test-answer"
    cfg.evals.judge.model = "test-judge"
    cfg.evals.openai_evals.graders = []

    # Only the question distinguishes these two grading requests.
    questions = ["How many bikes were rented?", "How many cars were rented?"]
    reference = {"correct_answer": "3", "citation_text": "We rented 3 bikes and 3 cars."}
    dataset = tmp_path / "rentals.jsonl"
    write_jsonl([{"item": {"question": q, **reference}} for q in questions], dataset)

    payloads = []

    def respond(_: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        body = json.loads(request.content)
        payload = json.loads(body["input"][-1]["content"])
        payloads.append(payload)
        # Echo the question so we can check which row received each response.
        grade = {
            "decision": "pass",
            "correctness": 1,
            "grounding": 1,
            "rationale": payload["question"],
        }
        block = {"type": "output_text", "text": json.dumps(grade), "annotations": []}
        message = {"type": "message", "role": "assistant", "content": [block]}
        return httpx.Response(200, request=request, json={"output": [message]})

    with (
        patch("stores.base.make_store_from_config"),
        patch("evals.runners.local_judge.answer_query", return_value={"answer_text": "3 bikes"}),
        patch("cli.env_utils._ensure_dotenv_precedence"),
        patch.object(httpx.Client, "send", respond),
    ):
        summary = run_local_judge(cfg, dataset)

    assert sorted(payloads, key=lambda p: p["question"]) == [
        {"question": q, "model_answer": "3 bikes", **reference} for q in sorted(questions)
    ]
    assert sorted((row["question"], row["judge"]["rationale"]) for row in summary["rows"]) == [
        (q, q) for q in sorted(questions)
    ]
