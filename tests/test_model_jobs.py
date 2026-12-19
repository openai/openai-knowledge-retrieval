import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from cli.config import load_config
from evals.generator import auto_pipeline
from evals.harness import run_evals
from evals.runners.local_judge import run_local_judge
from evals.runners.openai_evals import run_openai_evals


@pytest.fixture
def job(monkeypatch, tmp_path):
    cfg = load_config("configs/default.openai.yaml")
    cfg.vector_store.openai_file_search.ranking_options = None
    cfg.synthesis.model = "answer"
    cfg.evals.judge.model = "judge"
    cfg.env.openai_api_key = "offline"
    cfg.env.openai_organization = "org-test"
    cfg.env.openai_project = "${OPENAI_PROJECT_ID}"
    monkeypatch.setenv("OPENAI_PROJECT_ID", "project-test")
    monkeypatch.setattr("cli.env_utils._ensure_dotenv_precedence", lambda: None)
    monkeypatch.setattr(
        "stores.base.make_store_from_config", lambda _: SimpleNamespace(vector_store_id="vs")
    )
    rows = [
        {"question": f"Q{i}", "citation_text": str(i), "correct_answer": str(i)} for i in range(3)
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps({"item": row}) + "\n" for row in rows))
    cfg.evals.dataset_path = str(path)
    return cfg, rows


@pytest.mark.parametrize("status", [400, 403, 404])
@pytest.mark.parametrize("role", ["answer", "judge", "generate", "regenerate"])
def test_first_rejection_stops_the_batch(monkeypatch, job, role, status):
    cfg, rows = job
    calls = []

    def deny(_, request, **kwargs):
        calls.append((request.url.path, json.loads(request.content)["model"]))
        return httpx.Response(
            status, request=request, json={"error": {"message": "Rejected", "param": "model"}}
        )

    monkeypatch.setattr(httpx.Client, "send", deny)
    if role == "judge":
        monkeypatch.setattr(
            "evals.runners.local_judge.answer_query", lambda **_: {"answer_text": "Example"}
        )
    with pytest.raises(APIStatusError) as error:
        if role == "generate":
            contexts = [{"text": row["citation_text"]} for row in rows]
            monkeypatch.setattr(auto_pipeline, "iterate_chunks", lambda *a, **kw: contexts)
            monkeypatch.setattr(auto_pipeline, "make_context_candidates", lambda *a, **kw: contexts)
            auto_pipeline.auto_generate_dataset(cfg)
        elif role == "regenerate":
            auto_pipeline._quality_gate(rows, cfg)
        else:
            run_local_judge(cfg, cfg.evals.dataset_path)
    assert error.value.status_code == status
    assert calls == [("/v1/responses", "judge" if role == "judge" else "answer")]


@pytest.mark.parametrize("ranked", [False, True])
def test_evaluation_keeps_first_result_and_credentials_for_all_rows(monkeypatch, job, ranked):
    cfg, rows = job
    cfg.evals.openai_evals.graders[0]["model"] = "override"
    if ranked:
        cfg.vector_store.openai_file_search.ranking_options = load_config(
            "configs/default.openai.yaml"
        ).vector_store.openai_file_search.ranking_options
    calls = []

    def respond(_, request, **kwargs):
        if request.url.path.endswith("/search"):
            return httpx.Response(200, request=request, json={"data": []})
        body = json.loads(request.content)
        calls.append((body["model"], request.headers["openai-project"]))
        assert request.headers["openai-organization"] == "org-test"
        assert request.headers["authorization"] == "Bearer offline"
        monkeypatch.setenv("OPENAI_PROJECT_ID", "other-project")
        text = body["input"][-1]["content"] if body["model"] == "answer" else '{"result":"5"}'
        block = {"type": "output_text", "text": text, "annotations": []}
        output = {"type": "message", "role": "assistant", "content": [block]}
        return httpx.Response(200, request=request, json={"output": [output]})

    monkeypatch.setattr(httpx.Client, "send", respond)
    summary = run_local_judge(cfg, cfg.evals.dataset_path)
    models = ["answer", "override", "judge"]
    assert [model for model, _ in calls[:3]] == models
    assert sorted(model for model, _ in calls) == sorted(models * len(rows))
    assert {project for _, project in calls} == {"project-test"}
    assert sorted(row["answer"] for row in summary["rows"]) == [r["question"] for r in rows]


def test_missing_judge_stops_auto_eval_before_generation(monkeypatch, job):
    cfg, _ = job
    cfg.evals.judge.model = ""
    monkeypatch.setattr(auto_pipeline, "auto_generate_dataset", lambda _: pytest.fail())
    with pytest.raises(ValueError, match="evals.judge.model"):
        run_evals(cfg)


def test_old_config_cannot_start_a_hosted_run_on_the_retired_public_model(
    monkeypatch, job, tmp_path
):
    cfg, _ = job
    cfg.evals.openai_evals.enabled = True
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requests = []

    def respond(_, request, **kwargs):
        requests.append(request.url.path)
        if request.url.path == "/v1/evals":
            return httpx.Response(200, request=request, json={"id": "eval-test"})
        return httpx.Response(404, request=request, json={"error": {"code": "model_not_found"}})

    monkeypatch.setattr(httpx.Client, "send", respond)
    result = run_openai_evals(cfg, cfg.evals.dataset_path)
    assert not requests
    assert result["skipped"] and "deprecations" in result["reason"]


@pytest.mark.parametrize(
    "judge, expected",
    [
        ({}, "legacy"),
        ({"model": ""}, ""),
        ({"model": "named"}, "named"),
    ],
)
def test_only_omitted_judge_inherits_legacy_value(judge, expected):
    from cli.config import EvalsConfig

    cfg = EvalsConfig(judge=judge, judge_model="legacy", openai_evals={"graders": []})
    assert cfg.judge.model == expected


def test_regeneration_keeps_legacy_effort_and_other_rows(monkeypatch, job):
    from cli.config import AutoEvalsConfig

    cfg, rows = job
    cfg.evals.auto = AutoEvalsConfig()
    cfg.synthesis.reasoning_effort = "high"
    efforts = []

    def regenerate(_, request, **kwargs):
        body = json.loads(request.content)
        efforts.append(body["reasoning"]["effort"])
        if "'span': '1'" in body["input"][-1]["content"]:
            return httpx.Response(
                400, request=request, json={"error": {"code": "context_length_exceeded"}}
            )
        return httpx.Response(200, request=request, json={"output": []})

    monkeypatch.setattr(httpx.Client, "send", regenerate)
    kept = auto_pipeline._quality_gate(rows, cfg)
    assert rows[0] in kept and rows[2] in kept
    assert efforts == ["minimal"] * len(rows)


def test_second_grader_rejection_also_stops_before_workers(monkeypatch, job):
    cfg, _ = job
    cfg.evals.openai_evals.graders[1]["model"] = "other-judge"
    calls = []
    monkeypatch.setattr("evals.runners.local_judge.answer_query", lambda **_: {"answer_text": "A"})

    def grade(_, request, **kwargs):
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "other-judge":
            return httpx.Response(404, request=request, json={"error": {"code": "model_not_found"}})
        return httpx.Response(200, request=request, json={"output": []})

    monkeypatch.setattr(httpx.Client, "send", grade)
    with pytest.raises(APIStatusError):
        run_local_judge(cfg, cfg.evals.dataset_path)
    assert calls == ["judge", "other-judge"]


@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_reranking_checks_logprobs_and_keeps_each_result(monkeypatch, job, effort):
    from cli.env_utils import build_openai_client
    from retrieval.reranker import rerank_with_cross_encoder

    cfg, _ = job
    rerank = cfg.query.rerank
    rerank.model = "ranker"
    rerank.reasoning_effort = effort
    calls = []
    scores = []
    hits = [{"text": str(i), "similarity_score": 1.0} for i in range(3)]

    def rank(_, request, **kwargs):
        body = json.loads(request.content)
        assert body["model"] == "ranker"
        assert body.get("reasoning") == ({"effort": "none"} if effort == "none" else None)
        calls.append(body["input"][-1]["content"])
        output = [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": '{"label":"Yes"}', "logprobs": scores}],
            }
        ]
        return httpx.Response(200, request=request, json={"output": output})

    monkeypatch.setattr(httpx.Client, "send", rank)
    with build_openai_client(cfg) as client:
        with pytest.raises(ValueError, match="Logprob"):
            rerank_with_cross_encoder(client, config=rerank, query="Q", hits=hits)
        assert len(calls) == 1
        calls.clear()
        scores.append(
            {"token": "Yes", "logprob": -0.1, "top_logprobs": [{"token": "No", "logprob": -2.0}]}
        )
        result = rerank_with_cross_encoder(client, config=rerank, query="Q", hits=hits)
    assert len(calls) == len(set(calls)) == len(result) == 3
    assert all(hit["rerank_label"] == "Yes" for hit in result)


@pytest.mark.parametrize(
    "status, code", [(400, "context_length_exceeded"), (404, "model_not_found")]
)
def test_late_error_keeps_other_rows_without_counting_partial_grades(
    monkeypatch, job, tmp_path, status, code
):
    from evals.reporters.html import write_html_report

    cfg, _ = job
    cfg.evals.openai_evals.graders[1]["model"] = "other"
    monkeypatch.setattr(
        "evals.runners.local_judge.answer_query", lambda query, **_: {"answer_text": query}
    )

    def grade(_, request, **kwargs):
        model = json.loads(request.content)["model"]
        if b"Q1" in request.content and model == "other":
            return httpx.Response(
                status,
                request=request,
                json={"error": {"code": code, "message": "raw-upstream-message"}},
            )
        score = 5 if model == "judge" else 7
        block = {"type": "output_text", "text": json.dumps({"result": score}), "annotations": []}
        return httpx.Response(
            200,
            request=request,
            json={"output": [{"type": "message", "role": "assistant", "content": [block]}]},
        )

    monkeypatch.setattr(httpx.Client, "send", grade)
    summary = run_local_judge(cfg, cfg.evals.dataset_path)
    assert summary["pass_rate"] == 2 / 3
    results = sorted(summary["rows"], key=lambda row: row["question"])
    assert [r["answer"] for r in results] == ["Q0", "Q1", "Q2"]
    assert [r["judge"]["decision"] for r in results] == ["pass", "fail", "pass"]
    output = tmp_path / "report.html"
    write_html_report(summary, output)
    html = output.read_text()
    assert "Q1" in html and ("deprecations" in html) == (status == 404)
    assert "raw-upstream-message" not in html
