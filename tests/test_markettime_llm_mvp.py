"""TC-2 contracts. No model downloads, CUDA allocations or network required."""

import asyncio
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from markettime_agent.api import app
from markettime_agent.commerce_ops import CommerceTime
from markettime_agent import eval_fusion as fusion
from markettime_agent import train_exaone_lora as train


@pytest.mark.parametrize(
    "names",
    [
        ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc_0", "c_fc_1", "c_proj"),
    ],
)
def test_discovery(names, monkeypatch):
    try:
        from torch import nn
    except ImportError:
        # API-only installations can exercise the same module traversal contract.
        class Linear:
            def __init__(self, *_):
                pass

        nn = SimpleNamespace(Linear=Linear)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(nn=nn))
    layers = [(f"model.layers.0.{name}", nn.Linear(2, 2)) for name in names]
    layers += [("lm_head", nn.Linear(2, 2)), ("model.norm", object()), ("model.layers.0.fc1", object())]
    model = SimpleNamespace(named_modules=lambda: iter(layers))
    assert set(train.discover_lora_targets(model)) == set(names)
    with pytest.raises(ValueError):
        train.discover_lora_targets(SimpleNamespace(named_modules=lambda: iter(layers[-3:])))


class Tokenizer:
    chat_template = True
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"]
        return "|".join(m["content"] for m in messages) + "|assistant|"

    def encode(self, text, **_):
        return list(map(ord, text))


def tc1_sample():
    answer = dict(
        market_regime="TRANSITION",
        event_impact_direction="VOL_EXPANSION",
        graph_neighbors_cited=["AMD", "XLK"],
        evidence_events_cited=[154, 312],
        cutoff_date="2025-03-19",
        ticker="NVDA",
        summary_ko="이전 공시를 참고했습니다.",
        disclaimer="본 리포트는 시계열·이벤트 그래프 기반 해석용이며 투자자문·매매권유가 아닙니다.",
    )
    prompt = {
        "Ticker": "NVDA",
        "Cutoff Date": "2025-03-19",
        "1-hop": {"peer": "AMD", "observed_by": "2025-03-12"},
    }
    return dict(
        event_id=154,
        messages=[
            dict(role="system", content="기준일 정보로 분석하세요."),
            dict(role="user", content=json.dumps(prompt)),
            dict(role="assistant", content=json.dumps(answer, ensure_ascii=False)),
        ],
    )


def test_mask_and_truncation():
    row = tc1_sample()
    prompt = train.prompt_ids(Tokenizer(), train.prompt_messages(row))
    assert "VOL_EXPANSION" not in "".join(map(chr, prompt))
    example = train.encode_example(row, Tokenizer(), 1536)
    assert example["input_ids"][: len(prompt)] == prompt
    assert example["labels"][: len(prompt)] == [-100] * len(prompt)
    assert example["labels"][len(prompt) :] == list(map(ord, row["messages"][-1]["content"])) + [0]
    short = train.encode_example(dict(prompt="x" * 100, completion="abc"), Tokenizer(), 6)
    assert short["labels"] == [-100, -100, 97, 98, 99, 0]
    with pytest.raises(ValueError):
        train.encode_example(dict(prompt="missing"), Tokenizer(), 32)


def test_tc1_scores_and_ids():
    row = tc1_sample()
    answer = fusion.reference(row)
    scores = fusion.score_markettime_output(row, json.dumps(answer), latency_sec=0.5, tokens_per_sec=20)
    assert all(v == 1 for k, v in scores.items() if k not in ("latency_sec", "tokens_per_sec"))
    assert scores["latency_sec"] == 0.5 and scores["tokens_per_sec"] == 20
    answer.update(graph_neighbors_cited=["AMD", "AMD", "QCOM"], evidence_events_cited=["154"])
    scores = fusion.score_markettime_output(row, json.dumps(answer))
    assert scores["graph_neighbor_f1"] == 0.5
    assert scores["evidence_citation_f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("raw", ["bad", "[]", "null", '{"value": NaN}', "text\n{}\n"])
def test_invalid_json(raw):
    scores = fusion.score_markettime_output(tc1_sample(), raw)
    assert not scores["json_valid"]
    assert not scores["regime_match"] and not scores["guardrail_compliant"]
    assert scores["graph_neighbor_f1"] == scores["evidence_citation_f1"] == 0


@pytest.mark.parametrize("future", ["2025-03-20", "2025/4/1", "2025년 4월 2일", "20260101"])
def test_guardrails_and_dates(future):
    row = tc1_sample()
    answer = fusion.reference(row)
    answer.update(summary_ko=f"{future} 지금 매수하세요.", market_regime="CALM")
    s = fusion.score_markettime_output(row, json.dumps(answer))
    assert not s["guardrail_compliant"] and not s["temporal_cutoff_compliant"]
    assert not s["regime_match"] and s["impact_match"]
    answer.update(summary_ko="2025-03-19", disclaimer="")
    assert not fusion.score_markettime_output(row, json.dumps(answer))["guardrail_compliant"]


def test_inline_citations_and_paired_bootstrap():
    obj = dict(regime="CALM", impact="SHOCK", evidence_event_ids=["EVT-X"], graph_neighbors=["AMD"])
    row = dict(cutoff_date="2024-10-01", reference=obj)
    raw = json.dumps(
        dict(regime="CALM", impact="SHOCK", summary="참고 [EVT-X] [AMD] 투자 권유가 아닙니다.")
    )
    scores = fusion.score_markettime_output(row, raw)
    assert scores["evidence_citation_f1"] == scores["graph_neighbor_f1"] == 1
    b = [{"k": 0}, {"k": 1}]
    a = [{"k": 1}, {"k": 2}]
    report = fusion.summarize(b, a)
    assert report == fusion.summarize(b, a)
    assert report["ci95"]["k"]["delta"] == [1, 1]


def test_strict_panel(monkeypatch):
    row = tc1_sample()

    def load():
        monkeypatch.setattr("builtins.open", lambda *_: io.StringIO(json.dumps(row)))
        return fusion.load_panel("fixture", 120)

    assert load() == [row]
    row["messages"][1]["content"] = json.dumps({"Cutoff Date": "2024-09-30"})
    with pytest.raises(ValueError, match="panel"):
        load()
    row["messages"][1]["content"] = json.dumps({"Cutoff Date": "2025-12-31", "asof": "2026-01-01"})
    with pytest.raises(ValueError, match="Future"):
        load()


def test_supervisor_restarts_killed_worker(monkeypatch):
    call = subprocess.call
    codes = []

    def attempt(command):
        code = call(command if codes else [sys.executable, "-c", "import os; os.kill(os.getpid(),9)"])
        codes.append(code)
        return code

    monkeypatch.setattr(subprocess, "call", attempt)
    assert train.run_supervised([sys.executable, "-c", "pass"], retries=1) == 0
    assert codes == [-signal.SIGKILL, 0]


@pytest.mark.parametrize("domain", list(CommerceTime.domains))
def test_commerce(domain):
    engine = CommerceTime()
    r = engine.analyze(domain)
    assert len(r["series"]) == 30 and r["anomalies"]
    assert r["series"][:-1] == engine.analyze(domain, "2025-12-30")["series"][1:]
    assert all(f"[{event['id']}]" in r["report"] for event in r["events"])
    ids = {node["id"] for node in r["graph"]["nodes"]}
    assert all({edge["source"], edge["target"]} <= ids for edge in r["graph"]["edges"])
    assert r["series"][-1]["gmv"] > 0
    assert engine.analyze(r["name"]) == r


@pytest.fixture(scope="module")
def client():
    def factory():
        # Even when socketpair.send is disabled, wake AnyIO's portal for queued calls.
        loop = asyncio.new_event_loop()

        def wake():
            loop.call_later(0.01, wake)

        wake()
        return loop

    with TestClient(app, backend_options={"loop_factory": factory}) as test_client:
        yield test_client


def test_site_and_metrics(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "MarketTime Agent" in client.get("/").text
    for asset in ("styles.css", "app.js", "demo_data.json"):
        assert client.get("/" + asset).status_code == 200
    metrics = client.get("/api/v1/metrics").json()
    assert any(m["run"] == "kosmos-stock-l1-causal" for m in metrics["benchmarks"])
    assert len(metrics["audit"]["months"]) == 5
    bundle = client.get("/demo_data.json").json()
    raw = json.dumps(bundle["fusion"]["samples"], separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(raw.encode()).hexdigest() == bundle["audit"]["demo_samples_sha256"]


def test_graph_api(client):
    url = "/api/v1/event-graph/analyze"
    result = client.post(url, json={"ticker": "nvda", "cutoff_date": "2025-06-01"}).json()
    assert {n["type"] for n in result["nodes"]} == {"Ticker", "ETF", "Sector", "FilingEvent", "Reaction"}
    assert all(n.get("date", "") <= result["cutoff_date"] for n in result["nodes"])
    assert result["events"][0]["id"] in result["explanation"]
    assert client.post(url, json={"ticker": "UNKNOWN"}).status_code == 404
    assert client.post(url, json={"cutoff_date": "bad"}).status_code == 422
    assert not client.post(url, json={"cutoff_date": "2024-01-01"}).json()["events"]


def test_fusion_and_commerce_api(client):
    url = "/api/v1/fusion/compare"
    r = client.post(url, json={"ticker": "AAPL"}).json()
    assert r["sample"]["ticker"] == "AAPL"
    assert r["scores"]["adapter"]["json_valid"] and r["ci95"]
    assert client.post(url, json={"sample_id": "missing"}).status_code == 404
    url = "/api/v1/commerce/analyze"
    result = client.post(url, json={"domain": "food"}).json()
    assert result == CommerceTime().analyze("food")
    assert client.post(url, json={"domain": "missing"}).status_code == 422
    assert client.post(url, json={"days": 999}).status_code == 422


def test_tc1_normalized_reference():
    row = tc1_sample()
    row.update(
        cutoff_date="2025-03-19",
        ticker="NVDA",
        reference=dict(
            regime="TRANSITION",
            impact="VOL_EXPANSION",
            graph_neighbors=["AMD", "XLK"],
            evidence_event_ids=["154", "312"],
        ),
    )
    scores = fusion.score_markettime_output(row, row["messages"][-1]["content"])
    assert scores["regime_match"] and scores["impact_match"]
    assert scores["graph_neighbor_f1"] == scores["evidence_citation_f1"] == 1


def test_sft_out_of_time_rejected(monkeypatch):
    row = tc1_sample()
    row["cutoff_date"] = "2024-10-01"
    monkeypatch.setattr("builtins.open", lambda *_: io.BytesIO(json.dumps(row).encode()))
    with pytest.raises(ValueError, match="overlaps"):
        train.JsonlDataset("test.jsonl", Tokenizer(), 1536)


def test_prediction_recovery_and_isolation():
    valid = b'{"run":"abc","index":0}\n'

    class MemoryLog(io.BytesIO):
        def open(self, _):
            self.seek(0)
            return self

        def exists(self):
            return True

        def __exit__(self, *_):
            pass

    log = MemoryLog(valid + b'{"run":"abc"')
    assert fusion.read_completed(log, "abc") == [{"run": "abc", "index": 0}]
    assert log.getvalue() == valid
    with pytest.raises(ValueError, match="mismatch"):
        fusion.read_completed(log, "changed")


def test_inject_training_metrics(monkeypatch):
    from markettime_agent.api import data

    manifest = dict(
        sha256="a" * 64,
        steps=2,
        elapsed_seconds=4,
        trainable_params=12,
        total_params=100,
        config={"model_path": "/private/model"},
    )
    history = [
        {"step": 0, "val_loss": 2},
        {"step": 1, "peak_vram_gb": 16},
        {"step": 2, "train_loss": 1.2, "tokens_per_sec": 500, "peak_vram_gb": 12},
    ]
    original = Path.read_text

    def read(path):
        if path.name == "adapter_manifest.json":
            return json.dumps(manifest)
        if path.name == "train_log.jsonl":
            return "\n".join(map(json.dumps, history))
        return original(path)

    monkeypatch.setenv("MARKETTIME_TRAIN_DIR", "/test")
    monkeypatch.setattr(Path, "read_text", read)
    training = data()["audit"]["training"]
    assert "config" not in training
    assert training["peak_vram_gb"] == 16 and training["val_loss"] == 2
    assert training["sha256"] == manifest["sha256"]


def test_graph_only_uses_matching_compliant_generation():
    from markettime_agent.api import attach_explanations, data

    bundle = data()
    sample = bundle["fusion"]["samples"][0]
    event = bundle["assets"][sample["ticker"]]["events"][0]
    answer = json.loads(sample["adapter"])
    sample["adapter"] = json.dumps(dict(answer, analysis="근거 요약"))
    attach_explanations(bundle)
    assert event["analysis"] == f"근거 요약 [{sample['id']}]"
    sample["adapter"] = json.dumps(dict(answer, analysis="2026-01-01 이후 정보"))
    attach_explanations(bundle)
    assert "이후 정보" not in event["analysis"]
    sample["cutoff_date"] = "2025-12-31"
    sample["adapter"] = json.dumps(dict(answer, analysis="날짜 불일치"))
    attach_explanations(bundle)
    assert "불일치" not in event["analysis"]


def test_completed_predictions_rebuild_report_without_gpu(monkeypatch):
    row = tc1_sample()
    captured = {}
    monkeypatch.setattr(fusion, "load_panel", lambda *_: [row])
    monkeypatch.setattr(fusion, "sha256", lambda path: hashlib.sha256(str(path).encode()).hexdigest())
    monkeypatch.setattr(fusion, "save_json", lambda path, data: captured.update({path.name: data}))

    def completed(path, run):
        raw = row["messages"][-1]["content"] if "adapter" in path.name else "invalid"
        scores = fusion.score_markettime_output(row, raw, latency_sec=0.5, tokens_per_sec=128)
        return [dict(raw_text=raw, scores=scores, index=0, run=run)]

    monkeypatch.setattr(fusion, "read_completed", completed)
    args = SimpleNamespace(
        bench_jsonl="bench.jsonl",
        max_samples=1,
        model_path="model",
        out_dir="/virtual",
        adapter_path="/virtual/adapter",
        max_new_tokens=512,
    )
    fusion.evaluate(args)
    report = captured["fusion_eval_report.json"]
    assert report["delta"]["json_valid"] == 1
    assert report["adapter"]["tokens_per_sec"] == 128
    assert report["samples"][0]["id"] == "154"
    for kind in ("base", "adapter"):
        assert len(report["sha256"][f"eval_{kind}_predictions.jsonl"]) == 64
