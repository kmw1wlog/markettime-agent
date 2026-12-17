"""Serve with uvicorn markettime_agent.api:app.

Set MARKETTIME_DATA to a replacement dashboard JSON or MARKETTIME_FUSION_REPORT
to an evaluator report. MARKETTIME_TRAIN_DIR imports a completed training run.
For Pages, export GET /demo_data.json as the static file after loading the reports.
"""

from datetime import date
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .commerce_ops import analyze_commerce
from .eval_fusion import score_markettime_output

WEB = Path(__file__).resolve().parents[1] / "web"
app = FastAPI(title="TimeCore AI / MarketTime Agent", version="1.0")


def attach_explanations(bundle):
    """Use a saved generation only for its exact issuer, evidence ID and cutoff."""
    samples = {(s["ticker"], str(s["id"]), s["cutoff_date"]): s for s in bundle["fusion"]["samples"]}
    for ticker, asset in bundle["assets"].items():
        for event in asset["events"]:
            sample = samples.get((ticker, str(event["id"]), event["date"]))
            if not sample:
                continue
            scores = score_markettime_output(sample, sample["adapter"])
            if not (
                scores["guardrail_compliant"]
                and scores["temporal_cutoff_compliant"]
                and scores["evidence_citation_f1"] == 1
                and scores["graph_neighbor_f1"] == 1
            ):
                continue
            answer = json.loads(sample["adapter"])
            summary = answer.get("summary_ko") or answer.get("analysis")
            if isinstance(summary, str) and summary.strip():
                citation = f"[{event['id']}]"
                event["analysis"] = summary if citation in summary else f"{summary} {citation}"
                event["context"] = answer.get("context") or event.get("context", "")


def data():
    bundle = json.loads(Path(os.getenv("MARKETTIME_DATA", WEB / "demo_data.json")).read_text())
    report = os.getenv("MARKETTIME_FUSION_REPORT")
    if report:
        bundle["fusion"] = json.loads(Path(report).read_text())
        bundle["audit"].pop("demo_samples_sha256", None)
    attach_explanations(bundle)
    train_dir = os.getenv("MARKETTIME_TRAIN_DIR")
    if train_dir:
        folder = Path(train_dir)
        manifest = json.loads((folder / "adapter_manifest.json").read_text())
        history = [
            json.loads(line) for line in (folder / "train_log.jsonl").read_text().splitlines() if line
        ]
        if history[-1]["step"] != manifest["steps"]:
            raise ValueError("Training manifest and log disagree")
        digest = bundle["fusion"].get("sha256", {}).get("adapter")
        if digest and digest != manifest["sha256"]:
            raise ValueError("Evaluation and training refer to different adapters")
        bundle["audit"]["training"] = dict(
            steps=manifest["steps"],
            trainable_params=manifest["trainable_params"],
            total_params=manifest["total_params"],
            elapsed_seconds=manifest["elapsed_seconds"],
            sha256=manifest["sha256"],
            val_loss=history[0]["val_loss"],
            train_loss=history[-1]["train_loss"],
            peak_vram_gb=max(r.get("peak_vram_gb", 0) for r in history),
            tokens_per_sec=history[-1]["tokens_per_sec"],
        )
    return bundle


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GraphRequest(Request):
    ticker: str = Field(default="NVDA", min_length=1, max_length=16)
    cutoff_date: date = date(2025, 12, 31)


class CompareRequest(Request):
    sample_id: str | None = None
    ticker: str | None = None
    cutoff_date: date | None = None


class CommerceRequest(Request):
    domain: str = "fashion"
    cutoff_date: date = date(2025, 12, 31)
    days: int = Field(default=30, ge=21, le=365)


@app.get("/health")
def health():
    return {"status": "ok", "service": "MarketTime Agent"}


@app.get("/demo_data.json")
def dashboard():
    return data()


@app.get("/api/v1/metrics")
def metrics():
    bundle = data()
    return {
        "benchmarks": bundle["benchmarks"],
        "audit": bundle["audit"],
        "fusion": {k: v for k, v in bundle["fusion"].items() if k != "samples"},
    }


@app.post("/api/v1/event-graph/analyze")
def analyze(request: GraphRequest):
    bundle = data()
    ticker, day = request.ticker.upper(), request.cutoff_date.isoformat()
    asset = bundle["assets"].get(ticker)
    if not asset:
        raise HTTPException(404, "Unknown ticker")
    events = sorted((e for e in asset["events"] if e["date"] <= day), key=lambda e: e["date"], reverse=True)
    nodes, edges = [], []

    def node(key, label, kind, **extra):
        nodes.append({"id": key, "label": label, "type": kind, **extra})

    def edge(source, target, relation):
        edges.append(dict(source=source, target=target, relation=relation))

    node(ticker, ticker, "Ticker")
    node(asset["sector"], asset["sector"], "Sector")
    node(asset["etf"], asset["etf"], "ETF")
    edge(ticker, asset["sector"], "member_of")
    edge(asset["sector"], asset["etf"], "tracked_by")
    edge(asset["etf"], ticker, "holds")
    for peer in asset["peers"]:
        node(peer, peer, "Ticker")
        edge(peer, asset["sector"], "member_of")
        edge(ticker, peer, "peer")
    for e in events:
        node(e["id"], e["title"], "FilingEvent", date=e["date"])
        edge(ticker, e["id"], "filed")
        reaction = e["id"] + "-RX"
        node(reaction, f"{e['change']:+.2f}%", "Reaction", date=e["date"], impact=e["impact"])
        edge(e["id"], reaction, "observed")
    explanation = events[0]["analysis"] if events else "기준일 이전 공시가 없습니다."
    return dict(
        ticker=ticker,
        cutoff_date=day,
        nodes=nodes,
        edges=edges,
        events=events,
        explanation=explanation,
        model="EXAONE-4.0 MarketTime-Fusion",
        synthetic=bundle["synthetic"],
    )


@app.post("/api/v1/fusion/compare")
def compare(request: CompareRequest):
    report = data()["fusion"]
    sample = next(
        (
            s
            for s in report["samples"]
            if (request.sample_id is None or str(s["id"]) == request.sample_id)
            and (not request.ticker or s["ticker"] == request.ticker.upper())
            and (not request.cutoff_date or s["cutoff_date"] <= request.cutoff_date.isoformat())
        ),
        None,
    )
    if sample is None:
        raise HTTPException(404, "No matching sample")
    scores = {k: score_markettime_output(sample, sample[k]) for k in ("base", "adapter")}
    return dict(
        sample=sample,
        scores=scores,
        base=report["base"],
        adapter=report["adapter"],
        delta=report["delta"],
        ci95=report["ci95"],
        synthetic=report.get("synthetic", False),
    )


@app.post("/api/v1/commerce/analyze")
def commerce(request: CommerceRequest):
    try:
        return analyze_commerce(request.domain, request.cutoff_date.isoformat(), request.days)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
