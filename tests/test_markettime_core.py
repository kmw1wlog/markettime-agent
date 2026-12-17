"""End-to-end checks for TC-1. No network, GPU, or licensed feeds required."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markettime_agent import sha256, supervise
from markettime_agent import corpus_builder as cb, event_graph as eg, ts_benchmark as ts


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "markettime_agent.corpus_builder",
            "--out-dir",
            str(root),
            "--synthetic-smoke",
        ],
        check=True,
    )
    return root


def test_build_and_reproducibility(corpus, tmp_path):
    report = cb.audit_corpus(corpus)
    assert report["temporal_leakage"] == 0
    assert report["synthetic_smoke"] and len(report["sha256"]) == 10
    for name, digest in report["sha256"].items():
        assert sha256(corpus / name) == digest
    second = cb.build_corpus(out_dir=tmp_path, synthetic_smoke=True)
    assert report["sha256"] == second["sha256"]
    with pytest.raises(ValueError):
        cb.build_corpus(out_dir=tmp_path, synthetic_smoke=True, scale="full")
    with pytest.raises(FileNotFoundError):
        cb.build_corpus(tmp_path / "missing", tmp_path)


def test_temporal_splits(corpus):
    assert cb.split(["2023-12-31", "2024-01-01", "2024-09-30", "2024-10-01"]).tolist() == [0, 1, 1, 2]
    with np.load(corpus / "ts_tensors.npz") as z:
        assert tuple(z["features"]) == cb.FEATURES
        for k, s in enumerate(cb.SPLITS):
            x, y = z["X_" + s], z["y_" + s]
            assert x.shape == (z["N_" + s], 32, 10) and x.dtype == np.float32
            assert y.shape == (len(x), 4) and np.isfinite(y).all()
            assert (cb.split(z["cutoff_date_" + s]) == k).all()
            assert (cb.split(z["label_end_" + s]) == k).all()
    windows = pd.read_parquet(corpus / "event_windows.parquet")
    assert not windows.duplicated(["event_id", "ticker"]).any()
    assert windows.groupby("event_id").is_issuer.sum().eq(1).all()
    assert set(windows.market) == {"US", "KR"}
    assert (windows.pre_start < windows.price_date).all()
    assert (windows.price_date <= windows.published_date).all()
    assert (windows.published_date < windows.label_end).all()
    ops = pd.read_parquet(corpus / "commercetime_ops.parquet")
    assert {
        "gmv",
        "active_users",
        "inventory_turnover",
        "customer_churn",
        "campaign_event",
        "conversion_rate",
    } <= set(ops)
    assert ops.anomaly_label.nunique() == 2


def test_rolling_oracle_and_future_perturbation():
    p, _ = cb.synthetic()
    p = p[p.market == "US"].reset_index(drop=True)
    x, y, _, seq, _ = cb.features(p)
    i = 100
    r = p.ret.to_numpy()
    assert seq[i]
    np.testing.assert_allclose(x[i, 1], np.prod(1 + r[i - 4 : i + 1]) - 1, rtol=1e-6)
    np.testing.assert_allclose(x[i, 4], r[i - 19 : i + 1].std(), rtol=1e-6)
    np.testing.assert_allclose(y[i, 0], r[i + 1 : i + 21].std(), rtol=1e-6)
    future = p.date > p.date.iat[i]
    p.loc[future, "ret"] *= 2
    p.loc[future, "volume"] *= 3
    altered, labels, *_ = cb.features(p)
    np.testing.assert_allclose(x[~future & seq], altered[~future & seq], atol=1e-6)
    assert labels[i, 0] != y[i, 0]


@pytest.mark.parametrize("file", ["event_graph_edges", "multires_timeseries", "markettime_eval_bench"])
def test_audit_rejects_future_evidence(corpus, tmp_path, file):
    bad = shutil.copytree(corpus, tmp_path / "bad")
    if file == "markettime_eval_bench":
        path = bad / (file + ".jsonl")
        rows = path.read_text().splitlines()
        item = json.loads(rows[0])
        user = item["messages"][1]
        prompt = json.loads(user["content"])
        prompt["1-hop"]["observed_by"] = "2099-01-01"
        user["content"] = json.dumps(prompt)
        rows[0] = json.dumps(item)
        path.write_text("\n".join(rows))
    else:
        path = bad / (file + ".parquet")
        frame = pd.read_parquet(path)
        field = "published_date" if file == "event_graph_edges" else "label_end"
        frame.loc[0, field] = pd.Timestamp("2099-01-01")
        frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="future|crosses split"):
        cb.audit_corpus(bad)


def test_chats(corpus):
    seen = set()
    for path in cb.CHAT_FILES:
        lines = (corpus / path).read_text().splitlines()
        assert lines
        for line in lines:
            row = json.loads(line)
            assert row["event_id"] not in seen
            seen.add(row["event_id"])
            prompt, answer = [json.loads(m["content"]) for m in row["messages"][1:]]
            assert row["cutoff_date"] == prompt["Cutoff Date"] == answer["cutoff_date"]
            assert set(prompt["Multi-Res TimeSeries"]) == set(cb.FEATURES)
            assert answer["graph_neighbors_cited"] == [
                prompt["1-hop"]["peer"],
                prompt["2-hop"]["sector ETF/index"],
            ]
            assert answer["evidence_events_cited"] == [e["event_id"] for e in prompt["filing_events"]]
            assert answer["disclaimer"] == cb.DISCLAIMER
            assert answer["event_impact_direction"] in {"LOW_IMPACT", "VOL_EXPANSION", "SHOCK"}
            if path == cb.CHAT_FILES[-1]:
                assert "2024-10-01" <= answer["cutoff_date"] <= "2025-12-31"


@pytest.mark.parametrize("model", ts.MODELS.values())
def test_forward_backward(model):
    torch.set_num_threads(2)
    x = torch.randn(4, 32, 10, requires_grad=True)
    y = torch.tensor([[0.02, 2, 1, -0.01]] * 4)
    net = model()
    pred = net(x)
    assert pred.shape == (4, 8)
    ts.risk_loss(pred, y).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_graph_attention_and_isolation(corpus):
    dst = torch.tensor([0, 1, 0, 1, 0])
    scores = torch.randn(5, 4) * 100
    weights = eg.scatter_softmax(scores, dst, 3)
    for i in (0, 1):
        torch.testing.assert_close(weights[dst == i], scores[dst == i].softmax(0))
    with np.load(corpus / "graph_tensors.npz") as g:
        x = torch.from_numpy(g["x"])
        edges, types = torch.from_numpy(g["edge_index"]), torch.from_numpy(g["edge_type"])
        assert set(types.tolist()) == set(range(4))
        assert (g["edge_date"] <= g["cutoff_date"][g["edge_index"][1] // 5]).all()
        assert (g["cutoff_date"][g["test_mask"]] >= np.datetime64("2024-10-01")).all()
        assert (sum(g[s + "_mask"].astype(int) for s in cb.SPLITS) == 1).all()
        net = eg.MarketTimeGAT()
        h = net(x, edges, types)
        h[::5].sum().backward()
        assert all(layer.kv.grad.abs().sum() > 0 for layer in net.layers)
        x[5:] += 100
        torch.testing.assert_close(net(x, edges, types)[:5], h[:5])


@pytest.mark.parametrize("module,report_file", [(ts, "ts_benchmark"), (eg, "event_graph")])
def test_two_epoch_benchmark(corpus, tmp_path, module, report_file):
    result = module.run_benchmark(corpus, tmp_path, 2, 32, "cpu")
    report = json.loads((tmp_path / (report_file + "_report.json")).read_text())
    assert report["epochs"] == 2 and report["synthetic_smoke"]
    assert report["models"] == result["models"]
    expected = (
        set(ts.MODELS) | {"ewma_logistic"} if module is ts else {"markettime_gat", "graph_free_mlp"}
    )
    assert set(report["models"]) == expected
    history = (tmp_path / (report_file + "_history.jsonl")).read_text().splitlines()
    assert len(history) == (6 if module is ts else 4)
    for name, metrics in report["models"].items():
        assert metrics["test_samples"] == report["split_counts"]["test"]
        assert 0 <= metrics["macro_f1"] <= 1 and 0 <= metrics["brier"] <= 1
        assert 0 <= metrics["auroc"] <= 1
        assert metrics["latency_ms"] > 0 and metrics["samples_per_sec"] > 0
        if module is ts:
            assert -1 <= metrics["spearman"] <= 1
        if name != "ewma_logistic":
            assert sha256(tmp_path / metrics["weights"]) == metrics["sha256"]
            assert metrics["best_epoch"] in (1, 2)
            assert [json.loads(r)["epoch"] for r in history if json.loads(r)["model"] == name] == [1, 2]
    if module is eg:
        assert report["node_count"] == report["event_count"] * 5 and report["edge_count"] > 0
        resumed = module.run_benchmark(corpus, tmp_path, 2, 32, "cpu")
        assert resumed["history_sha256"] == report["history_sha256"]


def test_killed_worker_restarts(tmp_path):
    flag = tmp_path / "attempt"
    child = """import os, signal, sys
from pathlib import Path
flag = Path(sys.argv[1])
if not flag.exists():
    flag.write_text(str(os.getpid()))
    os.kill(os.getpid(), signal.SIGKILL)
assert int(flag.read_text()) != os.getpid()
flag.write_text('recovered')
"""
    assert supervise([sys.executable, "-c", child, str(flag)]) == 0
    assert flag.read_text() == "recovered"


def test_real_input_schemas_and_weekend(tmp_path):
    prices, filings = cb.synthetic()
    root = tmp_path / "data"
    us = prices.loc[prices.market == "US"].copy()
    kr = prices.loc[prices.market == "KR"].copy()
    for folder in ["wrds-us-daily", "us-secd-20261122", "wrds-kr-daily"]:
        (root / folder).mkdir(parents=True)
    us.to_parquet(root / "wrds-us-daily" / "all.parquet", index=False)
    kr.rename(columns={"ticker": "symbol"}).to_parquet(
        root / "wrds-kr-daily" / "all.parquet", index=False
    )
    sec = us[["ticker", "permno"]].drop_duplicates()
    names = sec.assign(
        namedt=pd.Timestamp("2020-01-01"),
        nameendt=pd.Timestamp("2025-12-31"),
        siccd=np.where(sec.permno < 4, 3610, 1311),
    )
    names.to_parquet(root / "us-company-names.parquet", index=False)
    sec.assign(gvkey=sec.ticker, tic=sec.ticker, iid="01", excntry="USA").to_parquet(
        root / "us-security.parquet", index=False
    )
    f = filings[filings.market == "US"].rename(
        columns={"period_end": "datadate", "published_date": "rdq", "ticker": "gvkey"}
    )
    f.loc[f.rdq.dt.weekday == 4, "rdq"] += pd.Timedelta(days=1)
    f.to_parquet(root / "us-secd-20261122" / "fundq.parquet", index=False)
    krf = filings[filings.market == "KR"].rename(
        columns={"ticker": "symbol", "published_date": "published"}
    )
    krf["period_month"] = krf.period_end.dt.strftime("%Y-%m")
    krf[["symbol", "published", "period_month", "evidence"]].to_csv(root / "kr-filings.csv", index=False)
    krf.head(5).assign(eps=100).to_parquet(root / "dart-quarterly-eps-test.parquet", index=False)
    out = tmp_path / "result"
    report = cb.build_corpus(root, out)
    assert report["synthetic_smoke"] is False
    assert set(report["issuer_by_source"]) == {"WRDS_FUNDQ", "OPENDART", "OPENDART_EPS"}
    w = pd.read_parquet(out / "event_windows.parquet")
    assert (w.price_date < w.published_date).any()
    assert (w.published_date == w.cutoff_date).all()
    assert set(w.loc[w.market == "US", "sector_id"]) == {0, 7}
    assert len(cb.WINDOW) == 26 and w[list(cb.WINDOW)].notna().all().all()


def test_modified_tensor_cannot_train(corpus, tmp_path):
    bad = shutil.copytree(corpus, tmp_path / "corrupt")
    with (bad / "ts_tensors.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="modified"):
        ts.run_benchmark(bad, tmp_path, 1, 32, "cpu")
    with pytest.raises(ValueError, match="SHA-256"):
        cb.audit_corpus(bad)
