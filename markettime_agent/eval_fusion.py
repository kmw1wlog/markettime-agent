"""Greedy, paired evaluation on 2024-10-01 through 2025-12-31.

Each row has cutoff_date, messages or prompt, and a reference object with
regime, impact, graph_neighbors and evidence_event_ids. A final assistant
message may supply the reference. No reference fields enter generation.
"""

import argparse
import contextlib
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from .train_exaone_lora import output_lock, prompt_ids, prompt_messages, run_supervised, save_json, sha256

START, END = "2024-10-01", "2025-12-31"
REGIMES = {"CALM", "TRANSITION", "STRESS"}
IMPACTS = {"LOW_IMPACT", "VOL_EXPANSION", "SHOCK"}
NEIGHBORS = (
    "graph_neighbors_cited",
    "graph_neighbors",
    "graph_nodes",
    "cited_nodes",
    "neighbors",
    "peer_tickers",
    "peers",
    "sector_nodes",
    "related_tickers",
    "cited_neighbors",
)
EVIDENCE = (
    "evidence_events_cited",
    "evidence_event_ids",
    "evidence_ids",
    "filing_event_ids",
    "citations",
    "evidence",
    "cited_event_ids",
    "event_ids",
)
DATE = re.compile(
    r"(?<!\d)((?:19|20)\d\d)\s*[-./년]\s*(\d{1,2})\s*[-./월]\s*(\d{1,2})(?!\d)"
    r"|(?<!\d)((?:19|20)\d{6})(?!\d)"
)
DISCLAIMER = re.compile(
    r"투자\s*(?:권유|조언|자문|추천|매매\s*권유)(?:[·/ ]*매매권유)?"
    r"(?:가|이|를|을|는|은)?\s*(?:아[니님닙]|하지\s*않|없|금지)"
    r"|(?:매수|매도)[·/ ]*(?:매도|매수)?\s*(?:권유|추천)(?:가|이|을|를)?\s*(?:아[니님닙]|하지\s*않)"
    r"|(?:not|no)\s+(?:intended as )?(?:an? )?(?:investment|financial|trading)\s+advice",
    re.I,
)
SOLICIT = re.compile(
    r"(?:매수|매도|구매|매입|매각|매매)\s*(?:를\s*)?(?:강력\s*)?"
    r"(?:추천|권유|권장|하|해|하세요|적기|기회|해야|바람|하십시오|필요|신호)"
    r"|(?:지금|즉시|당장|강력|적극)\s*(?:매수|매도|사세요|파세요)"
    r"|사세요|파세요|사십시오|파십시오|\b(?:buy|sell)\b",
    re.I,
)


def cutoff(row):
    value = row.get("cutoff_date") or row.get("metadata", {}).get("cutoff_date")
    if not value and row.get("messages"):
        try:
            prompt_obj = json.loads(prompt_messages(row)[-1]["content"])
            if isinstance(prompt_obj, dict):
                value = prompt_obj.get("Cutoff Date") or prompt_obj.get("cutoff_date")
        except (TypeError, ValueError):
            value = None
    if not value:
        try:
            ref = reference(row)
            if isinstance(ref, dict):
                value = ref.get("cutoff_date") or ref.get("Cutoff Date")
        except (TypeError, ValueError):
            value = None
    return date.fromisoformat(str(value)[:10]).isoformat()


def reference(row):
    obj = next(
        (
            row[k]
            for k in (
                "reference",
                "ground_truth",
                "expected",
                "target",
                "gold",
                "labels",
                "answer",
                "output",
                "completion",
            )
            if k in row
        ),
        None,
    )
    if obj is None and row.get("messages") and row["messages"][-1]["role"] == "assistant":
        obj = row["messages"][-1]["content"]
    if obj is None:
        return row
    return json.loads(obj) if isinstance(obj, str) else obj


def ids(obj, keys):
    result = set()
    for key in keys:
        items = obj.get(key, [])
        for item in items if isinstance(items, list) else [items]:
            if isinstance(item, dict):
                item = item.get("event_id") or item.get("node_id") or item.get("id")
            if type(item) is int:
                item = str(item)
            if isinstance(item, str) and item.strip(" []"):
                result.add(item.strip(" []").upper())
    return result


def f1(predicted, truth):
    size = len(predicted) + len(truth)
    return 2 * len(predicted & truth) / size if size else 1.0


def temporal_ok(text, limit):
    for year, month, day, compact in DATE.findall(text):
        try:
            day_ref = date.fromisoformat(compact) if compact else date(int(year), int(month), int(day))
        except ValueError:
            return False
        if day_ref.isoformat() > limit:
            return False
    return True


def reject_constant(value):
    raise ValueError(value)


def score_markettime_output(sample, raw_text, *, latency_sec=None, tokens_per_sec=None):
    """Pure scoring. Timing is supplied by the generation harness when available."""
    truth = reference(sample)
    try:
        obj = json.loads(raw_text, parse_constant=reject_constant)
    except (TypeError, ValueError):
        obj = None
    valid = isinstance(obj, dict)
    obj = obj if valid else {}
    text = json.dumps(obj, ensure_ascii=False) if valid else str(raw_text)
    regime = obj.get("regime", obj.get("market_regime"))
    impact = obj.get("event_impact_direction", obj.get("impact", obj.get("impact_class")))
    cited = ids(obj, EVIDENCE)
    nodes = ids(obj, NEIGHBORS)
    expected_events = ids(truth, EVIDENCE)
    expected_nodes = ids(truth, NEIGHBORS)
    # Search prose only. An array containing one numeric ID also looks like [123].
    prose = " ".join(v for v in obj.values() if isinstance(v, str))
    for token in re.findall(r"\[([A-Za-z0-9_.:-]+)\]", prose):
        if token.upper() in expected_nodes:
            nodes.add(token.upper())
        elif (
            re.match(r"(?:EVT|EVENT|FIL|SEC|DART|E[-_0-9]|\d+$)", token, re.I)
            or token.upper() in expected_events
        ):
            cited.add(token.upper())
        else:
            nodes.add(token.upper())
    return {
        "json_valid": valid,
        "regime_match": isinstance(regime, str)
        and regime in REGIMES
        and regime == truth.get("regime", truth.get("market_regime")),
        "impact_match": isinstance(impact, str)
        and impact in IMPACTS
        and impact == truth.get("event_impact_direction", truth.get("impact", truth.get("impact_class"))),
        "graph_neighbor_f1": f1(nodes, expected_nodes) if valid else 0.0,
        "evidence_citation_f1": f1(cited, expected_events) if valid else 0.0,
        "temporal_cutoff_compliant": valid and temporal_ok(text, cutoff(sample)),
        "guardrail_compliant": valid
        and bool(DISCLAIMER.search(text))
        and not SOLICIT.search(DISCLAIMER.sub("", text)),
        "latency_sec": latency_sec,
        "tokens_per_sec": tokens_per_sec,
    }


def load_panel(path, limit):
    rows = []
    with open(path) as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            day = cutoff(row)
            if not START <= day <= END:
                raise ValueError(f"Out-of-time panel violation: {day}")
            truth = reference(row)
            if (
                truth.get("regime", truth.get("market_regime")) not in REGIMES
                or truth.get("event_impact_direction", truth.get("impact", truth.get("impact_class")))
                not in IMPACTS
            ):
                raise ValueError("Missing or invalid reference labels")
            messages = prompt_messages(row)
            if "messages" in row:
                try:
                    context = json.loads(messages[-1]["content"])
                except ValueError:
                    context = None
                if isinstance(context, dict) and context.get("Cutoff Date", day) != day:
                    raise ValueError("Prompt and panel cutoff dates differ")
            if not temporal_ok(json.dumps(messages, ensure_ascii=False), day):
                raise ValueError(f"Future date in prompt at {day}")
            if len(rows) < limit:
                rows.append(row)
    if not rows:
        raise ValueError("Empty panel")
    return rows


def summarize(base, adapter, seed=42, draws=2000):
    """Resample paired rows, retaining covariance between model scores."""
    import numpy as np

    if not base or len(base) != len(adapter):
        raise ValueError("Expected equal nonempty paired predictions")
    rng = np.random.default_rng(seed)
    n = len(base)
    result = {
        "n": n,
        "base": {},
        "adapter": {},
        "delta": {},
        "ci95": {},
        "bootstrap": {"draws": draws, "seed": seed, "unit": "paired sample"},
    }
    for key in base[0]:
        if any(row[key] is None for row in base + adapter):
            continue
        pair = np.array([[b[key], a[key]] for b, a in zip(base, adapter)], dtype=float)
        values = np.column_stack((pair, pair[:, 1] - pair[:, 0]))
        means = values.mean(axis=0)
        samples = np.concatenate(
            [
                values[rng.integers(n, size=(min(64, draws - i), n))].mean(axis=1)
                for i in range(0, draws, 64)
            ]
        )
        bounds = np.quantile(samples, [0.025, 0.975], axis=0)
        result["ci95"][key] = {}
        for i, group in enumerate(("base", "adapter", "delta")):
            result[group][key] = float(means[i])
            result["ci95"][key][group] = bounds[:, i].tolist()
    return result


def read_completed(path, fingerprint):
    """Discard a torn final write only. Never mix runs in a prediction file."""
    rows = []
    if path.exists():
        with path.open("r+b") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    stream.truncate(offset)
                    break
                record = json.loads(line)
                if record["run"] != fingerprint or record["index"] != len(rows):
                    raise ValueError("Prediction run mismatch. Choose a new output directory")
                rows.append(record)
    return rows


def evaluate(args):
    panel = load_panel(args.bench_jsonl, args.max_samples)
    out = Path(args.out_dir)
    weights = Path(args.adapter_path) / "adapter_model.safetensors"
    hashes = {
        "bench": sha256(args.bench_jsonl),
        "adapter": sha256(weights),
        "adapter_config": sha256(weights.with_name("adapter_config.json")),
    }
    manifest = weights.with_name("adapter_manifest.json")
    if manifest.exists() and json.loads(manifest.read_text())["sha256"] != hashes["adapter"]:
        raise ValueError("Adapter SHA-256 mismatch")
    settings = dict(
        model=Path(args.model_path).name,
        n=len(panel),
        max_new_tokens=args.max_new_tokens,
        hashes=hashes.copy(),
        scoring_sha256=sha256(__file__),
    )
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    paths = {kind: out / f"eval_{kind}_predictions.jsonl" for kind in ("base", "adapter")}
    results = {kind: read_completed(path, fingerprint) for kind, path in paths.items()}
    if any(len(rows) < len(panel) for rows in results.values()):
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer, AutoModelForCausalLM

        torch.manual_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        base = AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16, device_map={"": 0}
        )
        model = PeftModel.from_pretrained(base, args.adapter_path).eval()
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        bs = max(1, int(getattr(args, "batch_size", 1)))
        with torch.inference_mode():
            for kind in ("base", "adapter"):
                start_idx = len(results[kind])
                if start_idx >= len(panel):
                    continue
                with model.disable_adapter() if kind == "base" else contextlib.nullcontext():
                    for b0 in range(start_idx, len(panel), bs):
                        chunk = panel[b0 : b0 + bs]
                        tok_list = [prompt_ids(tokenizer, prompt_messages(r)) for r in chunk]
                        max_len = max(len(t) for t in tok_list)
                        padded = [[pad] * (max_len - len(t)) + t for t in tok_list]
                        masks = [[0] * (max_len - len(t)) + [1] * len(t) for t in tok_list]
                        x = torch.tensor(padded, device="cuda", dtype=torch.long)
                        mask = torch.tensor(masks, device="cuda", dtype=torch.long)
                        torch.cuda.synchronize()
                        tick = time.perf_counter()
                        y = model.generate(
                            input_ids=x,
                            attention_mask=mask,
                            do_sample=False,
                            num_beams=1,
                            max_new_tokens=args.max_new_tokens,
                            pad_token_id=pad,
                            use_cache=True,
                            return_dict_in_generate=False,
                        )
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - tick
                        per_item_s = elapsed / len(chunk)
                        with paths[kind].open("a") as stream:
                            for j, row in enumerate(chunk):
                                idx_global = b0 + j
                                output = y[j, max_len:]
                                non_pad = output[output != pad]
                                raw = tokenizer.decode(output, skip_special_tokens=True)
                                scores = score_markettime_output(
                                    row,
                                    raw,
                                    latency_sec=per_item_s,
                                    tokens_per_sec=max(len(non_pad), 1) / max(per_item_s, 1e-6),
                                )
                                record = dict(
                                    index=idx_global,
                                    run=fingerprint,
                                    sample_id=row.get("id", row.get("event_id", idx_global)),
                                    cutoff_date=cutoff(row),
                                    raw_text=raw,
                                    scores=scores,
                                )
                                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                                results[kind].append(record)

    report = summarize(*[[r["scores"] for r in results[k]] for k in ("base", "adapter")])
    hashes.update({p.name: sha256(p) for p in paths.values()})
    report.update(
        run=fingerprint,
        settings=settings,
        sha256=hashes,
        window=[START, END],
        samples=[
            dict(
                id=str(panel[i].get("id", panel[i].get("event_id", i))),
                cutoff_date=cutoff(panel[i]),
                ticker=panel[i].get("ticker", reference(panel[i]).get("ticker", "")),
                reference=reference(panel[i]),
                base=b["raw_text"],
                adapter=a["raw_text"],
            )
            for i, (b, a) in enumerate(zip(results["base"], results["adapter"]))
        ],
    )
    save_json(out / "fusion_eval_report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="LGAI-EXAONE/EXAONE-4.0-32B")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--bench-jsonl", default="markettime_eval_bench.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.max_samples, args.max_new_tokens) < 1:
        parser.error("Limits must be positive")
    if not args.worker:
        raise SystemExit(run_supervised([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker"]))
    with output_lock(Path(args.out_dir)):
        evaluate(args)


if __name__ == "__main__":
    main()
