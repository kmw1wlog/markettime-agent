"""TC-1 out-of-time benchmark. Use --devices 0,1,2 for concurrent model runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import run_cli, sha256, write_json
from .corpus_builder import SPLITS, TARGETS, FEATURES, split

SEED = 263
HISTORY_LOCK = threading.Lock()


class RiskHeads(nn.Module):
    """Output columns: post-vol, regime logits, impact logits, abnormal return."""

    def __init__(self, width):
        super().__init__()
        self.regression = nn.Linear(width, 2)
        self.regime = nn.Linear(width, 3)
        self.impact = nn.Linear(width, 3)

    def forward(self, h):
        r = self.regression(h)
        return torch.cat(
            [F.softplus(r[:, :1]) * 0.02, self.regime(h), self.impact(h), r[:, 1:] * 0.05], dim=1
        )


def encoder(d, heads):
    block = nn.TransformerEncoderLayer(
        d, heads, 3 * d, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(d), enable_nested_tensor=False)


class PatchTST(nn.Module):
    """Channel-independent shared patch encoder (Nie et al., 2023)."""

    def __init__(self, n_features=10, d_model=32, n_heads=4, patch_len=4, stride=2, seq_len=32):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.embed = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(0.02 * torch.randn(1, 1 + (seq_len - patch_len) // stride, d_model))
        self.encoder = encoder(d_model, n_heads)
        self.head = RiskHeads(n_features * d_model)

    def forward(self, x):
        patches = x.transpose(1, 2).unfold(-1, self.patch_len, self.stride)
        h = self.embed(patches.flatten(0, 1))
        h = self.encoder(h + self.position.to(h.dtype))
        return self.head(h.mean(dim=1).reshape(len(x), -1))


class GRN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width), nn.ELU(), nn.Linear(width, width * 2), nn.GLU()
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.net(x))


class VariableSelectionNetwork(nn.Module):
    def __init__(self, features, d):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(features, d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(features, d))
        self.transform = GRN(d)
        self.gate = nn.Sequential(nn.Linear(features, d), GRN(d), nn.Linear(d, features), nn.Softmax(-1))

    def forward(self, x):
        v = self.transform(x.unsqueeze(-1) * self.weight + self.bias)
        return (self.gate(x).unsqueeze(-1) * v).sum(dim=-2)


class InterpretableAttention(nn.Module):
    """TFT shared values and averaged attention heads (Lim et al., 2021)."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qk = nn.Linear(d, 2 * d)
        self.value = nn.Linear(d, d // heads)
        self.out = nn.Linear(d // heads, d)

    def forward(self, x):
        b, t, _ = x.shape
        q, k = self.qk(x).reshape(b, t, 2, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        v = self.value(x).unsqueeze(1).expand(-1, self.heads, -1, -1)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(att.mean(1))


class TFT(nn.Module):
    def __init__(self, n_features=10, d_model=32, n_heads=4):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_features, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.local = GRN(d_model)
        self.attention = InterpretableAttention(d_model, n_heads)
        self.fusion = GRN(d_model)
        self.head = RiskHeads(d_model)

    def forward(self, x):
        v = self.vsn(x)
        seq, _ = self.lstm(v)
        h = self.local(v + seq)
        return self.head(self.fusion(h + self.attention(h))[:, -1])


class MarketTimeMultiscale(nn.Module):
    def __init__(self, n_features=10, d_model=32, n_heads=4):
        super().__init__()
        self.stems = nn.ModuleList([nn.Conv1d(n_features - 3, d_model, k) for k in (3, 5, 9)])
        self.combine = nn.Linear(3 * d_model, d_model)
        self.sector = nn.Sequential(nn.Linear(3, 2 * d_model), nn.GLU(), GRN(d_model))
        self.encoder = encoder(d_model, n_heads)
        self.fusion = GRN(2 * d_model)
        self.head = RiskHeads(2 * d_model)

    def forward(self, x):
        series = x[:, :, :-3].transpose(1, 2)
        h = torch.cat([conv(F.pad(series, (conv.kernel_size[0] - 1, 0))) for conv in self.stems], dim=1)
        h = self.encoder(self.combine(F.gelu(h.transpose(1, 2))))
        context = self.sector(x[:, :, -3:])
        return self.head(self.fusion(torch.cat([h[:, -1], context.mean(1)], dim=1)))


MODELS = {"patchtst": PatchTST, "tft": TFT, "multiscale": MarketTimeMultiscale}


def risk_loss(pred, y):
    return (
        F.cross_entropy(pred[:, 1:4], y[:, 1].long())
        + F.cross_entropy(pred[:, 4:7], y[:, 2].long())
        + F.smooth_l1_loss(pred[:, 0] / 0.02, y[:, 0] / 0.02)
        + F.smooth_l1_loss(pred[:, 7] / 0.05, y[:, 3] / 0.05)
    )


def classification(y, prob, labels, predicted):
    auc = float(roc_auc_score(y, prob)) if np.unique(y).size > 1 else None
    return dict(
        auroc=auc,
        brier=float(np.mean((y - prob) ** 2)),
        macro_f1=float(f1_score(labels, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
    )


def risk_metrics(y, logits):
    prob = torch.from_numpy(logits[:, 1:4]).softmax(1).numpy()
    result = classification(y[:, 1] == 2, prob[:, 2], y[:, 2], logits[:, 4:7].argmax(1))
    result["regime_macro_f1"] = float(
        f1_score(y[:, 1], prob.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    )
    for name, i, j in [("spearman", 0, 0), ("abnormal_ret_spearman", 3, 7)]:
        value = None
        if np.ptp(y[:, i]) and np.ptp(logits[:, j]):
            value = float(spearmanr(y[:, i], logits[:, j]).statistic)
        result[name] = value
    return result


def device_for(name, synthetic):
    if name == "auto":
        name = "cpu" if synthetic else "cuda:0"
        if not synthetic and not torch.cuda.is_available():
            raise RuntimeError("Real-data neural benchmarks require a BF16 GPU")
    dev = torch.device("cuda:" + name if name.isnumeric() else name)
    if dev.type == "cuda":
        dev = torch.device("cuda", dev.index or 0)
        torch.cuda.set_device(dev)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16-capable CUDA device required")
        if "4050" in torch.cuda.get_device_name(dev):
            raise RuntimeError("RTX 4050 is reserved")
    elif not synthetic:
        raise RuntimeError("Real-data neural benchmarks require a BF16 GPU")
    else:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    return dev


def device_info(dev):
    info = dict(device=str(dev), torch=str(torch.__version__), precision="float32")
    if dev.type == "cuda":
        info.update(
            name=torch.cuda.get_device_name(dev),
            precision="bf16",
            cuda=torch.version.cuda,
            peak_vram_bytes=torch.cuda.max_memory_allocated(dev),
            total_vram_bytes=torch.cuda.get_device_properties(dev).total_memory,
        )
    return info


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def verify_input(corpus, filename):
    manifest = json.loads((corpus / "corpus_manifest.json").read_text())
    digest = sha256(corpus / filename)
    if manifest["temporal_leakage"] or digest != manifest["sha256"][filename]:
        raise ValueError("unaudited or modified benchmark data")
    return manifest["synthetic_smoke"], digest


def train_model(
    model,
    name,
    dev,
    labels,
    forward_batch,
    loss_fn,
    metrics,
    epochs,
    batch_size,
    out,
    weights,
    history,
    digest,
):
    """Shared optimization and validation-only selection for the two benchmarks."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    start = perf_counter()
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=dev.type == "cuda")
    state = out / (name + "_resume.pt")
    signature = (
        digest,
        name,
        batch_size,
        epochs,
        SEED,
        str(dev),
        sha256(__file__),
        sha256(Path(__file__).with_name("event_graph.py"))
        if name in ("markettime_gat", "graph_free_mlp")
        else None,
    )
    first, best, chosen = 0, float("inf"), 0
    rows = []

    def flush_history():
        # Checkpoints own their epoch records. Replaying them repairs a kill
        # between checkpoint commit and log update, even with concurrent GPUs.
        with HISTORY_LOCK:
            other = []
            if history.exists():
                other = [
                    line
                    for line in history.read_text().splitlines()
                    if json.loads(line)["model"] != name
                ]
            tmp_history = history.with_suffix(".tmp")
            tmp_history.write_text(
                "".join(
                    line + "\n" for line in other + [json.dumps(row, allow_nan=False) for row in rows]
                )
            )
            tmp_history.replace(history)

    if state.exists():
        saved = torch.load(state, map_location=dev, weights_only=True)
        if (
            tuple(saved["signature"]) == signature
            and weights.exists()
            and saved.get("weights_sha256") == sha256(weights)
        ):
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            first, best, chosen = saved["epoch"], saved["best"], saved["chosen"]
            rows = saved["history"]
            flush_history()

    def epoch_step(s, epoch):
        train = s == "train"
        model.train(train)
        n = len(labels[s])
        ids = torch.arange(n, device=dev)
        if train:
            rng = torch.Generator(device=dev).manual_seed(SEED + epoch)
            ids = torch.randperm(n, generator=rng, device=dev)
        total = torch.zeros((), device=dev)
        outputs = []
        sync(dev)
        t = perf_counter()
        with torch.set_grad_enabled(train):
            for idx in ids.split(batch_size):
                if train:
                    opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pred = forward_batch(model, s, idx)
                pred = pred.float()
                loss = loss_fn(pred, labels[s][idx])
                if train:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                if s == "test":
                    outputs.append(pred)
                total += loss.detach() * len(idx)
        sync(dev)
        dt = perf_counter() - t
        if not torch.isfinite(total):
            raise FloatingPointError(f"nonfinite {name} {s} loss")
        return total.item() / n, dt, outputs

    for epoch in range(first + 1, epochs + 1):
        if dev.type == "cuda":
            torch.cuda.manual_seed(SEED + epoch)
        else:
            torch.manual_seed(SEED + epoch)
        train_loss, elapsed, _ = epoch_step("train", epoch)
        val_loss, val_time, _ = epoch_step("val", epoch)
        if val_loss < best:
            best, chosen = val_loss, epoch
            tmp = weights.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(weights)
        row = dict(
            model=name,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_seconds=elapsed,
            validation_seconds=val_time,
            samples_per_sec=len(labels["train"]) / elapsed,
            best_epoch=chosen,
        )
        rows.append(row)
        tmp = state.with_suffix(".tmp")
        torch.save(
            dict(
                signature=signature,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                best=best,
                chosen=chosen,
                history=rows,
                weights_sha256=sha256(weights),
            ),
            tmp,
        )
        tmp.replace(state)
        flush_history()
    model.load_state_dict(torch.load(weights, map_location=dev, weights_only=True))
    test_loss, dt, pred = epoch_step("test", chosen)
    y = labels["test"].cpu().numpy()
    result = metrics(y, torch.cat(pred).cpu().numpy())
    result.update(
        best_epoch=chosen,
        val_loss=best,
        test_loss=test_loss,
        test_samples=len(y),
        latency_ms=1000 * dt / len(y),
        samples_per_sec=len(y) / dt,
        elapsed_seconds=perf_counter() - start,
        gpu=device_info(dev),
        weights=weights.name,
        sha256=sha256(weights),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    return result


def classical(arrays):
    """EWMA of squared returns plus trailing features. Train-only scaler and fits."""
    start = perf_counter()
    weights = 0.94 ** np.arange(31, -1, -1)

    def design(x):
        vol = np.sqrt((x[:, :, 0] ** 2) @ (weights / weights.sum()))
        return np.column_stack([vol, x[:, -1]])

    x, y = arrays["train"]
    scale = StandardScaler()
    train = scale.fit_transform(design(x))
    ridge = Ridge().fit(train, y[:, [0, 3]])
    classifiers = []
    for c in [1, 2]:
        if np.unique(y[:, c]).size == 1:
            classifiers.append(int(y[0, c]))
        else:
            classifiers.append(LogisticRegression(max_iter=300).fit(train, y[:, c]))
    t = perf_counter()
    x, y = arrays["test"]
    test = scale.transform(design(x))
    pred = np.full((len(y), 8), -100.0, dtype=np.float32)
    pred[:, [0, 7]] = ridge.predict(test)
    for off, clf in zip([1, 4], classifiers):
        if isinstance(clf, int):
            pred[:, off + clf] = 0
        else:
            pred[:, off + clf.classes_.astype(int)] = np.log(clf.predict_proba(test).clip(1e-30))
    dt = perf_counter() - t
    return dict(
        **risk_metrics(y, pred),
        elapsed_seconds=perf_counter() - start,
        latency_ms=dt * 1000 / len(y),
        samples_per_sec=len(y) / dt,
        test_samples=len(y),
    )


def run_benchmark(corpus_dir, out_dir, epochs=20, batch_size=512, devices="auto"):
    corpus, out = Path(corpus_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    synthetic, digest = verify_input(corpus, "ts_tensors.npz")
    torch.manual_seed(SEED)
    names = devices.split(",")
    devs = [device_for(name.strip(), synthetic) for name in names]
    if len(set(devs)) != len(devs):
        raise ValueError("duplicate devices")
    with np.load(corpus / "ts_tensors.npz") as z:
        if tuple(z["features"]) != FEATURES or tuple(z["targets"]) != TARGETS:
            raise ValueError("unexpected feature or target order")
        arrays = {}
        for k, s in enumerate(SPLITS):
            if not np.all((split(z["cutoff_date_" + s]) == k) & (split(z["label_end_" + s]) == k)):
                raise ValueError("invalid temporal split")
            arrays[s] = z["X_" + s], z["y_" + s]
    history = out / "ts_benchmark_history.jsonl"
    networks = {name: cls() for name, cls in MODELS.items()}
    results = {"ewma_logistic": classical(arrays)}

    def job(i):
        dev = devs[i]
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        xs = {s: torch.as_tensor(a[0], device=dev) for s, a in arrays.items()}
        labels = {s: torch.as_tensor(a[1], device=dev) for s, a in arrays.items()}
        mean, std = xs["train"].mean((0, 1)), xs["train"].std((0, 1)).clamp_min(1e-6)

        def forward(model, s, idx):
            return model(((xs[s][idx] - mean) / std).clamp(-10, 10))

        result = {}
        for name in list(MODELS)[i :: len(devs)]:
            result[name] = train_model(
                networks[name],
                name,
                dev,
                labels,
                forward,
                risk_loss,
                risk_metrics,
                epochs,
                batch_size,
                out,
                out / (name + "_best.pt"),
                history,
                digest,
            )
            result[name].update(train_mean=mean.tolist(), train_std=std.tolist())
        return result

    with ThreadPoolExecutor(max_workers=len(devs)) as pool:
        for result in pool.map(job, range(min(len(devs), len(MODELS)))):
            results.update(result)
    report = dict(
        models=results,
        epochs=epochs,
        seed=SEED,
        synthetic_smoke=synthetic,
        split_counts={s: len(a[0]) for s, a in arrays.items()},
        batch_size=batch_size,
        tensor_sha256=digest,
        history_sha256=sha256(history),
        metrics={
            "auroc": "stress vs rest",
            "brier": "stress probability",
            "macro_f1": "event impact",
            "spearman": "post_vol_20d",
            "latency_ms": "mean per sample incl. loss",
        },
    )
    write_json(out / "ts_benchmark_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--devices", "--device", default="auto")
    run_cli(
        "markettime_agent.ts_benchmark",
        parser,
        lambda a: run_benchmark(a.corpus_dir, a.out_dir, a.epochs, a.batch_size, a.devices),
    )


if __name__ == "__main__":
    main()
