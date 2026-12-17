"""Temporal attention over disjoint as-of snapshots, using only PyTorch kernels."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import run_cli, write_json, sha256
from .corpus_builder import RELATIONS, SPLITS, split
from .ts_benchmark import SEED, classification, device_for, device_info, train_model, verify_input


def scatter_softmax(scores, dst, n):
    """Normalize independently for each destination and head, accumulating in FP32."""
    scores = scores.float()
    index = dst[:, None].expand_as(scores)
    maxima = scores.new_full((n, scores.shape[1]), -torch.inf)
    maxima.scatter_reduce_(0, index, scores.detach(), reduce="amax")
    weights = (scores - maxima[dst]).exp()
    sums = torch.zeros_like(maxima).index_add_(0, dst, weights)
    return weights / sums[dst].clamp_min(1e-12)


class TemporalAttention(nn.Module):
    def __init__(self, width, heads, relations):
        super().__init__()
        if width % heads:
            raise ValueError("width must divide evenly across heads")
        self.heads, self.depth = heads, width // heads
        self.query = nn.Linear(width, width)
        # One independent key/value map per relation, vectorized over edges.
        self.kv = nn.Parameter(torch.randn(relations, width, 2 * width) / width**0.5)
        self.decay = nn.Parameter(torch.zeros(relations, heads))
        self.mix = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, edges, rel, age):
        src, dst = edges
        q = self.query(h).reshape(-1, self.heads, self.depth)
        kv = torch.bmm(h[src, None, :], self.kv[rel])
        k, v = kv.reshape(-1, 2, self.heads, self.depth).unbind(1)
        score = (q[dst] * k).sum(-1) / self.depth**0.5
        score = score.float() - F.softplus(self.decay[rel]) * torch.log1p(age[:, None])
        alpha = scatter_softmax(score, dst, len(h))
        messages = (alpha.unsqueeze(-1) * v.float()).flatten(1)
        agg = messages.new_zeros(h.shape).index_add_(0, dst, messages)
        return self.norm(h + F.gelu(self.mix(agg)))


class MarketTimeGAT(nn.Module):
    def __init__(self, in_dim=16, hidden_dim=32, num_heads=4, num_relations=4):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [TemporalAttention(hidden_dim, num_heads, num_relations) for _ in range(2)]
        )
        self.head = nn.Linear(hidden_dim, 4)

    def forward(self, x, edge_index, edge_type, edge_age=None):
        # Reverse messages stay inside the very same cutoff snapshot.
        edges = torch.cat([edge_index, edge_index.flip(0)], 1)
        rel = edge_type.long().repeat(2)
        if edge_age is None:
            edge_age = x.new_zeros(len(edge_type))
        age = edge_age.float().repeat(2)
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edges, rel, age)
        return self.head(h)


class GraphFreeMLP(nn.Module):
    """Same ticker and filing inputs without any neighbor information."""

    def __init__(self, in_dim=16, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x):
        return self.net(torch.cat([x[:, 0], x[:, 3]], 1))


def graph_loss(pred, labels):
    return F.binary_cross_entropy_with_logits(pred[:, 0], labels[:, 0]) + F.cross_entropy(
        pred[:, 1:], labels[:, 1].long()
    )


def graph_metrics(y, pred):
    prob = torch.from_numpy(pred[:, 0]).sigmoid().numpy()
    return classification(y[:, 0], prob, y[:, 1], pred[:, 1:].argmax(1))


def run_benchmark(corpus_dir, out_dir, epochs=20, batch_size=2048, device="auto"):
    t = perf_counter()
    corpus, out = Path(corpus_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    synthetic, digest = verify_input(corpus, "graph_tensors.npz")
    torch.manual_seed(SEED)
    dev = device_for(device, synthetic)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    with np.load(corpus / "graph_tensors.npz") as g:
        dates = g["cutoff_date"]
        n = len(dates)
        src, dst = g["edge_index"]
        rel = g["edge_type"].astype(int)
        if tuple(g["edge_types"]) != RELATIONS or not np.all(src // 5 == dst // 5):
            raise ValueError("invalid snapshot edges")
        age = (dates[dst // 5] - g["edge_date"]).astype("int64")
        if (age < 0).any() or np.isnat(g["edge_date"]).any():
            raise ValueError("future graph evidence")
        # Pack the sparse relation list into four slots per prediction event.
        # Indexing these slots avoids scanning all edges at each minibatch.
        slots = np.full((n, 4, 3), -1, dtype=np.int64)
        slots[dst // 5, rel] = np.stack([src % 5, dst % 5, age], axis=1)
        if (slots[:, :, 0] >= 0).sum() != len(src):
            raise ValueError("duplicate relations in snapshot")
        slots = torch.as_tensor(slots, device=dev)
        x = torch.as_tensor(g["x"].reshape(n, 5, -1), device=dev)
        y = torch.as_tensor(
            np.column_stack([g["vol_expansion"], g["reaction_class"]]), dtype=torch.float32, device=dev
        )
        groups = {}
        for k, s in enumerate(SPLITS):
            mask = g[s + "_mask"]
            if not mask.any() or not np.array_equal(mask, split(dates) == k):
                raise ValueError(f"invalid {s} mask")
            groups[s] = torch.as_tensor(np.flatnonzero(mask), device=dev)
    labels = {s: y[ids] for s, ids in groups.items()}

    def forward(model, s, idx):
        ids = groups[s][idx]
        nodes = x[ids]
        if isinstance(model, GraphFreeMLP):
            return model(nodes)
        batch = slots[ids]
        row, typ = torch.where(batch[:, :, 0] >= 0)
        a, b, age = batch[row, typ].unbind(1)
        edges = torch.stack([row * 5 + a, row * 5 + b])
        # The ticker is the center: two hops reach the index via the sector.
        return model(nodes.flatten(0, 1), edges, typ, age)[::5]

    history = out / "event_graph_history.jsonl"

    results = {}
    for name, cls, filename in [
        ("markettime_gat", MarketTimeGAT, "event_graph_best.pt"),
        ("graph_free_mlp", GraphFreeMLP, "graph_free_mlp_best.pt"),
    ]:
        results[name] = train_model(
            cls(),
            name,
            dev,
            labels,
            forward,
            graph_loss,
            graph_metrics,
            epochs,
            batch_size,
            out,
            out / filename,
            history,
            digest,
        )
    report = dict(
        models=results,
        epochs=epochs,
        seed=SEED,
        synthetic_smoke=synthetic,
        node_count=n * 5,
        event_count=n,
        edge_count=len(src),
        edge_types=RELATIONS,
        split_counts={s: len(ids) for s, ids in groups.items()},
        gpu=device_info(dev),
        elapsed_seconds=perf_counter() - t,
        tensor_sha256=digest,
        history_sha256=sha256(history),
        metrics={"auroc": "vol_expansion", "brier": "vol_expansion", "macro_f1": "reaction_class"},
    )
    write_json(out / "event_graph_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    run_cli(
        "markettime_agent.event_graph",
        parser,
        lambda a: run_benchmark(a.corpus_dir, a.out_dir, a.epochs, a.batch_size, a.device),
    )


if __name__ == "__main__":
    main()
