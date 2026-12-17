"""BF16 SFT. Use torchrun --max-restarts 3 --nproc-per-node 4 -m
markettime_agent.train_exaone_lora --ddp ... for elastic multi-GPU runs.

Requires CUDA PyTorch, transformers with EXAONE 4 support, accelerate, peft,
safetensors. JSONL accepts chat messages or prompt/completion (also
instruction/input/output). Each row supervises the final assistant turn.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from array import array

PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "out_proj",
    "c_fc_0",
    "c_fc_1",
    "c_proj",
    "qkv_proj",
    "query_key_value",
    "query",
    "key",
    "value",
    "fc1",
    "fc2",
    "dense",
    "dense_h_to_4h",
    "dense_4h_to_h",
)


def discover_lora_targets(model):
    from torch import nn

    layers = [
        path
        for path, layer in model.named_modules()
        if path and isinstance(layer, nn.Linear) and "lm_head" not in path.split(".")
    ]
    names = {path.split(".")[-1] for path in layers}
    targets = [name for name in PROJECTIONS if name in names]
    if not targets:
        targets = [
            path
            for path in layers
            if any(part in path.lower() for part in ("attention", "attn", "mlp", "ffn", "feed_forward"))
        ]
    if not targets:
        # GPT-2 family stores the same projections as transformers Conv1D.
        targets = [
            path
            for path, module in model.named_modules()
            if type(module).__name__ == "Conv1D"
            and "lm_head" not in path.split(".")
            and path.endswith(("c_attn", "c_fc", "c_proj"))
        ]
    if not targets:
        raise ValueError("No attention or MLP linear projections found")
    return targets


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def as_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def prompt_messages(row):
    if "messages" in row:
        messages = list(row["messages"])
        if messages and messages[-1]["role"] == "assistant":
            messages.pop()
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Expected user turn before completion")
        return messages
    content = row.get("prompt") or row.get("instruction") or row.get("user")
    if row.get("input"):
        content = (as_text(content) + "\n" if content else "") + as_text(row["input"])
    if not content:
        raise ValueError("Missing prompt")
    system = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    return system + [{"role": "user", "content": as_text(content)}]


def prompt_ids(tokenizer, messages):
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return tokenizer.encode(rendered, add_special_tokens=False)
    return tokenizer.encode("\n".join(m["content"] for m in messages) + "\n", add_special_tokens=True)


def encode_example(row, tokenizer, max_seq_len):
    messages = prompt_messages(row)
    if "messages" in row and row["messages"][-1]["role"] == "assistant":
        answer = row["messages"][-1]["content"]
    else:
        answer = next(
            (row[k] for k in ("completion", "output", "response", "assistant", "target") if k in row), None
        )
    if not answer or max_seq_len < 2:
        raise ValueError("Need an assistant completion and room for prompt and target")
    prompt = prompt_ids(tokenizer, messages)
    # Encode separately so no BPE token straddles the loss boundary.
    target = tokenizer.encode(as_text(answer), add_special_tokens=False)
    if not prompt or not target:
        raise ValueError("Empty prompt or completion")
    eos = tokenizer.eos_token_id
    if eos is not None and target[-1] != eos:
        target.append(eos)
    target = target[: max_seq_len - 1]
    prompt = prompt[-(max_seq_len - len(target)) :]
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


class JsonlDataset:
    """Index byte offsets instead of replicating the corpus in every process."""

    def __init__(self, path, tokenizer, length):
        self.source = open(path, "rb")
        self.offsets = array("Q")
        self.tokenizer, self.length = tokenizer, length
        while True:
            offset = self.source.tell()
            line = self.source.readline()
            if not line:
                break
            if line.strip():
                row = json.loads(line)
                if row.get("cutoff_date") and str(row["cutoff_date"])[:10] >= "2024-10-01":
                    raise ValueError("SFT input overlaps the out-of-time benchmark")
                self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"Empty dataset {path}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        self.source.seek(self.offsets[index])
        return encode_example(json.loads(self.source.readline()), self.tokenizer, self.length)


def run_supervised(command, retries=3):
    """Single-device parent. torchrun owns the worker group in DDP."""
    for attempt in range(retries + 1):
        code = subprocess.call(command)
        if code in (0, 2, -2, 130) or attempt == retries:
            return code
        time.sleep(min(60, 2**attempt))


@contextlib.contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train(args, rank, local, world):
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.monotonic()
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    config = {k: v for k, v in vars(args).items() if k != "worker"}
    config.update(
        world_size=world,
        trainer_sha256=sha256(__file__),
        train_sha256=sha256(args.train_jsonl),
        val_sha256=sha256(args.val_jsonl),
    )
    if config["train_sha256"] == config["val_sha256"]:
        raise ValueError("Identical training and validation files")
    manifest = out / "adapter_manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["config"] == config and saved["sha256"] == sha256(out / "adapter_model.safetensors"):
            return
        raise ValueError("Completed run differs. Use a fresh output directory")

    tok = AutoTokenizer.from_pretrained(args.model_path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer requires pad or eos")
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map={"": local}
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = discover_lora_targets(base)
    adapter = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=targets,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            bias="none",
        ),
    )
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
    train_set, val_set = [
        JsonlDataset(p, tok, args.max_seq_len) for p in (args.train_jsonl, args.val_jsonl)
    ]
    sampler = DistributedSampler(train_set, world, rank, seed=args.seed)

    def collate(rows):
        width = max(len(x["input_ids"]) for x in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            n = len(row["input_ids"])
            ids[i, :n] = torch.tensor(row["input_ids"])
            labels[i, :n] = torch.tensor(row["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    loader = DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler, collate_fn=collate, pin_memory=True
    )
    validation = DataLoader(
        val_set,
        batch_size=args.batch_size,
        sampler=range(rank, len(val_set), world),
        collate_fn=collate,
        pin_memory=True,
    )
    checkpoint = out / "resume.pt"
    log = out / "train_log.jsonl"
    step = first_epoch = skip = 0
    elapsed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint settings or data changed")
        set_peft_model_state_dict(adapter, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        step, first_epoch, skip, elapsed = state["progress"]
        torch.cuda.set_rng_state(state["rng"][rank], local)
        if rank == 0:
            with log.open("r+b") as stream:
                stream.truncate(state["log_bytes"])
        del state
    elif rank == 0:
        log.write_text("")
    model = (
        torch.nn.parallel.DistributedDataParallel(adapter, device_ids=[local], broadcast_buffers=False)
        if args.ddp
        else adapter
    )

    def gather(value):
        result = [None] * world
        if args.ddp:
            dist.all_gather_object(result, value)
            return result
        return [value]

    def reduce(tensor, op=dist.ReduceOp.SUM):
        if args.ddp:
            dist.all_reduce(tensor, op=op)
        return tensor

    def record(**values):
        if rank == 0:
            with log.open("a") as stream:
                stream.write(json.dumps(dict(step=step, **values), allow_nan=False) + "\n")

    def transfer(batch):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    gpu = gather(
        dict(
            name=torch.cuda.get_device_name(local),
            rank=rank,
            memory_bytes=torch.cuda.get_device_properties(local).total_memory,
        )
    )
    torch.cuda.reset_peak_memory_stats()
    if step == 0:
        adapter.eval()
        sums = torch.zeros(2, device=device, dtype=torch.float64)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in validation:
                count = (batch["labels"] != -100).sum().item()
                sums[0] += adapter(**transfer(batch)).loss.detach() * count
                sums[1] += count
        loss, count = reduce(sums).tolist()
        record(val_loss=loss / count, val_tokens=int(count))

    model.train()
    for epoch in range(first_epoch, args.epochs):
        if step >= args.max_steps:
            break
        sampler.set_epoch(epoch)
        batches = iter(loader)
        offset = skip if epoch == first_epoch else 0
        for _ in range(offset):
            next(batches)
        while offset < len(loader) and step < args.max_steps:
            tick = time.monotonic()
            group = [next(batches) for _ in range(min(args.grad_accum, len(loader) - offset))]
            counts = [(b["labels"] != -100).sum().item() for b in group]
            tokens = sum(b["attention_mask"].sum().item() for b in group)
            total, tokens = reduce(torch.tensor([sum(counts), tokens], device=device)).tolist()
            loss_sum = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)
            for i, (batch, count) in enumerate(zip(group, counts)):
                sync = model.no_sync() if args.ddp and i + 1 < len(group) else contextlib.nullcontext()
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(**transfer(batch)).loss
                        loss_sum += loss.detach() * count
                        # DDP averages gradients across ranks.
                        scaled = loss * (count * world / total)
                    scaled.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            offset += len(group)
            step += 1
            loss_value = reduce(loss_sum).item() / total
            peak = reduce(
                torch.tensor(torch.cuda.max_memory_allocated(), device=device), dist.ReduceOp.MAX
            ).item()
            record(
                train_loss=loss_value,
                grad_norm=norm.item(),
                lr=optimizer.param_groups[0]["lr"],
                tokens_per_sec=tokens / (time.monotonic() - tick),
                peak_vram_gb=peak / 1e9,
            )
            if step % args.save_every == 0 or offset == len(loader) or step == args.max_steps:
                rng = gather(torch.cuda.get_rng_state(local))
                if rank == 0:
                    temp = checkpoint.with_suffix(".tmp")
                    torch.save(
                        dict(
                            config=config,
                            weights=get_peft_model_state_dict(adapter),
                            optimizer=optimizer.state_dict(),
                            rng=rng,
                            log_bytes=log.stat().st_size,
                            progress=(step, epoch, offset, elapsed + time.monotonic() - start),
                        ),
                        temp,
                    )
                    temp.replace(checkpoint)
                if args.ddp:
                    dist.barrier()

    if rank == 0:
        adapter.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        trainable, total = adapter.get_nb_trainable_parameters()
        save_json(
            manifest,
            dict(
                config=config,
                steps=step,
                gpu_info=gpu,
                target_modules=targets,
                trainable_params=trainable,
                total_params=total,
                elapsed_seconds=elapsed + time.monotonic() - start,
                sha256=sha256(out / "adapter_model.safetensors"),
                file="adapter_model.safetensors",
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="LGAI-EXAONE/EXAONE-4.0-32B")
    parser.add_argument("--train-jsonl", default="markettime_sft_train.jsonl")
    parser.add_argument("--val-jsonl", default="markettime_sft_val.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42)
    for key, value in (
        ("epochs", 2),
        ("max-steps", 200),
        ("batch-size", 1),
        ("grad-accum", 16),
        ("max-seq-len", 1536),
        ("lora-r", 16),
        ("lora-alpha", 32),
        ("save-every", 10),
    ):
        parser.add_argument("--" + key, type=int, default=value)
    args = parser.parse_args()
    if any(v <= 0 for k, v in vars(args).items() if type(v) in (int, float) and k != "seed"):
        parser.error("Training dimensions, intervals and learning rate must be positive")
    if args.ddp != ("LOCAL_RANK" in os.environ):
        parser.error("Use torchrun with --ddp, or python without --ddp")
    if not args.ddp and not args.worker:
        raise SystemExit(run_supervised([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker"]))
    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if not torch.cuda.is_bf16_supported():
        parser.error("BF16 CUDA device required")
    if args.ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if args.ddp else (0, 1)
    try:
        with output_lock(Path(args.out_dir)) if rank == 0 else contextlib.nullcontext():
            train(args, rank, local, world)
    finally:
        if args.ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
