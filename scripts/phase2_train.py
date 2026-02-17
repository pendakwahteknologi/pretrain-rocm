#!/usr/bin/env python3
"""Phase 2: Train character-level GPT in ROCm Docker (self-contained)."""

from __future__ import annotations

import argparse
import math
import os
import pickle
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


IMAGE = os.environ.get(
    "ROCM_PYTORCH_IMAGE",
    "rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1",
)


def _supports_color() -> bool:
    return sys.stdout.isatty()


if _supports_color():
    C_RESET = "\033[0m"
    C_BOLD = "\033[1m"
    C_DIM = "\033[2m"
    C_BLUE = "\033[94m"
    C_GREEN = "\033[92m"
    C_YELLOW = "\033[93m"
    C_RED = "\033[91m"
    C_CYAN = "\033[96m"
else:
    C_RESET = ""
    C_BOLD = ""
    C_DIM = ""
    C_BLUE = ""
    C_GREEN = ""
    C_YELLOW = ""
    C_RED = ""
    C_CYAN = ""


def _timestamp() -> str:
    return time.strftime("%H:%M:%S")


def _log(level: str, color: str, message: str) -> None:
    print(f"{color}[{_timestamp()}] [{level}]{C_RESET} {message}")


def info(message: str) -> None:
    _log("INFO", C_BLUE, message)


def ok(message: str) -> None:
    _log("OK", C_GREEN, message)


def warn(message: str) -> None:
    _log("WARN", C_YELLOW, message)


def fail(message: str) -> None:
    _log("ERROR", C_RED, message)


def banner(title: str) -> None:
    line = "-" * 78
    print(f"{C_DIM}{line}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}{title}{C_RESET}")
    print(f"{C_DIM}{line}{C_RESET}")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def run_command(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    rendered = " ".join(shlex.quote(part) for part in cmd)
    info(f"$ {rendered}")
    return subprocess.run(cmd, check=check)


def docker_tty_args() -> list[str]:
    if sys.stdin.isatty() and sys.stdout.isatty():
        return ["-it"]
    return []


def docker_preflight() -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("Docker CLI not found in PATH.")

    result = subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("Docker daemon is not reachable. Start Docker and retry.")


def fix_workspace_ownership(root: Path) -> None:
    uid = os.getuid()
    gid = os.getgid()
    run_command(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{root}:/workspace",
            IMAGE,
            "bash",
            "-lc",
            (
                f"chown -R {uid}:{gid} "
                "/workspace/models /workspace/data /workspace/results "
                "/workspace/scripts/__pycache__ "
                "2>/dev/null || true"
            ),
        ]
    )


def ensure_data_prepared(root: Path) -> None:
    train_txt = root / "data" / "train.txt"
    val_txt = root / "data" / "val.txt"
    if train_txt.exists() and val_txt.exists():
        ok("Prepared dataset already present.")
        return

    warn("Prepared data missing. Running Phase 1 data preparation.")
    run_command([sys.executable, str(root / "scripts" / "phase1_prepare_data.py")])
    ok("Phase 1 data preparation completed.")


def launch_training_container(root: Path) -> None:
    uid = os.getuid()
    gid = os.getgid()

    cmd = ["docker", "run", "--rm", *docker_tty_args()]
    cmd += [
        "--user",
        f"{uid}:{gid}",
        "--cap-add=SYS_PTRACE",
        "--security-opt",
        "seccomp=unconfined",
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add",
        "video",
        "--group-add",
        "render",
        "--ipc=host",
        "--shm-size",
        "8G",
        "-e",
        "GPU_MAX_HW_QUEUES=2",
        "-e",
        "HSA_ENABLE_SDMA=0",
        "-v",
        f"{root}:/workspace",
        "-w",
        "/workspace",
        IMAGE,
        "python3",
        "scripts/phase2_train.py",
        "--inside-container",
    ]

    run_command(cmd)


def _print_artifact_summary(root: Path) -> None:
    model_dir = root / "models" / "char_gpt_out"
    if not model_dir.exists():
        warn("Model output directory not found: models/char_gpt_out")
        return

    for name in ["best_model.pt", "final_model.pt", "vocab.pkl"]:
        path = model_dir / name
        if not path.exists():
            warn(f"Missing artifact: {path.relative_to(root)}")
            continue
        size = path.stat().st_size
        if size > 1024**2:
            size_text = f"{size / 1024**2:.1f} MiB"
        elif size > 1024:
            size_text = f"{size / 1024:.1f} KiB"
        else:
            size_text = f"{size} B"
        ok(f"{path.relative_to(root)} ({size_text})")


def run_host_mode() -> None:
    start = time.time()
    root = repo_root()

    banner("Phase 2: Character-Level GPT Training")
    info(f"Repository: {root}")
    info(f"Docker image: {IMAGE}")
    info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    docker_preflight()
    ok("Docker preflight passed.")

    if Path("/dev/kfd").exists():
        ok("Host device detected: /dev/kfd")
    else:
        warn("/dev/kfd not found on host. GPU may not be visible inside container.")

    if Path("/dev/dri").exists():
        ok("Host device detected: /dev/dri")
    else:
        warn("/dev/dri not found on host. Render device may be missing.")

    fix_workspace_ownership(root)
    ensure_data_prepared(root)

    train_chars = (root / "data" / "train.txt").stat().st_size
    val_chars = (root / "data" / "val.txt").stat().st_size
    info(f"Train characters: {train_chars:,}")
    info(f"Val characters:   {val_chars:,}")

    banner("Launching Container Training")
    launch_training_container(root)

    banner("Training Complete")
    _print_artifact_summary(root)
    elapsed = int(time.time() - start)
    ok(f"Total runtime: {elapsed // 60}m {elapsed % 60}s")
    info("Next command: ./scripts/phase3_generate.py")


def run_inside_container() -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
    except Exception as exc:
        raise RuntimeError(
            "PyTorch is required inside container. Run this script via host mode."
        ) from exc

    class SelfAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads")
            self.n_heads = n_heads
            self.d_k = d_model // n_heads

            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.dropout = nn.Dropout(dropout)
            self.register_buffer(
                "mask",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
            )

        def forward(self, x):
            bsz, seq_len, channels = x.size()
            qkv = self.qkv(x)
            q, k, v = qkv.split(channels, dim=2)
            q = q.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            k = k.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            v = v.view(bsz, seq_len, self.n_heads, self.d_k).transpose(1, 2)

            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_k))
            att = att.masked_fill(self.mask[:, :, :seq_len, :seq_len] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.dropout(att)

            out = att @ v
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
            out = self.proj(out)
            return out

    class MLP(nn.Module):
        def __init__(self, d_model: int, dropout: float = 0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            return self.net(x)

    class TransformerBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = SelfAttention(d_model, n_heads, block_size, dropout)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model, dropout)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class CharGPT(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            d_model: int = 384,
            n_layers: int = 6,
            n_heads: int = 6,
            block_size: int = 256,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.block_size = block_size
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(block_size, d_model)
            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList(
                [TransformerBlock(d_model, n_heads, block_size, dropout) for _ in range(n_layers)]
            )
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size, bias=False)
            self.apply(self._init_weights)

        def _init_weights(self, module):
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def get_num_params(self):
            return sum(p.numel() for p in self.parameters())

        def forward(self, idx, targets=None):
            _, seq_len = idx.size()
            if seq_len > self.block_size:
                raise ValueError(f"Sequence length {seq_len} exceeds block size {self.block_size}")

            pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device).unsqueeze(0)
            x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
            for block in self.blocks:
                x = block(x)
            x = self.ln_f(x)
            logits = self.head(x)

            loss = None
            if targets is not None:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1),
                    ignore_index=-1,
                )
            return logits, loss

        @torch.no_grad()
        def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
            for _ in range(max_new_tokens):
                idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size :]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / temperature

                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < values[:, [-1]]] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
            return idx

    class CharDataset(Dataset):
        def __init__(self, text: str, block_size: int, stoi: dict[str, int]):
            self.text = text
            self.block_size = block_size
            self.stoi = stoi

        def __len__(self):
            return len(self.text) - self.block_size

        def __getitem__(self, idx):
            chunk = self.text[idx : idx + self.block_size + 1]
            x = torch.tensor([self.stoi[c] for c in chunk[:-1]], dtype=torch.long)
            y = torch.tensor([self.stoi[c] for c in chunk[1:]], dtype=torch.long)
            return x, y

    class Config:
        d_model = 384
        n_layers = 6
        n_heads = 6
        block_size = 256
        dropout = 0.1

        batch_size = 32
        grad_accum_steps = 2
        max_iters = 5000
        eval_interval = 250
        eval_iters = 50

        learning_rate = 3e-4
        weight_decay = 0.1
        beta1 = 0.9
        beta2 = 0.95
        grad_clip = 1.0

        seed = 1337
        device = "cuda" if torch.cuda.is_available() else "cpu"

        base_dir = Path(__file__).resolve().parent.parent
        data_dir = base_dir / "data"
        out_dir = base_dir / "models" / "char_gpt_out"

    cfg = Config()

    def cfg_to_dict():
        out = {}
        for k, v in cfg.__class__.__dict__.items():
            if k.startswith("__") or callable(v):
                continue
            if isinstance(v, Path):
                out[k] = str(v)
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def estimate_loss(model, train_loader, val_loader):
        model.eval()
        out = {}
        for split, loader in (("train", train_loader), ("val", val_loader)):
            losses = []
            for i, (x, y) in enumerate(loader):
                if i >= cfg.eval_iters:
                    break
                x = x.to(cfg.device, non_blocking=(cfg.device == "cuda"))
                y = y.to(cfg.device, non_blocking=(cfg.device == "cuda"))
                _, loss = model(x, y)
                losses.append(loss.item())
            if not losses:
                raise RuntimeError(
                    f"No evaluation batches for split '{split}'. Reduce block_size or add more data."
                )
            out[split] = sum(losses) / len(losses)
        model.train()
        return out

    torch.manual_seed(cfg.seed)

    print("[Container] Starting Phase 2 training")
    print(f"[Container] PyTorch: {torch.__version__}")
    print(f"[Container] Device: {cfg.device}")

    train_file = cfg.data_dir / "train.txt"
    val_file = cfg.data_dir / "val.txt"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(
            "Missing data/train.txt or data/val.txt. Run host mode to auto-run Phase 1."
        )

    train_text = train_file.read_text(encoding="utf-8")
    val_text = val_file.read_text(encoding="utf-8")

    chars = sorted(set(train_text + val_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    if len(train_text) <= cfg.block_size or len(val_text) <= cfg.block_size:
        raise RuntimeError(
            "Dataset too small for current block_size. Decrease block_size in Config."
        )

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.out_dir / "vocab.pkl", "wb") as f:
        pickle.dump({"stoi": stoi, "itos": itos, "chars": chars}, f)

    train_dataset = CharDataset(train_text, cfg.block_size, stoi)
    val_dataset = CharDataset(val_text, cfg.block_size, stoi)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(cfg.device == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(cfg.device == "cuda"),
    )

    model = CharGPT(
        vocab_size=vocab_size,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        block_size=cfg.block_size,
        dropout=cfg.dropout,
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )

    print(f"[Container] Vocab size: {vocab_size}")
    print(f"[Container] Parameters: {model.get_num_params() / 1e6:.2f}M")
    print(f"[Container] Train chars: {len(train_text):,} | Val chars: {len(val_text):,}")

    start_time = time.time()
    best_val = float("inf")
    train_iter = iter(train_loader)

    print("[Container] Step | train_loss | val_loss | best_val | elapsed")
    print("[Container] ---------------------------------------------------")

    for step in range(cfg.max_iters):
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, train_loader, val_loader)
            elapsed = int(time.time() - start_time)
            print(
                f"[Container] {step:5d} | {losses['train']:.4f} | {losses['val']:.4f} "
                f"| {best_val:.4f} | {elapsed//60:02d}:{elapsed%60:02d}"
            )

            if losses["val"] < best_val:
                best_val = losses["val"]
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "val_loss": losses["val"],
                    "config": cfg_to_dict(),
                }
                torch.save(checkpoint, cfg.out_dir / "best_model.pt")
                print("[Container] New best checkpoint saved")

        optimizer.zero_grad(set_to_none=True)

        for _ in range(cfg.grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(cfg.device, non_blocking=(cfg.device == "cuda"))
            y = y.to(cfg.device, non_blocking=(cfg.device == "cuda"))
            _, loss = model(x, y)
            (loss / cfg.grad_accum_steps).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

    final_checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": cfg.max_iters,
        "config": cfg_to_dict(),
    }
    torch.save(final_checkpoint, cfg.out_dir / "final_model.pt")

    total_elapsed = int(time.time() - start_time)
    print(f"[Container] Training complete in {total_elapsed // 60}m {total_elapsed % 60}s")
    print(f"[Container] Best validation loss: {best_val:.4f}")

    model.eval()
    context = "\n"
    x = torch.tensor([[stoi.get(c, 0) for c in context]], dtype=torch.long, device=cfg.device)
    y = model.generate(x, max_new_tokens=300, temperature=0.8, top_k=40)
    generated = "".join([itos[i] for i in y[0].tolist()])

    print("\n[Container] Sample generation:")
    print("[Container] ------------------")
    print(generated)
    print("[Container] ------------------")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 training script")
    parser.add_argument(
        "--inside-container",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.inside_container:
            run_inside_container()
        else:
            run_host_mode()
    except subprocess.CalledProcessError as exc:
        fail(f"Command failed with exit code {exc.returncode}")
        return exc.returncode
    except Exception as exc:  # noqa: BLE001
        fail(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
