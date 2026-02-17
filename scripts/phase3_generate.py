#!/usr/bin/env python3
"""Phase 3: Generate text from trained checkpoint in ROCm Docker (self-contained)."""

from __future__ import annotations

import argparse
import math
import os
import pickle
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


IMAGE = os.environ.get(
    "ROCM_PYTORCH_IMAGE",
    "rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1",
)


def _supports_color() -> bool:
    return sys.stdout.isatty()


if _supports_color():
    C_RESET = "\033[0m"
    C_BLUE = "\033[94m"
    C_GREEN = "\033[92m"
    C_YELLOW = "\033[93m"
    C_RED = "\033[91m"
else:
    C_RESET = ""
    C_BLUE = ""
    C_GREEN = ""
    C_YELLOW = ""
    C_RED = ""


def _log(level: str, color: str, message: str) -> None:
    print(f"{color}[{level}]{C_RESET} {message}")


def info(message: str) -> None:
    _log("INFO", C_BLUE, message)


def ok(message: str) -> None:
    _log("OK", C_GREEN, message)


def warn(message: str) -> None:
    _log("WARN", C_YELLOW, message)


def fail(message: str) -> None:
    _log("ERROR", C_RED, message)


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


def launch_generation_container(root: Path) -> None:
    uid = os.getuid()
    gid = os.getgid()

    cmd = ["docker", "run", "--rm", *docker_tty_args()]
    cmd += [
        "--user",
        f"{uid}:{gid}",
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add",
        "video",
        "--group-add",
        "render",
        "-v",
        f"{root}:/workspace",
        "-w",
        "/workspace",
        IMAGE,
        "python3",
        "scripts/phase3_generate.py",
        "--inside-container",
    ]
    run_command(cmd)


def run_host_mode() -> None:
    root = repo_root()
    model_path = root / "models" / "char_gpt_out" / "best_model.pt"
    vocab_path = root / "models" / "char_gpt_out" / "vocab.pkl"

    docker_preflight()
    ok("Docker preflight passed.")

    if not model_path.exists() or not vocab_path.exists():
        raise FileNotFoundError(
            "Missing model artifacts. Run ./scripts/phase2_train.py first."
        )

    fix_workspace_ownership(root)
    info("Starting generation container...")
    launch_generation_container(root)


def run_inside_container() -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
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
            return self.proj(out)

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
            d_model: int,
            n_layers: int,
            n_heads: int,
            block_size: int,
            dropout: float = 0.0,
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
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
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

    def infer_config(checkpoint):
        cfg = checkpoint.get("config") or {}
        defaults = {
            "d_model": 384,
            "n_layers": 6,
            "n_heads": 6,
            "block_size": 256,
        }

        required = tuple(defaults.keys())
        if all(k in cfg for k in required):
            return {k: int(cfg[k]) for k in required}

        state = checkpoint["model"]
        inferred = {}
        if "tok_emb.weight" in state:
            inferred["d_model"] = int(state["tok_emb.weight"].shape[1])
        if "pos_emb.weight" in state:
            inferred["block_size"] = int(state["pos_emb.weight"].shape[0])

        layer_ids = set()
        for key in state.keys():
            if key.startswith("blocks."):
                parts = key.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    layer_ids.add(int(parts[1]))
        if layer_ids:
            inferred["n_layers"] = max(layer_ids) + 1

        merged = {**defaults, **inferred, **cfg}
        warn("Checkpoint config incomplete; using inferred/default values.")
        for key in required:
            info(f"{key}={merged[key]}")
        return {k: int(merged[k]) for k in required}

    root = Path(__file__).resolve().parent.parent
    model_path = root / "models" / "char_gpt_out" / "best_model.pt"
    vocab_path = root / "models" / "char_gpt_out" / "vocab.pkl"

    if not model_path.exists() or not vocab_path.exists():
        raise FileNotFoundError(
            "Missing best_model.pt or vocab.pkl. Run ./scripts/phase2_train.py first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    info(f"Using device: {device}")

    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    stoi = vocab["stoi"]
    itos = vocab["itos"]

    # Trusted local checkpoint: allow non-tensor metadata from training config.
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    cfg = infer_config(checkpoint)

    model = CharGPT(
        vocab_size=len(stoi),
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        block_size=cfg["block_size"],
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    ok(f"Loaded model: {model_path}")
    info(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    info(f"Validation loss: {checkpoint.get('val_loss', 'unknown')}")

    def generate(prompt: str, max_tokens: int = 300, temperature: float = 0.8, top_k: int = 40):
        x = torch.tensor([[stoi.get(c, 0) for c in prompt]], dtype=torch.long, device=device)
        with torch.no_grad():
            y = model.generate(x, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
        return "".join([itos[i] for i in y[0].tolist()])

    prompts = ["\nThe", "\nIn the", "\nA curious"]
    print("=" * 72)
    print("[Samples]")
    print("=" * 72)
    for idx, prompt in enumerate(prompts, 1):
        print(f"\nSample {idx} prompt={prompt!r}")
        print("-" * 72)
        print(generate(prompt, max_tokens=400))

    if not sys.stdin.isatty():
        return

    print("\n" + "=" * 72)
    print("Interactive mode (Ctrl+C to exit)")
    print("=" * 72)
    while True:
        try:
            prompt = input("Prompt (empty -> newline): ")
        except EOFError:
            break
        except KeyboardInterrupt:
            print("\n[INFO] Exiting.")
            break

        if prompt == "":
            prompt = "\n"
        print("\nGenerated:")
        print("-" * 72)
        print(generate(prompt, max_tokens=300))
        print("-" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 generation script")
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
