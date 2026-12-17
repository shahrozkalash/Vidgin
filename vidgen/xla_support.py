"""PyTorch/XLA (TPU) support helpers — opt-in, guarded, CUDA-untouched.

Added 2026-12-17 for Kaggle TPU (v3-8) training legs. Nothing here is
imported on the CUDA/CPU path unless the device actually is XLA:
``torch_xla`` is imported lazily inside the functions that need it, so
machines without it (Colab T4, this VM) never pay for or break on it.

Single-process by design: one process drives ONE TPU core. Using all
8 cores of a v3-8 needs torch_xla's xmp.spawn + per-core data sharding
and gradient all-reduce — a separate, deliberate step, not a silent
default. One core still brings 16 GB HBM and bf16 matmul throughput
the free T4 legs do not have.
"""

from __future__ import annotations

import os

import torch


def is_xla_device(device) -> bool:
    return torch.device(str(device)).type == "xla"


def xla_available() -> bool:
    """True only when a real TPU is attached.

    ``torch_xla`` being importable is NOT enough — it ships in images
    (e.g. Colab) with no TPU behind it, where xla_device() silently
    falls back to a CPU-backed fake. Kaggle/TPU-VM runtimes announce
    the hardware via env (TPU_NAME / PJRT_DEVICE=TPU); require that
    signal plus a working device probe.
    """
    if not (os.environ.get("TPU_NAME")
            or os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
            or os.environ.get("XRT_TPU_CONFIG")):
        return False
    try:
        import torch_xla.core.xla_model as xm

        return xm.xla_device() is not None
    except Exception:
        return False


def ensure_xla_imported() -> None:
    """Import torch_xla so torch.device('xla') resolves to the TPU.

    Raises a plain, actionable error when the package is missing
    instead of torch's cryptic backend message.
    """
    try:
        import torch_xla.core.xla_model  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "device 'xla' requested but torch_xla is not installed; "
            "run on a TPU runtime (Kaggle: Accelerator = TPU VM v3-8) "
            "or pass --device cuda/cpu") from e


def mark_step() -> None:
    """Flush the lazy XLA graph (xm.mark_step). No-op off XLA."""
    try:
        import torch_xla.core.xla_model as xm
    except ImportError:
        return
    xm.mark_step()


def cpu_copy(obj):
    """Deep-copy a checkpoint payload with every tensor moved to CPU.

    XLA tensors cannot be torch.save()d directly (they are lazy graph
    handles, not storage). Model/optimizer/EMA state dicts therefore
    pass through here before saving on XLA. Plain values pass through
    unchanged; dicts/lists/tuples recurse.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(cpu_copy(v) for v in obj)
    return obj


def move_optimizer_state(optimizer, device) -> None:
    """Move loaded optimizer state tensors onto ``device``.

    Checkpoints load with map_location='cpu'; AdamW moments left on
    CPU while parameters live on XLA/CUDA make the first step fail
    (or silently crawl). Call after optimizer.load_state_dict().
    """
    for state in optimizer.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
