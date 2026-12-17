"""LOCAL ONLY (AMD 780M / gfx1103 via ROCm): run a script with a LayerNorm workaround.

The fused layer_norm backward kernel returns wrong weight gradients on this GPU
(measured: all 46 LayerNorm weights differ from CPU, others match). Native kernels
still do the forward pass and the input gradient; only the weight/bias gradient
reduction is computed by hand. Math is identical. Not needed on NVIDIA/CPU.

Also caps PyTorch's GPU memory. On this APU "GPU memory" is system RAM: unbounded allocator growth
caused a host OOM (24 GB GTT) and driver queue evictions -> MES hang -> GPU reset (13.6 GB GTT).
  ROCM_MEM_GB=8      per-process cap in GB (default 8; 0 disables)
  ROCM_MEM_LOG=5     print allocated/reserved GB every N seconds (default off)

Usage: HSA_OVERRIDE_GFX_VERSION=11.0.0 .venv/bin/python rocm_run.py train_minimal.py
"""

import os
import runpy
import sys
import threading
import time

for _var in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):  # must be set before torch initializes the GPU
    os.environ.setdefault(_var, "expandable_segments:True")

import torch
import torch.nn.functional as F


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, shape, eps):
        out, mean, rstd = torch.ops.aten.native_layer_norm(x, shape, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.shape = shape
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dx = torch.ops.aten.native_layer_norm_backward(
            grad, x, ctx.shape, mean, rstd, weight, bias, [True, False, False]
        )[0]
        batch_dims = tuple(range(x.dim() - len(ctx.shape)))
        dw = (grad * (x - mean) * rstd).sum(batch_dims) if ctx.needs_input_grad[1] else None
        db = grad.sum(batch_dims) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None


def _layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    shape = tuple(normalized_shape)
    if torch.is_autocast_enabled(x.device.type):
        # Match autocast's fp32 policy for layer_norm.
        with torch.autocast(x.device.type, enabled=False):
            return _LayerNorm.apply(
                x.float(),
                None if weight is None else weight.float(),
                None if bias is None else bias.float(),
                shape,
                eps,
            )
    return _LayerNorm.apply(x, weight, bias, shape, eps)


F.layer_norm = _layer_norm


def _cap_memory() -> None:
    cap_gb = float(os.environ.get("ROCM_MEM_GB", "8"))
    if cap_gb > 0 and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 2**30 / total))
        print(f"[rocm_run] GPU memory cap {cap_gb:.1f} GB of {total / 2**30:.1f} GB", flush=True)
    interval = float(os.environ.get("ROCM_MEM_LOG", "0"))
    if interval > 0 and torch.cuda.is_available():

        def log() -> None:
            while True:
                print(f"[rocm_run] mem allocated {torch.cuda.memory_allocated() / 2**30:.2f} GB, "
                      f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GB", flush=True)
                time.sleep(interval)

        threading.Thread(target=log, daemon=True).start()

if __name__ == "__main__":
    _cap_memory()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, ".")
    runpy.run_path(script, run_name="__main__")
