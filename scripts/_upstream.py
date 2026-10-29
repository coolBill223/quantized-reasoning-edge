"""Make third_party/Quantized-Reasoning-Models importable from the repo root.

Upstream code reads data via relative paths (./datasets/..., ./outputs/...),
so every entry point runs with cwd = repo root, whose layout mirrors upstream.

fast_hadamard_transform is a CUDA extension that must be compiled from source
(no nvcc here). It is only used by rotation-based methods (QuaRot/FlatQuant),
never by AWQ/GPTQ weight-only quantization, so we register a stub that fails
loudly if anything actually calls it.
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "third_party", "Quantized-Reasoning-Models")


def _hadamard_unavailable(*args, **kwargs):
    raise RuntimeError("fast_hadamard_transform is not installed; rotation-based methods are unsupported here")


def setup():
    os.chdir(ROOT)
    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    if "fast_hadamard_transform" not in sys.modules:
        stub = types.ModuleType("fast_hadamard_transform")
        stub.hadamard_transform = _hadamard_unavailable
        sys.modules["fast_hadamard_transform"] = stub
