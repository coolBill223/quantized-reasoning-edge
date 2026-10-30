"""Make third_party/Quantized-Reasoning-Models importable from the repo root.

Upstream code reads data via relative paths (./datasets/..., ./outputs/...),
so every entry point runs with cwd = repo root, whose layout mirrors upstream.

fast_hadamard_transform is a CUDA extension that must be compiled from source
(no nvcc here). It is only used by rotation-based methods (QuaRot/FlatQuant),
never by AWQ/GPTQ weight-only quantization, so we register a stub that fails
loudly if anything actually calls it.

Upstream was written against transformers 4.47; patch_transformers() restores
the two decoder-layer conventions its AWQ/GPTQ loops rely on, and the
`use_auth_token` argument its model loader passes (see there).
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "third_party", "Quantized-Reasoning-Models")


def _hadamard_unavailable(*args, **kwargs):
    raise RuntimeError("fast_hadamard_transform is not installed; rotation-based methods are unsupported here")


def patch_transformers():
    """Restore the transformers-4.47 Qwen2DecoderLayer contract for upstream calibration loops.

    transformers 5 changed two things the upstream code depends on:
    1. layers return a bare tensor instead of a tuple. Upstream does
       `inps = layer(inps, **kw)[0]`, which would now silently take batch
       element 0 instead of unwrapping the tuple.
    2. layers require `position_embeddings` (RoPE cos/sin) from the caller;
       4.47 computed them from position_ids. Upstream GPTQ only passes
       attention_mask and position_ids.
    """
    import torch
    import transformers
    from transformers.models.qwen2 import modeling_qwen2 as mq

    layer_cls = mq.Qwen2DecoderLayer
    if getattr(layer_cls, "_qre_patched", False):
        return
    orig_forward = layer_cls.forward
    rotary = {}

    def forward(self, hidden_states, *args, position_ids=None, position_embeddings=None, **kwargs):
        if position_embeddings is None:
            if position_ids is None:
                position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
            key = hidden_states.device
            if key not in rotary:
                rotary[key] = mq.Qwen2RotaryEmbedding(config=self.self_attn.config).to(key)
            position_embeddings = rotary[key](hidden_states, position_ids)
        out = orig_forward(self, hidden_states, *args, position_ids=position_ids,
                           position_embeddings=position_embeddings, **kwargs)
        return out if isinstance(out, tuple) else (out,)

    layer_cls.forward = forward
    layer_cls._qre_patched = True

    # transformers 5 dropped the deprecated `use_auth_token` alias of `token`; upstream's
    # model_utils.get_model() still passes it, which now reaches the model __init__ as a TypeError.
    orig_from_pretrained = transformers.PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *args, use_auth_token=None, **kwargs):
        if use_auth_token is not None:
            kwargs.setdefault("token", use_auth_token)
        return orig_from_pretrained(cls, *args, **kwargs)

    transformers.PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def setup():
    os.chdir(ROOT)
    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    if "fast_hadamard_transform" not in sys.modules:
        stub = types.ModuleType("fast_hadamard_transform")
        stub.hadamard_transform = _hadamard_unavailable
        sys.modules["fast_hadamard_transform"] = stub
    patch_transformers()
