"""The MiniMax-M3.1-Flash FFN monokernel spec on CPU: which checkpoint it serves, and
the shared-expert shard its load hook keeps for a TP rank."""

from types import SimpleNamespace
from unittest import mock

import torch

import sgl_amd_mono
from sgl_amd_mono.minimax_m31 import spec as m31

# MiniMax-M3.1-Flash's config.json: the quantization config sits at the top level
M31 = SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"],
    quantization_config={"quant_method": "mxfp8", "moe_quant_algo": "NVFP4"},
    text_config=SimpleNamespace(hidden_size=6144),
)
M3 = SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"],
    text_config=SimpleNamespace(quantization_config={"quant_method": "quark"}),
)


def test_only_the_m31_checkpoint_is_served():
    """MiniMax-M3 shares the architecture the spec is registered under and has no
    kernels: the spec refuses it by its checkpoint, before any other check."""
    for architecture in M31.architectures + ["MiniMaxM3SparseForCausalLM"]:
        path = sgl_amd_mono.SPECS[(architecture, None)]
        assert path == "sgl_amd_mono.minimax_m31.spec:SPEC"
    assert m31.is_m31(M31) and not m31.is_m31(M3)
    assert m31.SPEC.config_disable_reasons(None, M3) == [
        "not a MiniMax-M3.1-Flash checkpoint (no NVFP4 experts)"
    ]


def test_the_load_hook_keeps_this_ranks_shard():
    """gate / up shard their rows and down its columns: a slice of the other dimension
    would hand the launch another rank's shared expert."""
    rows, cols, rank = 3072, 6144, 1
    ckpt = "language_model.model.layers.7.block_sparse_moe.shared_experts"
    full = {
        "gate": torch.arange(rows * cols, dtype=torch.int32).view(rows, cols),
        "down": torch.arange(cols * rows, dtype=torch.int32).view(cols, rows),
    }
    copies = {}
    with (
        mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=rank, tp_size=4),
        ),
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
    ):
        for proj, tensor in full.items():
            m31.load_tensor(copies, None, f"{ckpt}.{proj}_proj.weight", tensor)
        m31.load_tensor(copies, None, "model.layers.7.mlp.gate.weight", full["gate"])
    shard = rows // 4
    gate = copies["shared expert mxfp8", 7, "gate", "weight"]
    down = copies["shared expert mxfp8", 7, "down", "weight"]
    assert torch.equal(
        gate.view(torch.int32), full["gate"][rank * shard : (rank + 1) * shard]
    )
    assert torch.equal(
        down.view(torch.int32), full["down"][:, rank * shard : (rank + 1) * shard]
    )
    assert len(copies) == 2, "the hook kept a tensor that is not a shared expert's"
