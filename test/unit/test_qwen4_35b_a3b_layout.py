"""The Qwen4-35B-A3B gfx950 launches' plan and layouts on CPU: the kernel's geometry
against the checkpoint's config, the verify's 11 launches of the 40 layers and their
build keys, the scratch (mailbox) regions, and every stage's task split on the
256-CTA grid at this model's shapes (the kernel is Qwen3.8-Flash-Next's at other
shapes, so each split is re-derived here)."""

import pytest
import torch

from sgl_amd_mono.common.plan import BLOCKS, THREADS, key_tuple
from sgl_amd_mono.qwen4_35b_a3b import HF_CONFIG, INDEXER_CONFIG, LAYER_PATTERN
from sgl_amd_mono.qwen4_35b_a3b.gfx950 import config as C
from sgl_amd_mono.qwen4_35b_a3b.gfx950 import layout as LY
from sgl_amd_mono.qwen4_35b_a3b.gfx950 import packing
from sgl_amd_mono.qwen4_35b_a3b.gfx950.config import ConvStrides, MonoBuild
from sgl_amd_mono.qwen4_35b_a3b.gfx950.runner import (
    PLE_LAUNCH,
    VerifyRunner,
    launch_plans,
)

KINDS = [
    "qsa" if t == "full_attention" else "gdn"
    for t in list(LAYER_PATTERN) * (HF_CONFIG["num_hidden_layers"] // 4)
]


# ---------------------------------------------------------------- geometry
def test_the_kernel_geometry_is_the_checkpoints():
    h = HF_CONFIG
    assert (C.HIDDEN, C.HC, C.HC_LOWRANK) == (
        h["hidden_size"],
        h["hc_count"],
        h["hc_lowrank"],
    )
    assert (C.N_HEADS, C.KV_HEADS, C.HEAD_DIM) == (
        h["num_attention_heads"],
        h["num_key_value_heads"],
        h["head_dim"],
    )
    assert (C.GDN_HK, C.GDN_HV, C.GDN_DK, C.GDN_DV) == (
        h["linear_num_key_heads"],
        h["linear_num_value_heads"],
        h["linear_key_head_dim"],
        h["linear_value_head_dim"],
    )
    assert (C.N_EXPERTS, C.TOPK, C.MOE_INTER) == (
        h["num_experts"],
        h["num_experts_per_tok"],
        h["moe_intermediate_size"],
    )
    # the shared expert runs as one more expert of the same width
    assert h["shared_expert_intermediate_size"] == C.MOE_INTER
    assert C.EPS == h["rms_norm_eps"]
    assert C.Q_PER_KV == 8 and C.GDN_VPK == 2
    # the PLE n-gram embedding: (ngram_size - 1) x heads_per_ngram heads, whose
    # concatenation is the PLE projections' K; the dilated short conv's window
    assert LY.NGRAM_HEADS == (h["ngram_size"] - 1) * h["heads_per_ngram"]
    assert LY.HEADS_PER_NGRAM == h["heads_per_ngram"]
    assert LY.NGRAM_HEADS * LY.NGRAM_DIM == h["ple_embed_dim"] == C.HIDDEN
    assert LY.PLE_STATE_LEN == (h["ple_conv_kernel_size"] - 1) * h["ngram_size"]
    # the QSA indexer: index q of 4 heads + one index k, top-512 blocks of 4 tokens
    i = INDEXER_CONFIG
    assert LY.IDX_ROWS == (i["indexer_n_heads"] + 1) * i["indexer_head_dim"]
    assert i["indexer_budget"] == 512 * i["indexer_compress_ratio"]


# ---------------------------------------------------------------- launch plan
def test_a_verify_is_eleven_launches_of_the_40_layers():
    plans = launch_plans(KINDS)
    assert len(plans) == 11
    assert plans[0] == ("gdn", [0]) and plans[1] == ("gdn,gdn,qsa", [1, 2, 3])
    assert all(p == "gdn,gdn,gdn,qsa" for p, _ in plans[2:])
    assert [i for _, ids in plans for i in ids] == list(range(40))
    # the launch of layers 1-3 starts with the PLE (ple_layer_ids [2]: SGLang's
    # decoder layer 1)
    assert HF_CONFIG["ple_layer_ids"] == [2] and plans[PLE_LAUNCH][1][0] == 1


def test_the_launch_keys_of_a_verify():
    verify = VerifyRunner.__new__(VerifyRunner)
    verify.plans, verify.L = launch_plans(KINDS), 4
    verify.eos_token_id, verify.fault_site, verify.fault_after = 248044, 0, 0
    keys = verify.keys(8, {})
    assert [k.prelude for k in keys] == [True] + [False] * 10
    assert [k.ple_first for k in keys] == [False, True] + [False] * 9
    assert [k.final_mix for k in keys] == [False] * 10 + [True]
    assert keys[0].first_src == "embed"
    assert all(k.first_src == "global" for k in keys[1:])
    assert all(k.seq_p0 and (k.nreq, k.ntok) == (8, 4) for k in keys)


def test_a_build_key_reaches_the_jit_cache_key():
    key = MonoBuild(plan="gdn,gdn,gdn,qsa", nreq=8, ntok=4, rtt_stride=262208)
    pairs = dict(key_tuple(key, "digest"))
    assert pairs["plan"] == "gdn,gdn,gdn,qsa" and pairs["nreq"] == 8
    assert pairs["iconv.step"] == ConvStrides().step == C.GDN_CONV_DIM * 3
    assert pairs["issm_row"] == 4 * C.GDN_HV * C.GDN_DK * C.GDN_DV
    assert pairs["ple_ist_row"] == 4 * C.HC_DIM * LY.PLE_STATE_LEN
    assert {key: 1}[MonoBuild(plan="gdn,gdn,gdn,qsa", nreq=8, ntok=4, rtt_stride=262208)]  # fmt: skip


@pytest.mark.parametrize(
    "kw",
    [
        dict(plan="gdn,mla", nreq=1, ntok=4),
        dict(plan="", nreq=1, ntok=4),
        dict(plan="qsa", nreq=9, ntok=1),
        dict(plan="qsa", nreq=1, ntok=5),
        dict(plan="qsa", nreq=8, ntok=4, first_src="hidden"),
    ],
    ids=["kind", "empty", "requests", "tokens", "first source"],
)
def test_a_build_key_out_of_the_kernels_range_is_refused(kw):
    with pytest.raises(ValueError):
        MonoBuild(**kw)


# ---------------------------------------------------------------- scratch
@pytest.mark.parametrize("R", range(1, 9))
def test_the_scratch_regions_do_not_overlap(R):
    regions, total = LY.scratch_layout(6, 4 * R, R)
    offs = sorted(regions.values())
    assert offs == sorted(set(offs)) and offs[0] == 0 and total > offs[-1]
    assert all(off % 256 == 0 for off in offs)


def test_the_scratch_regions_take_32_bit_offsets():
    # a region is addressed from its base with 32-bit buffer offsets
    regions, total = LY.scratch_layout(6, 32, 8)
    offs = sorted(regions.values()) + [total]
    assert max(b - a for a, b in zip(offs, offs[1:])) < 2**31


# ---------------------------------------------------------------- task splits
def test_the_mixers_split_over_the_grid():
    # down: (16-row tile of the 256 low-rank rows + the combine-gate tile) x 1024-K
    # slices of the 8192 streams, one task a CTA; up: 16 outputs x 4 branches a CTA
    assert LY.MIX_KSPLIT * 1024 == C.HC_DIM
    assert (LY.MIX_DOWN_RG - 1) * 16 == C.HC_LOWRANK
    assert LY.MIX_DOWN_TASKS == 136 <= BLOCKS
    assert LY.MIX_UP_TASKS * 16 == C.HIDDEN and LY.MIX_UP_TASKS <= BLOCKS
    assert LY.NPART * 16 == C.HIDDEN


def test_the_gdn_stages_split_over_the_grid():
    # in_proj: [q k v z] row tiles, 3 a CTA; the core's b / a rows come after
    assert LY.IP_RG_MAIN * 16 == C.GDN_QKVZ and LY.IP_RG_MAIN == 3 * BLOCKS
    assert LY.IP_ROWS == C.GDN_QKVZ + 2 * C.GDN_HV and LY.BA_ROWS == 2 * C.GDN_HV
    for T in range(1, C.MAX_T + 1):
        split = LY.core_split(T)
        rows, tasks, rpt, kpt, red = LY.core_geom(split)
        assert split <= LY.MAX_CORE_SPLIT and tasks == C.GDN_HV * split <= BLOCKS
        # a task's threads: rpt per V row, kpt state words each
        assert rows * rpt == THREADS and rpt * kpt == C.GDN_DK and kpt % 4 == 0
        assert red == tuple(rpt >> k for k in range(1, rpt.bit_length()))
        # conv channels (q, k of the key head + the task's v rows), then its z rows
        assert 2 * C.GDN_DK + 2 * rows <= THREADS
    # out_proj / o_proj: one 16-row tile of the 2048 outputs a CTA
    assert LY.OUT_RG * 16 == C.HIDDEN and LY.OUT_RG <= BLOCKS
    assert LY.CONV_SLOT_BYTES == C.GDN_CONV_DIM * 3 * 2
    assert LY.SSM_SLOT_BYTES == C.GDN_HV * C.GDN_DK * C.GDN_DV * 4


def test_the_qsa_stages_split_over_the_grid():
    # qkv_proj: per query head its q and output gate, then the 2 KV heads' K and V;
    # then the indexer's index_qk_proj (index q of 4 heads, index k)
    assert LY.QH_ROWS == 2 * C.HEAD_DIM and LY.KV_ROWS == C.KV_HEADS * C.HEAD_DIM
    assert LY.QP_RG_QKV * 16 == C.N_HEADS * LY.QH_ROWS + 2 * LY.KV_ROWS == 9216
    assert LY.QP_ROWS - LY.QP_RG_QKV * 16 == LY.IDX_ROWS == 640
    assert (LY.QP_K_OFF, LY.QP_V_OFF, LY.QP_IDX_OFF) == (8192, 8704, 9216)
    assert LY.QP_RG == 616 and LY.QP_RG <= 3 * BLOCKS
    # prep: a CTA per q head, per kv head, then per request (index keys), all below
    # the CTAs that merge long contexts' segment winners
    assert LY.PREP_Q_TASKS == C.N_HEADS and LY.PREP_K_CTA == C.N_HEADS
    assert LY.PREP_IDX_CTA0 == C.N_HEADS + C.KV_HEADS
    for R in range(1, C.MAX_R + 1):
        assert LY.PREP_IDX_CTA0 + R <= LY.sel2_cta0(R * C.MAX_L)
    # attention: a task's partial (o, m, l) of every head; a merge task per head
    assert LY.PART_STRIDE == C.N_HEADS * C.HEAD_DIM + 2 * C.N_HEADS
    assert LY.MERGE_TASKS == C.N_HEADS
    assert LY.ATT_CHUNKS * LY.ATT_CHUNK == 2048 + LY.ATT_CHUNK


def test_the_moe_stages_split_over_the_grid():
    # router: the 256 routed logits + the shared expert's gate, 16-row tiles
    assert LY.ROUTER_ROWS == C.N_EXPERTS + 16 and LY.ROUTER_RG == 17 <= BLOCKS
    assert LY.SHARED_EXPERT == C.N_EXPERTS and LY.MOE_PAIR == C.TOPK + 1
    # the union of the rows' experts, plus the shared one
    assert LY.max_slots(4) == 4 * C.TOPK + 1 and LY.max_slots(32) == C.N_EXPERTS + 1
    # gate/up: a task per (slot, 16-row gate tile); w13's up rows follow the gate's
    assert LY.GU_PAIRS * 16 == C.MOE_INTER and LY.UP_TILE0 * 16 == C.MOE_INTER
    # down: 16-row tiles of the 2048 outputs, expert groups of dn_sg slots
    assert LY.DN_RG * 16 == C.HIDDEN
    for T in range(1, C.MAX_T + 1):
        assert LY.max_groups(T, LY.dn_sg(T)) <= BLOCKS
        assert LY.kphases(T) == LY.gu_kphases(T) == 1


# ---------------------------------------------------------------- packing
def _bf16(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g).bfloat16()


def _shuffle_weight():
    """AITER's shuffle (CPU torch); skipped where AITER does not import."""
    try:
        from aiter.ops.shuffle import shuffle_weight
    except Exception as e:  # noqa: BLE001 - no AITER, or no ROCm to import it on
        pytest.skip(f"AITER does not import: {type(e).__name__}: {e}")
    return shuffle_weight


@pytest.mark.parametrize(
    "shape", [(1024, 2048), (2048, 512), (2, 32, 64)], ids=["w13", "w2", "experts"]
)
def test_the_bf16_tiles_are_aiters_16_16_shuffle(shape):
    # the kernel reads SGLang's (16, 16)-shuffled BF16 experts in place with the same
    # tile loads as its packed projections
    w = _bf16(*shape, seed=shape[-1])
    shuffled = _shuffle_weight()(w.clone(), (16, 16))
    packed = torch.cat([packing.pack_bf16(m) for m in w.reshape(-1, *shape[-2:])])
    assert torch.equal(shuffled.contiguous().view(-1).view(torch.int16), packed)


def test_unpack_bf16_inverts_the_packing():
    w = _bf16(9856, 128, seed=1)
    assert torch.equal(packing.unpack_bf16(packing.pack_bf16(w), 9856, 128), w)


def test_the_qsa_projection_packs_qkv_then_the_indexer():
    qkv, idx = _bf16(LY.QP_RG_QKV * 16, 64, seed=2), _bf16(LY.IDX_ROWS, 64, seed=3)
    got = packing.unpack_bf16(
        packing.pack_qsa_proj({"qp": qkv, "qp2": idx}), LY.QP_ROWS, 64
    )
    assert torch.equal(got[: LY.QP_IDX_OFF], qkv) and torch.equal(
        got[LY.QP_IDX_OFF :], idx
    )


def test_the_prelude_and_ple_split_over_the_grid():
    # the prelude: a CTA per verify row
    assert LY.PRELUDE_CTA0 + C.MAX_T <= BLOCKS
    # PLE: [key_proj; value_proj] row tiles, then every CTA's channel slice of the
    # 4 branches, with a sum-of-squares partial per (row, branch, slice)
    assert LY.PLE_ROWS == C.HC_DIM + C.HIDDEN and LY.PLE_RG * 16 == LY.PLE_ROWS
    assert LY.PLE_CH_PER_CTA * BLOCKS == C.HC_DIM
    assert LY.PLE_PARTS * LY.PLE_CH_PER_CTA == C.HIDDEN
    assert LY.PLE_STATE_SLOT_BYTES == C.HC_DIM * LY.PLE_STATE_LEN * 2
