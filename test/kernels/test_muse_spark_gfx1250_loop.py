# SPDX-License-Identifier: Apache-2.0
"""Verify the gfx1250 persistent multi-layer loop (``build_layer_loop``) on 8 GPUs
against N separate single-layer launches (``build_layer``) across mixed sliding + full
layers, widths S in {1, 4, 8}, and 4-layer / 16-layer runs.

Layer i's next K1 writes directly into layer i+1's live KV caches (at the exact slots
layer i+1's attention reads), verifying full K1 -> Attention -> K2 -> K3 -> K1
intra-launch memory coherence (``k1_done``, ``SCOPE_DEV`` stores, ``CM_DEV`` loads)
with exact bit-for-bit equality (``max_diff == 0.0``) on ``res``, ``attn_in``,
``k_cache``, and ``v_cache``."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
        and torch.cuda.device_count() >= 8
    ),
    reason="needs 8 gfx1250 GPUs",
)

NP = 8


def _worker(rank, rows, nl, ctx, port, q):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", rank=rank, world_size=NP)
    try:
        import test_muse_spark_gfx1250_layer as T

        from sgl_amd_mono.common import guard
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.muse_spark.gfx1250.config import (
            LOCAL_EXPERTS,
            MOE_HIDDEN,
            WINDOW,
        )
        from sgl_amd_mono.muse_spark.gfx1250.layer import (
            K1Build,
            LayerBuild,
            LayerLoopBuild,
            PlanBuild,
            build_attn_plan,
            build_k1,
            build_layer,
            build_layer_loop,
            pack_layer_desc,
        )
        from sgl_amd_mono.muse_spark.gfx1250.stages.post_attn import sym_bytes, sym_init

        dev = torch.device("cuda", rank)
        ql = 1
        R = rows
        Ls = []
        # Shared step metadata (positions, slots, swa_map, full_table, swa_table) matching runner.py
        base_L = T.Layer(
            rows, ql, dev, seed=1000 * rank, lens=[ctx] * R, window=0, kv5d=True
        )
        full_table = base_L.table.clone().contiguous()
        # SWA table maps the same logical pages via swa_map at page granularity
        page = 64
        pages_total = base_L.k_cache.shape[0]
        swa_table = torch.zeros_like(full_table)
        swa_map = torch.arange(pages_total * page, dtype=torch.int64, device=dev)
        # Permute pages for SWA slots so SWA uses a genuinely distinct page_table & swa_map
        pg_perm = (
            torch.randperm(
                pages_total - 1,
                device=dev,
                generator=torch.Generator(device=dev).manual_seed(777 + rank),
            )
            + 1
        )
        swa_pg = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), pg_perm])
        swa_map = (
            swa_pg[torch.arange(pages_total, device=dev)][:, None] * page
            + torch.arange(page, device=dev)[None, :]
        ).reshape(-1)
        swa_table = swa_pg[full_table.long()].to(torch.int32).contiguous()

        for i in range(nl):
            is_swa = (i % 4) < 3
            L = T.Layer(
                rows,
                ql,
                dev,
                seed=2000 * rank + i,
                lens=[ctx] * R,
                window=WINDOW if is_swa else 0,
                kv5d=True,
            )
            n = MOE_HIDDEN // NP
            L.w2k["w_pool"] = L.w2k["w_pool"][rank * n : (rank + 1) * n].contiguous()
            L.positions = base_L.positions
            L.slots = base_L.slots
            L.swa_map = swa_map
            L.table = swa_table if is_swa else full_table
            L.prefix = base_L.prefix
            L.seq_lens = base_L.seq_lens
            L.is_swa = is_swa
            Ls.append(L)

        # Clone KV caches so ref path and loop path start from bit-identical caches
        k_ref = [L.k_cache.clone() for L in Ls]
        v_ref = [L.v_cache.clone() for L in Ls]
        k_loop = [L.k_cache.clone() for L in Ls]
        v_loop = [L.v_cache.clone() for L in Ls]
        # Extra dummy cache for layer nl-1's next_k1
        k_last_ref = torch.zeros_like(Ls[0].k_cache)
        v_last_ref = torch.zeros_like(Ls[0].v_cache)
        k_last_loop = torch.zeros_like(Ls[0].k_cache)
        v_last_loop = torch.zeros_like(Ls[0].v_cache)

        def make_bufs():
            B = T.Buffers(rows, ql, dev)
            B.peers.close()
            B.peers = PeerBuffer(
                sym_bytes(NP) + guard.FLAG_BYTES, dist.group.WORLD, rank, NP, dev
            )
            B.peers.bytes.zero_()
            sym_init(B.peers.bytes, NP)
            return B

        B_ref = make_bufs()
        B_loop = make_bufs()
        torch.cuda.synchronize()
        dist.barrier()

        ep_ref = T._epoch(dev, deadline_s=30.0)
        ep_loop = T._epoch(dev, deadline_s=30.0)
        k1 = build_k1(K1Build(tokens=rows, kv5d=True))
        plan = build_attn_plan(PlanBuild(tokens=rows, q_len=ql))
        lay = build_layer(
            LayerBuild(
                tokens=rows,
                q_len=ql,
                npes=NP,
                next_k1=True,
                pshard=True,
                kv5d=True,
                plan_in=True,
            )
        )
        lay_loop = build_layer_loop(
            LayerLoopBuild(
                tokens=rows,
                q_len=ql,
                npes=NP,
                pshard=True,
                kv5d=True,
                plan_in=True,
            )
        )
        cur = torch.cuda.current_stream

        # Build static descriptor table for loop path (page_table=0 => dynamic full/swa selection!)
        desc_entries = []
        for i in range(nl):
            L = Ls[i]
            Ln = Ls[(i + 1) % nl]
            kc1 = k_loop[i + 1] if i + 1 < nl else k_last_loop
            vc1 = v_loop[i + 1] if i + 1 < nl else v_last_loop
            swa1 = int(Ls[i + 1].is_swa) if i + 1 < nl else 0
            desc_entries.append(
                {
                    "k_cache": k_loop[i].data_ptr(),
                    "v_cache": v_loop[i].data_ptr(),
                    "page_table": 0,
                    "w_o": L.w2k["w_o"].data_ptr(),
                    "alpha": L.w2k["alpha"].data_ptr(),
                    "beta": L.w2k["beta"].data_ptr(),
                    "pre_w": L.w2k["pre_w"].data_ptr(),
                    "w_router": L.w2k["w_router"].data_ptr(),
                    "bias": L.w2k["bias"].data_ptr(),
                    "w_pool": L.w2k["w_pool"].data_ptr(),
                    "xn_w": L.w2k["xn_w"].data_ptr(),
                    "w13": L.w13.data_ptr(),
                    "s13": L.s13.data_ptr(),
                    "w2": L.w2.data_ptr(),
                    "s2": L.s2.data_ptr(),
                    "pen_w": L.w3k["pen_w"].data_ptr(),
                    "pfw": L.w3k["pfw"].data_ptr(),
                    "alpha2": L.w3k["alpha"].data_ptr(),
                    "beta2": L.w3k["beta"].data_ptr(),
                    "npw": L.w3k["npw"].data_ptr(),
                    "w_unpool": L.w3k["w_unpool"].data_ptr(),
                    "w1": Ln.w_qkvg.data_ptr(),
                    "cos_sin1": Ln.cos_sin.data_ptr(),
                    "k_cache1": kc1.data_ptr(),
                    "v_cache1": vc1.data_ptr(),
                    "window": L.window,
                    "is_swa": int(L.is_swa),
                    "scale_bits": L.scale_bits,
                    "last_in": 0,
                    "use_rope1": 1,
                    "use_swa1": swa1,
                }
            )
        desc_table = pack_layer_desc(desc_entries, dev)

        # Run 2 consecutive steps to test epoch/tag progression across steps
        for step_idx in range(2):
            # ---- Reference path: NL separate launches
            B_ref.res.copy_(Ls[0].res0)
            plan(
                Ls[0].prefix.data_ptr(),
                0,
                ql,
                WINDOW,
                0,
                B_ref.scratch_a.data_ptr(),
                stream=cur(),
            )
            T._k1(
                k1,
                Ls[0],
                B_ref,
                Ls[0].x0,
                Ls[0].w_qkvg,
                k_ref[0],
                v_ref[0],
                ep_ref,
                0,
                int(Ls[0].is_swa),
                cur(),
            )
            for i in range(nl):
                L = Ls[i]
                Ln = Ls[(i + 1) % nl]
                kc1 = k_ref[i + 1] if i + 1 < nl else k_last_ref
                vc1 = v_ref[i + 1] if i + 1 < nl else v_last_ref
                swa1 = int(Ls[i + 1].is_swa) if i + 1 < nl else 0
                L.k_cache, L.v_cache = k_ref[i], v_ref[i]
                a3 = list(T._k3_args(L, B_ref))
                a3[0] = rank * LOCAL_EXPERTS
                nxt = (
                    Ln.w_qkvg.data_ptr(),
                    Ln.cos_sin.data_ptr(),
                    L.positions.data_ptr(),
                    L.slots.data_ptr(),
                    L.swa_map.data_ptr(),
                    kc1.data_ptr(),
                    vc1.data_ptr(),
                    B_ref.k.data_ptr(),
                    B_ref.v.data_ptr(),
                    B_ref.scratch_k1.data_ptr(),
                    1,
                    swa1,
                    1,
                    1,
                )
                lay(
                    *T._attn_args(L, B_ref),
                    *T._k2_args(L, B_ref),
                    *a3,
                    *nxt,
                    B_ref.peers.local,
                    B_ref.peers.addresses.data_ptr(),
                    rank,
                    ep_ref.data_ptr(),
                    i,
                    0,
                    stream=cur(),
                )
            ep_ref[0] += 1

            # ---- Persistent loop path: 1 launch for all NL layers!
            B_loop.res.copy_(Ls[0].res0)
            plan(
                Ls[0].prefix.data_ptr(),
                0,
                ql,
                WINDOW,
                0,
                B_loop.scratch_a.data_ptr(),
                stream=cur(),
            )
            T._k1(
                k1,
                Ls[0],
                B_loop,
                Ls[0].x0,
                Ls[0].w_qkvg,
                k_loop[0],
                v_loop[0],
                ep_loop,
                0,
                int(Ls[0].is_swa),
                cur(),
            )
            lay_loop(
                ep_loop.data_ptr(),
                desc_table.data_ptr(),
                B_loop.q.data_ptr(),
                B_loop.o.data_ptr(),
                B_loop.g.data_ptr(),
                Ls[0].prefix.data_ptr(),
                B_loop.scratch_a.data_ptr(),
                B_loop.scratch_k1.data_ptr(),
                full_table.data_ptr(),
                swa_table.data_ptr(),
                B_loop.peers.local,
                B_loop.peers.addresses.data_ptr(),
                B_loop.res.data_ptr(),
                B_loop.ids.data_ptr(),
                B_loop.scores.data_ptr(),
                B_loop.xin.data_ptr(),
                B_loop.scratch_k2.data_ptr(),
                B_loop.attn_in.data_ptr(),
                B_loop.scratch_k3.data_ptr(),
                Ls[0].positions.data_ptr(),
                Ls[0].slots.data_ptr(),
                Ls[0].swa_map.data_ptr(),
                B_loop.k.data_ptr(),
                B_loop.v.data_ptr(),
                0,
                nl,
                rank,
                rank * LOCAL_EXPERTS,
                full_table.shape[1],
                full_table.numel() * 4,
                swa_table.shape[1],
                swa_table.numel() * 4,
                0,
                ql,
                0,
                1,
                1,
                stream=cur(),
            )
            ep_loop[0] += 1
            torch.cuda.synchronize()
            dist.barrier()

        # Verify exact bit-for-bit equality!
        res_diff = (B_loop.res[:rows] - B_ref.res[:rows]).abs().max().item()
        res_eq = torch.equal(
            B_loop.res[:rows].view(torch.int32), B_ref.res[:rows].view(torch.int32)
        )
        attn_diff = (
            (B_loop.attn_in[:rows].float() - B_ref.attn_in[:rows].float())
            .abs()
            .max()
            .item()
        )
        attn_eq = torch.equal(
            B_loop.attn_in[:rows].view(torch.int16),
            B_ref.attn_in[:rows].view(torch.int16),
        )
        q_eq = torch.equal(
            B_loop.q[:rows].view(torch.int16), B_ref.q[:rows].view(torch.int16)
        )
        g_eq = torch.equal(
            B_loop.g[:rows].view(torch.int16), B_ref.g[:rows].view(torch.int16)
        )
        kv_diff = 0.0
        kv_eq = True
        for i in range(nl):
            kd = (k_loop[i].float() - k_ref[i].float()).abs().max().item()
            vd = (v_loop[i].float() - v_ref[i].float()).abs().max().item()
            kv_diff = max(kv_diff, kd, vd)
            kv_eq = (
                kv_eq
                and torch.equal(k_loop[i].view(torch.int16), k_ref[i].view(torch.int16))
                and torch.equal(v_loop[i].view(torch.int16), v_ref[i].view(torch.int16))
            )
        kv_eq = (
            kv_eq
            and torch.equal(k_last_loop.view(torch.int16), k_last_ref.view(torch.int16))
            and torch.equal(v_last_loop.view(torch.int16), v_last_ref.view(torch.int16))
        )

        errs_ref = ep_ref[: guard.GUARD_WORDS].tolist()[3:6]
        errs_loop = ep_loop[: guard.GUARD_WORDS].tolist()[3:6]
        q.put(
            {
                "rank": rank,
                "res_diff": res_diff,
                "res_eq": res_eq,
                "attn_diff": attn_diff,
                "attn_eq": attn_eq,
                "q_eq": q_eq,
                "g_eq": g_eq,
                "kv_diff": kv_diff,
                "kv_eq": kv_eq,
                "errs_ref": errs_ref,
                "errs_loop": errs_loop,
            }
        )
    except Exception as ex:
        import traceback

        q.put({"rank": rank, "error": f"{ex}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "rows,nl",
    [
        (1, 4),
        (4, 4),
        (8, 4),
        (4, 16),
        (8, 16),
    ],
)
def test_persistent_layer_loop_exact(rows, nl):
    import torch.multiprocessing as mp

    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    port = 29800 + (os.getpid() % 1000) + rows * 17 + nl
    ps = [
        mp_ctx.Process(target=_worker, args=(r, rows, nl, 4096, port, q))
        for r in range(NP)
    ]
    for p in ps:
        p.start()
    res = sorted([q.get(timeout=600) for _ in range(NP)], key=lambda d: d["rank"])
    for p in ps:
        p.join(timeout=60)
    for d in res:
        assert "error" not in d, f"rank {d['rank']} error:\n{d['error']}"
        assert d["errs_ref"] == [0, 0, 0], (
            f"rank {d['rank']} ref guard errs: {d['errs_ref']}"
        )
        assert d["errs_loop"] == [0, 0, 0], (
            f"rank {d['rank']} loop guard errs: {d['errs_loop']}"
        )
        assert d["res_diff"] == 0.0 and d["res_eq"], (
            f"rank {d['rank']} res mismatch: diff={d['res_diff']}"
        )
        assert d["attn_diff"] == 0.0 and d["attn_eq"], (
            f"rank {d['rank']} attn_in mismatch: diff={d['attn_diff']}"
        )
        assert d["q_eq"] and d["g_eq"], (
            f"rank {d['rank']} q/g mismatch: q={d['q_eq']} g={d['g_eq']}"
        )
        assert d["kv_diff"] == 0.0 and d["kv_eq"], (
            f"rank {d['rank']} kv cache mismatch: diff={d['kv_diff']}"
        )
