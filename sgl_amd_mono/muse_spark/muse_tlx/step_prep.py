# SPDX-License-Identifier: Apache-2.0
"""A step's launch inputs in one kernel (``MuseTlxRunner._step_ops``).

The layer launches of a step share each row's key count, its full and SWA KV write
slots and the requests' page tables, made from SGLang's step tensors before the first
launch, and the first launch's owned residual columns. As torch ops that is 9 kernels
at one request and 11 at two, each about 4 µs on the GPU; ``step_prep`` makes them all in
one launch with the same integer results:

* ``seq_len[r] = seq_lens[r // q_len] + extra - (q_len - 1 - r % q_len)``, int32
  (``row_lengths``: ``extra`` is ``q_len`` on a verify step, else 0);
* ``slot_full[r] = int32(out_cache_loc[r])``, ``slot_swa[r] = int32(swa_map[max(loc, 0)])``
  (``write_slots``);
* past one request, each request's row of SGLang's full and SWA page tables copied into
  the runner's fixed-stride tables (``_step_tables``);
* with ``h_dst``, ``h_dst[r, :] = stream[r, own0 : own0 + width]`` (``launch``'s slice of
  the rank's columns).

Every integer argument is unspecialized, so one compiled variant serves every step shape
of a given set of dtypes and flags.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROWS = 16  # the most rows a launch takes (``CHAIN_ROWS``)
_PAGES = 1024  # page-table words a program copies


@triton.jit(do_not_specialize=list(range(0, 23)))
def _step_prep_kernel(
    seq_lens, loc, swa_map, lens_out, slot_full, slot_swa,
    src_full, src_swa, dst_tables, stream, h_dst,
    rows, q_len, extra, requests, full_s0, swa_s0, dst_s0, dst_k, pages_full, pages_swa, own0, chunks,
    HAS_SWA: tl.constexpr, TABLES: tl.constexpr, COPY_H: tl.constexpr,
    ROWS: tl.constexpr, PAGES: tl.constexpr, WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    if pid == 0:
        r = tl.arange(0, ROWS)
        m = r < rows
        n = tl.load(seq_lens + r // q_len, mask=m, other=0)
        lens = n + extra + (r % q_len - (q_len - 1))
        tl.store(lens_out + r, lens.to(tl.int32), mask=m)
        s = tl.load(loc + r, mask=m, other=0)
        tl.store(slot_full + r, s.to(tl.int32), mask=m)
        if HAS_SWA:
            w = tl.load(swa_map + tl.maximum(s, 0), mask=m, other=0)
            tl.store(slot_swa + r, w.to(tl.int32), mask=m)
    elif pid <= rows:
        if COPY_H:
            r = pid - 1
            c = tl.arange(0, WIDTH)
            v = tl.load(stream + r.to(tl.int64) * HIDDEN + own0 + c)
            tl.store(h_dst + r.to(tl.int64) * WIDTH + c, v)
    else:
        if TABLES:
            # program rows + 1 + t * chunks + j: pages [j * PAGES, (j + 1) * PAGES) of request
            # t % requests of table t // requests (0 full, 1 SWA); one chunk a program, so the
            # copy spreads over the whole width as torch's copy_ does (not one program's loop)
            u = pid - rows - 1
            t = u // chunks
            j = u % chunks
            q = t % requests
            dst = dst_tables + (t // requests).to(tl.int64) * dst_k + q.to(tl.int64) * dst_s0
            if t < requests:
                src = src_full + q.to(tl.int64) * full_s0
                pages = pages_full
            else:
                src = src_swa + q.to(tl.int64) * swa_s0
                pages = pages_swa
            p = j * PAGES + tl.arange(0, PAGES)
            pm = p < pages
            tl.store(dst + p, tl.load(src + p, mask=pm), mask=pm)


def step_prep(
    *, seq_lens, out_cache_loc, swa_map, rows: int, q_len: int, verify: bool,
    src_full=None, src_swa=None, dst_tables=None, stream=None, h_dst=None, own0: int = 0,
):  # fmt: skip
    """The step's ``(seq_len, slot_full, slot_swa)`` (int32 ``[rows]``); with ``src_full``
    / ``src_swa`` (``[requests, pages]``), their rows copied into ``dst_tables[0]`` /
    ``dst_tables[1]`` (``[2, >= requests, >= pages]``, unit column stride); with ``h_dst``
    (``[rows, width]``), ``stream[:, own0 : own0 + width]`` copied into it. Graph safe."""
    dev = out_cache_loc.device
    if rows > _ROWS or rows < 1:
        raise RuntimeError(f"step_prep: {rows} rows, 1 to {_ROWS}")
    lens = torch.empty(rows, dtype=torch.int32, device=dev)
    slot_full = torch.empty(rows, dtype=torch.int32, device=dev)
    slot_swa = torch.empty(rows, dtype=torch.int32, device=dev) if swa_map is not None else None
    tables = src_full is not None
    requests = 0
    if tables:
        requests = src_full.shape[0]
        if src_swa.shape[0] != requests or dst_tables.shape[0] != 2 or dst_tables.shape[1] < requests:
            raise RuntimeError(f"step_prep: page tables {tuple(src_full.shape)} {tuple(src_swa.shape)} -> {tuple(dst_tables.shape)}")  # fmt: skip
        if max(src_full.shape[1], src_swa.shape[1]) > dst_tables.shape[2]:
            raise RuntimeError(f"step_prep: page tables of {src_full.shape[1]} / {src_swa.shape[1]} pages, the hold {dst_tables.shape[2]}")  # fmt: skip
        if not (src_full.stride(1) == src_swa.stride(1) == dst_tables.stride(2) == 1) or not (src_full.dtype == src_swa.dtype == dst_tables.dtype):  # fmt: skip
            raise RuntimeError("step_prep: page tables must be unit-stride rows of one dtype")
    copy_h = h_dst is not None
    width = h_dst.shape[1] if copy_h else 1
    hidden = stream.shape[1] if copy_h else 1
    if copy_h and not (stream.is_contiguous() and h_dst.is_contiguous() and tuple(h_dst.shape) == (rows, width) and h_dst.dtype == stream.dtype and own0 + width <= hidden):  # fmt: skip
        raise RuntimeError(f"step_prep: owned columns {tuple(h_dst.shape)} of stream {tuple(stream.shape)}")
    chunks = triton.cdiv(max(src_full.shape[1], src_swa.shape[1]), _PAGES) if tables else 1
    grid = (1 + rows + 2 * requests * chunks,)
    _step_prep_kernel[grid](
        seq_lens, out_cache_loc, swa_map if swa_map is not None else out_cache_loc, lens, slot_full,
        slot_swa if slot_swa is not None else slot_full,
        src_full if tables else lens, src_swa if tables else lens, dst_tables if tables else lens,
        stream if copy_h else lens, h_dst if copy_h else lens,
        rows, q_len, q_len if verify else 0, max(requests, 1),
        src_full.stride(0) if tables else 0, src_swa.stride(0) if tables else 0,
        dst_tables.stride(1) if tables else 0, dst_tables.stride(0) if tables else 0,
        src_full.shape[1] if tables else 0, src_swa.shape[1] if tables else 0, own0, chunks,
        HAS_SWA=swa_map is not None, TABLES=tables, COPY_H=copy_h,
        ROWS=_ROWS, PAGES=_PAGES, WIDTH=width, HIDDEN=hidden,
        num_warps=4,
    )  # fmt: skip
    return lens, slot_full, slot_swa
