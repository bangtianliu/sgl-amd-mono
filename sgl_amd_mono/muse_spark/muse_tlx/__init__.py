# SPDX-License-Identifier: Apache-2.0
"""An opt-in alternative implementation of Muse Spark's target on gfx950, the TLX decode
monokernel (``SGLANG_AMD_MONO_MUSE_IMPL=tlx``; the default stays FlyDSL): the spec and
its forward (``spec``), the host runner (``runner``), check mode's ULP counts
(``check``), the dense packing (``pack``), the experts' TP8 slices in the kernels'
MXFP4 layout (``experts``) and the vendored kernels (``kernels``, see its README).

It serves the contract the FlyDSL spec serves (``muse_spark/spec.py``): the same forward
(``spec._Built``), check mode and stage 0 (``SGLANG_AMD_MONO_MUSE_KERNELS=0``), with one
persistent launch a layer on the rows of up to 16 one-token decode requests (or up to two
DFlash2 verifies of 8), its mailboxes in this package's peer memory (``common/peer.py``).
Layers 0 and 61 (BF16 experts) launch too, unless SGLANG_AMD_MONO_MUSE_BF16_MONO=0. The KV cache
is the server's (FP8 e4m3 in 16-key pages, the cookbook's, or BF16 in 64-key pages) with
SGLang's sliding window, compiled in at the build. How to serve it: ``README.md``.
"""
