"""TLX gfx950 decode monokernel: plan, mailboxes, scheduling and shared GEMV helpers."""

# [CKEY] Triton's cache key does not see every build input of these kernels: env-derived plain ints read by
# @triton.constexpr_function helpers (dims.ro3 / ro3b / ro3d read _RO3 / _RO3B / _RO3D) and host-side plan helpers
# are not hashed, so a cache dir shared (or hard-link seeded) across flag sets hands back the variant that compiled
# first, and an edit to such a helper can keep an old binary. Salt the cache dir with a digest of every TLX_* env
# value, UTLX_FIXUPS, and the sources of this package, so each flag set and each source tree
# gets its own sub-directory. TLX_CKEY=0 turns it off.
import hashlib as _hashlib
import os as _os
from pathlib import Path as _Path

# Only TLX_* and UTLX_FIXUPS: the SGLANG_AMD_MONO_MUSE_* switches (QNEXT, QNEXT_SMALL, BF16_MONO, F2P) are host bools in
# runner.py that pick which kernels launch and with which constexpr args (both keyed), so a served warm (QNEXT=1)
# and the served run (QNEXT=0) of one flag set share a key.
_CKEY_ENV = ("UTLX_FIXUPS",)


def _ckey() -> str:
    h = _hashlib.sha256()
    for k in sorted(k for k in _os.environ if k.startswith("TLX_") and k != "TLX_CKEY") + list(_CKEY_ENV):
        h.update(f"{k}={_os.environ.get(k, '')}\n".encode())
    root = _Path(__file__).resolve().parent.parent  # muse_tlx: kernels + host plan / pack / runner
    for p in sorted(root.rglob("*")):
        if p.suffix in (".py", ".ll") and p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


CKEY = _ckey()


def _salt_cache_dir() -> None:
    if _os.environ.get("TLX_CKEY", "1") == "0":
        return
    base = _os.environ.get("TRITON_CACHE_DIR")
    if not base:
        base = str(_Path.home() / ".triton" / "cache")
    if _Path(base).name == f"ckey-{CKEY}":
        return
    salted = str(_Path(base) / f"ckey-{CKEY}")
    _os.environ["TRITON_CACHE_DIR"] = salted
    try:  # Triton >= 3.4 reads the dir through knobs; set it there too if it is already initialized
        import triton

        knobs = getattr(triton, "knobs", None)
        if knobs is not None and hasattr(knobs, "cache"):
            knobs.cache.dir = salted
    except Exception:
        pass


_salt_cache_dir()
