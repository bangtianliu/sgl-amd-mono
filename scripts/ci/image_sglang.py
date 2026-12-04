"""What is inside the SGLang ROCm image the GPU jobs run in, read without pulling it,
for the CPU job to test against the same sources.

    python scripts/ci/image_sglang.py [TAG]             # prints "<tag> <sglang commit>"
    python scripts/ci/image_sglang.py aiter DOCKERFILE  # the AITER commit it builds
    python scripts/ci/image_sglang.py torch DOCKERFILE  # its torch version
    python scripts/ci/image_sglang.py flydsl REQUIREMENTS  # the FlyDSL AITER pins

TAG defaults to the newest ``rocm/sgl-dev:v*-rocm10-mi35x-YYYYMMDD``, the image the
PR test's plan job picks. The image's ``docker/rocm.Dockerfile`` build records the
commit it checked out as ``SGL_BRANCH=<sha>`` in its history. DOCKERFILE is that
commit's ``docker/rocm.Dockerfile``, REQUIREMENTS the ``requirements.txt`` of the
AITER commit. Each exits 1 when the file does not say.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = "rocm/sgl-dev"
TAG = re.compile(r"^v[0-9][0-9A-Za-z.]*-rocm10-mi35x-[0-9]{8}$")
MANIFESTS = ", ".join(
    [
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    ]
)


def get(url, token=None, accept=None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if accept:
        req.add_header("Accept", accept)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def newest_tag():
    tags = get(
        f"https://hub.docker.com/v2/repositories/{REPO}/tags"
        "?page_size=100&ordering=last_updated&name=-rocm10-mi35x-"
    )["results"]
    names = [t["name"] for t in tags if TAG.match(t["name"])]
    return max(names, key=lambda n: n.rsplit("-", 1)[-1])


def sglang_commit(tag):
    token = get(
        "https://auth.docker.io/token?service=registry.docker.io"
        f"&scope=repository:{REPO}:pull"
    )["token"]
    base = f"https://registry-1.docker.io/v2/{REPO}"
    m = get(f"{base}/manifests/{tag}", token, MANIFESTS)
    if "manifests" in m:  # a multi-platform index: the image's own manifest
        m = get(f"{base}/manifests/{m['manifests'][0]['digest']}", token, MANIFESTS)
    config = get(f"{base}/blobs/{m['config']['digest']}", token)
    for step in config.get("history", []):
        if hit := re.search(r"SGL_BRANCH=([0-9a-f]{40})", step.get("created_by", "")):
            return hit[1]
    raise SystemExit(f"no SGL_BRANCH=<sha> in {REPO}:{tag}'s history")


# The stage of docker/rocm.Dockerfile that builds the mi35x rocm10 image, and what
# to read: (where, pattern). The torch version is an ARG of the file, not the stage's.
STAGE = "gfx950-rocm1000"
PINS = {
    "aiter": (True, r'^ENV AITER_COMMIT_DEFAULT="?([0-9a-f]{40})"?\s*$'),
    "torch": (False, r'^ARG ROCM1000_TORCH_VERSION="?([0-9]+\.[0-9]+\.[0-9]+)"?\s*$'),
    "flydsl": (False, r"^flydsl==([0-9][0-9A-Za-z.]*)"),
}


def pin(what, path):
    """The version ``what`` (a key of PINS) is pinned to in the file ``path``."""
    in_stage, pattern = PINS[what]
    text = Path(path).read_text()
    if in_stage:
        # from the stage's FROM line to the next FROM
        stage = re.search(
            rf"^FROM \S+ AS {re.escape(STAGE)}\s*$(.*?)(?=^FROM |\Z)", text, re.M | re.S
        )
        text = stage[1] if stage else ""
    if hit := re.search(pattern, text, re.M):
        return hit[1]
    raise SystemExit(f"no {what} pin in {path}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in PINS:
        print(pin(sys.argv[1], sys.argv[2]))
    else:
        tag = sys.argv[1] if len(sys.argv) > 1 else newest_tag()
        print(tag, sglang_commit(tag))
