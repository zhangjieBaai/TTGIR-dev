"""Extract the pinned GitHub archive into a fresh directory."""

import hashlib
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
archive = root / "upstream/github.tar.gz"
assert (
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "7f35d146461a8987d6561395a9fbc40d665cd5c769145dd8ecd4b0902c84ff88"
)
dst = root / "upstream/fla-src"
dst.mkdir(exist_ok=False)
with tarfile.open(archive) as tar:
    for info in tar:
        prefix, _, rel = info.name.partition("/")
        if not info.isfile():
            continue
        assert (
            prefix.endswith("dba85e9")
            and ".." not in Path(rel).parts
            and not Path(rel).is_absolute()
        )
        path = dst / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(tar.extractfile(info).read())
assert (
    hashlib.sha256((dst / "fla/ops/kda/chunk_fwd_h.py").read_bytes()).hexdigest()
    == "928e671b13b737b2c39640fe62efd7db5b5b3af42c3d3de8ef548ddb69cdce1a"
)
