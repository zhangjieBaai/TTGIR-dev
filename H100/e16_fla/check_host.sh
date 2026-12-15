#!/bin/bash
set -eu
/usr/bin/python -IB - <<'PY'
from importlib import metadata,util
for name in ('torch','flagtree','triton','fla-core','flash-linear-attention'):
 try: print(name,metadata.version(name))
 except metadata.PackageNotFoundError:print(name,'not installed as distribution')
for name in ('torch','triton','flagtree'):print(name,util.find_spec(name).origin)
PY
cd /usr/local/lib/python3.12/dist-packages
find triton flagtree flagtree-*.dist-info -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum | sha256sum
