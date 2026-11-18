#!/usr/bin/env bash
# Create a fresh, benchmark-only venv, without installing the project itself.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash scripts/bootstrap_python.sh [--venv PATH] [--wheelhouse DIR]' \
        'Default environment: .venv-cpu next to pyproject.toml (must not exist).' \
        'Set PYTHON to an absolute path to a system Python 3.12 if needed.' \
        'With --wheelhouse, install only from that directory (no index).'
}

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
venv="$repo/.venv-cpu"
wheelhouse=""
while (( $# )); do
    case "$1" in
        --venv|--wheelhouse)
            if (( $# < 2 )) || [[ -z $2 ]]; then usage >&2; exit 2; fi
            if [[ $1 == --venv ]]; then venv=$2; else wheelhouse=$2; fi
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

# Ignore inherited Python user-site paths and machine-specific pip settings.
unset PYTHONPATH PYTHONHOME __PYVENV_LAUNCHER__
export PIP_CONFIG_FILE=/dev/null

base_python=${PYTHON:-python3.12}
"$base_python" -I -B - <<'PY'
import platform
import sys

if not (sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
        and sys.prefix == sys.base_prefix and sys.platform == "linux"
        and platform.machine() == "x86_64"):
    raise SystemExit("A non-venv Linux x86_64 CPython 3.12 is required")
PY

pip_source=(--index-url https://pypi.org/simple --timeout 15 --retries 1)
if [[ -n $wheelhouse ]]; then
    wheelhouse=$(cd -- "$wheelhouse" && pwd -P)
    pip_source=(--no-index --find-links "$wheelhouse")
fi

if [[ -e $venv || -L $venv ]]; then
    printf 'Refusing to reuse existing path: %s\n' "$venv" >&2
    exit 1
fi
mkdir -- "$venv"
venv=$(cd -- "$venv" && pwd -P)
python="$venv/bin/python"
"$base_python" -I -B -m venv "$venv"
pip=("$python" -I -B -m pip --isolated --disable-pip-version-check)
"${pip[@]}" install --require-hashes --only-binary=:all: --no-compile \
    --no-cache-dir "${pip_source[@]}" -r "$repo/requirements-cpu.lock.txt"
"${pip[@]}" check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ARROW_IO_THREADS=1 "$python" -I -B - "$venv" <<'PY'
import importlib.util
from io import BytesIO
from pathlib import Path
import site
import sys

import math_verify
import numpy
import pyarrow.parquet
import sympy

root = Path(sys.argv[1]).resolve()
assert Path(sys.prefix).resolve() == root and sys.prefix != sys.base_prefix
assert site.ENABLE_USER_SITE is False
for path in sys.path:
    if {"site-packages", "dist-packages"} & set(Path(path).parts):
        assert Path(path).resolve().is_relative_to(root), path
for mod in (math_verify, sympy, numpy, pyarrow.parquet):
    assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__
for name in ("torch", "transformers", "datasets", "peft", "vllm"):
    assert importlib.util.find_spec(name) is None, name
assert math_verify.verify(math_verify.parse(r"$\frac{1}{2}$"), math_verify.parse("0.5"))

source = pyarrow.table({"sample": [1]})
buffer = BytesIO()
pyarrow.parquet.write_table(source, buffer)
assert pyarrow.parquet.read_table(BytesIO(buffer.getvalue())).equals(source)
PY

printf 'Benchmark Python ready: %s\n' "$python"
