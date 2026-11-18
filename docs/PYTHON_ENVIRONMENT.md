# Isolated Python environments

## Benchmark: `.venv-cpu`

Use this environment for the HTTP/llama.cpp benchmark and frozen local data. The lock targets Linux/WSL x86-64, CPython 3.12 and glibc 2.28 or later; verified on Ubuntu 24.04 with Python 3.12.3. Install `python3.12-venv` if the system interpreter does not provide `venv`/`ensurepip`.

From the repository root:

```bash
bash scripts/bootstrap_python.sh
# Or, without network access, use a directory containing the locked wheels:
bash scripts/bootstrap_python.sh --wheelhouse /path/to/benchmark-wheels
```

The script refuses to reuse an existing directory; use `--venv .venv-cpu-repro` to verify a fresh install without touching the working environment. It checks wheel hashes, rejects source distributions, runs `pip check`, and smoke-tests the grader and Parquet reader. To prepare a wheelhouse on an Internet-connected machine with the same Python/OS/architecture, run `python3.12 -m pip download --require-hashes --only-binary=:all: -r requirements-cpu.lock.txt -d /path/to/benchmark-wheels`.

Run from the repository root so Python imports this checkout, without installing the project or using an editable-install path hook:

```bash
env -u PYTHONPATH -u PYTHONHOME OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ARROW_IO_THREADS=1 \
  .venv-cpu/bin/python -s -B -m efficient_llm.cli benchmark-run --help
```

The [benchmark lock](../requirements-cpu.lock.txt) contains seven packages: Math-Verify 0.9.0, latex2sympy2-extended 1.11.0, ANTLR4 runtime 4.13.2, SymPy 1.14.0, mpmath 1.3.0, NumPy 2.5.4 and PyArrow 26.0.0. NumPy and PyArrow serve the real frozen Parquet data; fixtures and basic CLI checks can run on stdlib alone. Use the locked grader for comparable MATH scores: without it, some answers fall back to rational/other lower-fidelity paths. Even with it, not every answer can be parsed; check the recorded method and fidelity rather than treating all symbolic scores as exact. There is no Torch, Transformers, PEFT, `datasets`, or vLLM in this environment. Model weights and `llama-server` run outside Python.

## CPU training: a separate fresh venv

The original `.venv-train` has `verified-env.pth` pointing into the predecessor project's `.venv-tara`. It is not an isolated environment and was left untouched. Use `.venv-train-local` instead for this checkout. The [training lock](../requirements-train.lock.txt) retains the legacy runtime versions and pins 58 wheels, including the PyTorch 2.10.0+cpu artifact. A fresh offline installation into `.venv-train-local` passed the wheel-hash check, `pip check`, and isolated imports of Torch, Transformers, datasets, PEFT, TRL, Accelerate, psutil and NumPy. No weights were loaded and no training was run. The lighter [requirements.txt](../requirements.txt) lists direct dependencies only.

Once the native build and model inference are idle, install into a new directory (not the existing `.venv-train`):

```bash
test ! -e .venv-train-local && test ! -L .venv-train-local && (
  unset PYTHONPATH PYTHONHOME
  export PIP_CONFIG_FILE=/dev/null
  python3.12 -I -m venv .venv-train-local &&
    .venv-train-local/bin/python -I -m pip --isolated --disable-pip-version-check \
      install --only-binary=:all: --require-hashes --no-compile -r requirements-train.lock.txt &&
    .venv-train-local/bin/python -I -m pip --isolated --disable-pip-version-check check
)
```

For offline training installation, add `--no-index --find-links /path/to/training-wheels` to the install command. Benchmark, training, vLLM, and MLflow environments are intentionally separate; the training lock does not set the benchmark grading policy or install MLflow.
