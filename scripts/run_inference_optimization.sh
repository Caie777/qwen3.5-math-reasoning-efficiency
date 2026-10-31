#!/usr/bin/env bash
# A0: platform auto; A1: one logical CPU/core group; A2: leave 1-2 groups free.
# CPU/CORE/SOCKET are exposed OS topology, not proof of host P/E-core identity.
set -euo pipefail
cd "$(dirname "$0")/.."
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS OMP_PROC_BIND GOMP_CPU_AFFINITY
unset VLLM_CPU_KVCACHE_SPACE VLLM_CPU_OMP_THREADS_BIND
BINDING="${BINDING:-A0}"
if [[ "$BINDING" != A0 ]]; then
  export VLLM_CPU_OMP_THREADS_BIND=$("${CPU_PYTHON:-python}" - "$BINDING" <<'PY'
import os,subprocess,sys
mode=sys.argv[1]
if mode not in ('A1','A2'):
    raise SystemExit('BINDING must be A0, A1 or A2')
allowed=set(os.sched_getaffinity(0))
rows=subprocess.check_output(['lscpu','--parse=CPU,CORE,SOCKET'],text=True)
groups={}
for row in rows.splitlines():
    if not row or row.startswith('#'):
        continue
    cpu,core,socket=map(int,row.split(',')[:3])
    if cpu in allowed:
        groups.setdefault((socket,core),[]).append(cpu)
representatives=sorted(min(cpus) for cpus in groups.values())
if mode=='A2':
    reserve=min(2,len(representatives)-1)
    if reserve<1:
        raise SystemExit('A2 needs at least two available core groups')
    representatives=representatives[:-reserve]
if not representatives:
    raise SystemExit('No available CPUs in the exposed topology')
print(','.join(map(str,representatives)))
PY
)
fi
printf 'binding=%s worker_cpu_set=%s batched_tokens=%s prefix_cache=%s\n' \
  "$BINDING" "${VLLM_CPU_OMP_THREADS_BIND:-platform-auto}" "${BATCHED_TOKENS:-default}" "${PREFIX_CACHE:-0}" >&2
exec bash scripts/run_vllm.sh "$@"
