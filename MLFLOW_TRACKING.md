# Local MLflow tracking (metadata only)

## Environment and storage

MLflow **3.18.0** runs in `.venv-mlflow`, separately from the established `.venv-tara` training environment. No PyTorch/Transformers/PEFT/TRL dependency is installed or upgraded by tracking integration.

```bash
cd "$(git rev-parse --show-toplevel)"
python3 -m venv .venv-mlflow
.venv-mlflow/bin/python -m pip install -r requirements-mlflow.lock.txt
.venv-mlflow/bin/python -m pip check
```

The shorter direct dependency is pinned in [requirements-mlflow.txt](<requirements-mlflow.txt>); the complete validated environment is pinned in [requirements-mlflow.lock.txt](<requirements-mlflow.lock.txt>).

- Default database: `experiment_tracking/mlflow.db`, owned entirely by MLflow's normal SQLite schema.
- Metadata artifacts: `experiment_tracking/artifacts/`. These contain configurations, dataset IDs/fingerprints, scalar results, curves, protocols, raw evaluation rows, and immutable JSON record snapshots. **No adapter/base tensor files are uploaded.**
- Manual management receipts: `experiment_tracking/actions/`, for recovering protect/relocate/prune decisions after a database rebuild. This is not a second model ledger.
- Failed hook receipts: `experiment_tracking/sync_failures/`. Original experiment files remain authoritative; retry with `track sync`.
- Existing checkpoints and original experiment files stay in their original output directories. All local tracking data, artifacts, actions, caches and `.venv*` environments are ignored by Git.

Back up the **database, metadata artifacts and action receipts together**, preferably with training/UI/management idle. A copy of only the DB is not a full metadata archive. Never treat metadata artifacts as a model-weight cache to delete.

## Object identities and statuses

Three standard MLflow experiments hold ordinary MLflow Runs:

| MLflow experiment | Entity | Stable identity |
|---|---|---|
| `peft_training` | one training stage | training ID tied to the saved model/stage |
| `peft_model` | base/checkpoint metadata | existing stage ID; older runs use recorded content fingerprints |
| `peft_evaluation` | one protocol + output-prefix evaluation | model ID + protocol fingerprint + output prefix |

`model_id` is **not** `mlflow_run_id`. Parent links always use stable model IDs, never directory-name similarity. Source paths are useful aliases only. Repeated syncs and interrupted evaluation resumes update the same entity Run. Copying/moving a checkpoint does not change its content identity.

Known parent/base/checkpoint identities cannot be erased by a weaker scan or silently rebound to conflicting content. Different checkpoints that reuse a stage ID are rejected. Previously verified scoring evidence cannot be replaced by a contradictory update using the same evaluation ID.

Checkpoint states include `available`, `pruned`, `missing`; additional conservative states include `incomplete`, `corrupt`, `unverified`. The original base is `external` (recorded but not owned by LoRA checkpoint cleanup). `available` requires real identity verification, not merely a completed training status.

Source statuses are preserved. A saved training checkpoint may remain valid if a subsequent optional dev evaluation fails; its `training_status` and overall source status are recorded separately. A failed training stage without a completed checkpoint is never presented as an available completed model.

Evaluation statuses distinguish running, incomplete, completed, invalid and verified. Only **all 1319 natural-order GSM8K test IDs, complete raw rows, original scoring/integrity checks and matching designated frozen protocol** can set `verified_full_test=true`. Dev/screen results never qualify. Missing `####` is not by itself extraction failure: the original boxed/last-number fallbacks still apply.

## Automatic integration and recovery

The original [experiment.py](<experiment.py>) training flow calls best-effort hooks after source manifests are written, after checkpoint validation, and at completed/failed boundaries. The evaluator is wrapped without changing its core generation, prompt, extraction, scoring or resume logic. Cached completed full evaluations also sync without loading a model or generating again.

Hooks invoke the isolated MLflow worker directly against SQLite; **no tracking server/UI is needed while training**. Tracker errors cannot delete a successful checkpoint or replace the original training/evaluation exception. Failures leave a warning and a retry receipt when possible.

```bash
# Initial import or retry/reconcile original experiment manifests.
.venv-tara/bin/python experiment.py track sync

# One experiment or explicitly relocated experiment directory.
.venv-tara/bin/python experiment.py track sync outputs/peft_experiments/EXPERIMENT
```

Configuration hashes, sample selection, Trainer optimizer/loss behavior and checkpoint format are unchanged. Existing complete formal results are revalidated read-only, not regenerated. Historical fields absent from their source stay unknown; in particular, current Git HEAD is not invented as a historical training commit. Future provenance records the actual Git HEAD/dirty status and source-file hashes.

Advanced hook controls:

- `PEFT_TRACKING_DISABLED=1`: disable automatic observer hooks (e.g. legacy unit regression). Explicit `track` commands still work.
- `PEFT_MLFLOW_TRACKING_DIR`: choose a hook's local metadata directory.
- `PEFT_MLFLOW_PYTHON`: choose the isolated worker interpreter.
- `PEFT_TRACKING_INCLUDE_NONPRODUCTION=1`: allow automatic hooks to register synthetic/smoke scopes. Manual history sync retains reliable smoke metadata, separately tagged; ordinary daily queries exclude it.

To demonstrate DB reconstruction without disturbing the current DB, use a new local directory such as `--tracking-dir experiment_tracking/rebuilt`. Copy preserved manual action receipts into that directory before sync if restoring moved/pruned/protected state. Sources and immutable metadata artifacts should be retained/backed up; rebuilding cannot invent genuinely missing historical information.

## Everyday CLI

```bash
.venv-tara/bin/python experiment.py track list
.venv-tara/bin/python experiment.py track show 6f405fb330fd
.venv-tara/bin/python experiment.py track lineage 6f405fb330fd
.venv-tara/bin/python experiment.py track pending

# Select/sort candidates; this never launches a test or chooses models for you.
.venv-tara/bin/python experiment.py track pending --rank 4 --sort=-created_at
.venv-tara/bin/python experiment.py track pending --method vanilla --dev-min 0.2 --sort=-dev_accuracy
.venv-tara/bin/python experiment.py track list --created-after '2026-11-04T00:00:00+08:00'

# Include smoke/synthetic entities explicitly.
.venv-tara/bin/python experiment.py track list --include-smoke

# Revalidate physical availability/disk occupancy.
.venv-tara/bin/python experiment.py track refresh MODEL_ID
```

IDs may be full stable IDs, unambiguous stable-ID prefixes, or unambiguous recorded experiment-directory suffix aliases. Ambiguity is an error; aliases never alter identity or establish parentage. Use timezone-qualified timestamps (`+08:00` for Shanghai). Query output defaults to compact summaries; `--details` exposes complete archived records.

`pending` uses the designated full manifest (default: original formal manifest（本地未发布：`outputs/gsm8k_full_v1/manifest.json`）). Only verified evaluations matching the protocol **and manifest fingerprint** satisfy it. Existing dev scores, available/missing status, rank and configuration are displayed for human selection, not for an automatic nightly scheduler.

## Relocate and pruning

Relocate does **not** move files. First move/copy files yourself, then verify and register the new location:

```bash
.venv-tara/bin/python experiment.py track relocate MODEL_ID /new/checkpoint/directory \
  --reason 'Moved to another disk'
```

The destination's expected config/weight identities must match. External absolute paths are supported for read-only verification, but automatic deletion outside project outputs is refused. A destination already owned by a different model ID is refused; shared physical checkpoint ownership is not silently introduced.

```bash
# Always safe preview; does not delete anything.
.venv-tara/bin/python experiment.py track prune MODEL_ID --dry-run

# Optional manual protection list, persisted in MLflow plus action receipts.
.venv-tara/bin/python experiment.py track protect MODEL_ID --reason 'May continue training'
.venv-tara/bin/python experiment.py track unprotect MODEL_ID --reason 'Explicitly released protection'

# DESTRUCTIVE: only after reviewing preview, explicit ID and reason.
# Do not start a new producer while performing a manual deletion.
.venv-tara/bin/python experiment.py track prune MODEL_ID --execute --reason 'Explicit manual retention decision'
```

No automatic cleanup runs, latest-model selection or retention cap is configured. The execution command is supplied for deliberate future use; this integration task **does not delete real historical weights**.

Before deletion the command checks expected SHA/size, path/symlink/hardlink boundaries, live ownership/PIDs, producer command lines (including model-loading windows), evaluator locks, manual protection, shared-path aliases and child dependencies. Only allowlisted, identity-verified adapter/residual weight files can be removed. Metadata, logs, config, dataset fingerprints, raw evaluations, model nodes and lineage remain. Unknown/incremental dependencies block cleanup. Shared physical ownership blocks cleanup until independent verified copies resolve it.

Management operations share a cross-process lock and re-read protection/dependency state inside it. Receipts are fsynced and atomically published; prepared receipts are retained if a partial OS failure requires explicit recovery. A malformed receipt becomes a warning rather than silently authorizing deletion. Existing training/evaluation producers do not all participate in a common deletion lease: avoid starting new producers concurrently with a manual `--execute`. Default dry-run remains the recommended first step.

## MLflow UI (optional, not required for writes)

```bash
cd "$(git rev-parse --show-toplevel)"
.venv-mlflow/bin/mlflow ui \
  --backend-store-uri "sqlite:///$PWD/experiment_tracking/mlflow.db" \
  --host 127.0.0.1 --port 5000
```

Open **http://127.0.0.1:5000**. This is a separate optional MLflow UI, not a replacement for the existing DSH GUI. Do not expose it to the network without authentication/reverse-proxy planning.

Run names/tags identify entity kinds and stable IDs, scalar parameters/metrics are queryable, and metadata artifacts retain the full source snapshots and curves. MLflow Registry/Projects are intentionally not required and no PEFT format conversion is performed.
