#!/usr/bin/env bash
# Three independent base -> Vanilla r16 runs. Never split epochs into new stages.
set -Eeuo pipefail
cd /home/caie/projects/qwen3.5-0.8b-lora-cpu-inference

OUT="$PWD/outputs/peft_experiments/lr_r16_2ep_20261107_v1"
# Refuse accidental overwrite/reuse of any earlier suite.
if [[ -e "$OUT" ]]; then
    echo "Output already exists; choose a new OUT instead of overwriting: $OUT" >&2
    exit 1
fi
mkdir "$OUT"
mkdir "$OUT/logs"
PY="$PWD/.venv-tara/bin/python"
DATA="$PWD/outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json"
export HF_HOME="$PWD/.cache/huggingface"
export HF_DATASETS_CACHE="$PWD/.cache/huggingface/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PEFT_TRACKING_DISABLED=0
export PEFT_MLFLOW_TRACKING_DIR="$PWD/experiment_tracking"
export PEFT_MLFLOW_PYTHON="$PWD/.venv-mlflow/bin/python"
trap 'code=$?; echo "FAILED lr=${lr:-setup}, line=$LINENO, exit=$code; later runs NOT started." >&2; exit "$code"' ERR
printf 'learning_rate\tepoch\tadapter_checkpoint\n' > "$OUT/checkpoints.tsv"

for lr in 2e-4 1e-4 5e-5; do
    RUN_PARENT="$OUT/lr_$lr"
    echo "===== START lr=$lr $(date -Is) ====="
    # No --parent-experiment: load the original base and initialize new LoRA.
    # No --steps: one Trainer.train(), 2 complete epochs, normally 128+128 updates.
    "$PY" -u experiment.py run \
        --config "$DATA" --model-name-or-path Qwen/Qwen3.5-0.8B \
        --method vanilla --placement historical --rank 16 --alpha 16 \
        --lora-dropout 0.05 --seed 3407 --sampling-seed 3407 \
        --train-samples 512 --dev-samples 256 --dev-pool-size 1024 \
        --batch-size 1 --gradient-accumulation-steps 4 \
        --max-seq-len 384 --gradient-checkpointing --threads 4 \
        --learning-rate "$lr" --epochs 2 --save-each-epoch \
        --no-dev-evaluation --output-root "$RUN_PARENT" \
        2>&1 | tee "$OUT/logs/lr_$lr.log"

    # Read exact generated experiment/model paths, not guessed UUID/hash names.
    "$PY" - "$RUN_PARENT" "$lr" <<'PY' | tee -a "$OUT/checkpoints.tsv"
import json
from pathlib import Path
import sys
parent, lr = Path(sys.argv[1]), sys.argv[2]
files = list(parent.glob('*/epoch_checkpoints.json'))
assert len(files) == 1, f'Expected one completed training run: {files}'
manifest = json.loads(files[0].read_text())
entries = manifest['epoch_checkpoints']
assert [e['epoch'] for e in entries] == [1, 2]
assert [e['global_step'] for e in entries] == [128, 256]
assert len({e['model_id'] for e in entries}) == 2
proof = manifest['continuity']
assert proof['single_trainer_train_call']
assert not proof['optimizer_reinitialized_between_epochs']
assert not proof['scheduler_reinitialized_between_epochs']
for entry in entries:
    assert entry['completed'] and entry['status'] == 'completed'
    assert entry['training_stage_id'] == manifest['training_stage_id']
    adapter = Path(entry['adapter_path']).resolve()
    assert (adapter / 'adapter_config.json').is_file()
    assert (adapter / 'adapter_model.safetensors').is_file()
    print(f"{lr}\t{entry['epoch']}\t{adapter}")
PY
    echo "===== FINISHED lr=$lr $(date -Is) ====="
done

[[ $(wc -l < "$OUT/checkpoints.tsv") -eq 7 ]]
echo '===== ALL SIX CHECKPOINTS ====='
cat "$OUT/checkpoints.tsv"
echo "Logs: $OUT/logs"
echo 'No dev generation or full-test evaluation was launched.'
