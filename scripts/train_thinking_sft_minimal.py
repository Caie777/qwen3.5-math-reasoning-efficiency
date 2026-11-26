"""Run the single approved 16-update Thinking LoRA stage with frozen token labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from scripts.evaluate_thinking_sft import OUTPUTS, SNAPSHOT
from efficient_llm.core.common import configure_runtime, load_model, load_tokenizer, write_json
from efficient_llm.training.runtime import train_adapter

DATA_SHA = '94edcdacf90d35c7f057c7b66221fd757650094f9353302967c5df69970f9a99'
SPEC = dict(epochs=1, steps=16, gradient_accumulation_steps=4, batch_size=1,
            learning_rate=1e-4, max_seq_len=512, gradient_checkpointing=True, seed=3407)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=OUTPUTS / 'thinking_sft_minimal_v1')
    args = p.parse_args()
    root = args.root.resolve()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    raw = (root / 'data.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError('Unapproved training data bytes')
    receipt = json.loads((root / 'data_validation.json').read_text())
    if receipt['data_sha256'] != DATA_SHA or receipt['format']['truncated'] != 0:
        raise ValueError('Missing or mismatched format acceptance')
    if not SNAPSHOT.is_dir():
        raise FileNotFoundError(f'Frozen local base snapshot missing: {SNAPSHOT}; set THINKING_SNAPSHOT')
    frozen = json.loads(raw)
    if tuple(len(frozen[k]) for k in ('train', 'dev_on', 'dev_off')) != (64, 16, 8):
        raise ValueError('Wrong frozen sample counts')
    if (root / 'adapter').exists():
        raise FileExistsError('Refusing to replace an adapter')
    with (root / 'training.claim').open('x') as handle:
        handle.write(DATA_SHA + '\n')

    import psutil
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, TrainerCallback

    configure_runtime(threads=4, seed=SPEC['seed'])
    started = time.monotonic()
    process = psutil.Process()
    initial_swap = psutil.swap_memory().used

    def guard():
        if (process.memory_info().rss >= 9 * 2**30 or psutil.virtual_memory().available < 2**30
                or psutil.swap_memory().used > initial_swap + 256 * 2**20):
            raise MemoryError('Thinking SFT memory stop')
        if time.monotonic() - started >= 1200:
            raise TimeoutError('Thinking SFT 20-minute budget exceeded')

    class Guard(TrainerCallback):
        def on_substep_end(self, *args, **kwargs):
            guard()

        def on_step_end(self, *args, **kwargs):
            guard()

    guard()
    tokenizer = load_tokenizer(str(SNAPSHOT))
    rows = frozen['train']
    features = [{k: r[k] for k in ('input_ids', 'attention_mask', 'labels')} for r in rows]
    short, long = min(features, key=lambda a: len(a['input_ids'])), max(features, key=lambda a: len(a['input_ids']))
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, return_tensors='pt')
    batch = collator([short, long])
    for i, row in enumerate((short, long)):
        length = len(row['input_ids'])
        if (batch['labels'][i, :length].tolist() != row['labels']
                or (batch['labels'][i, length:] != -100).any()
                or (batch['attention_mask'][i, length:] != 0).any()
                or tokenizer.eos_token_id not in row['labels']):
            raise ValueError('Actual training collator does not preserve the accepted labels')
    ds = Dataset.from_list(features)
    lengths = [{'sample_id': r['sample_id'], 'raw_length': len(r['input_ids']),
                'training_length': len(r['input_ids']), 'supervised_tokens': sum(x != -100 for x in r['labels'])}
               for r in rows]
    model, _ = load_model(str(SNAPSHOT))
    targets = [name for name, _ in model.named_modules() if name.endswith(('.q_proj', '.v_proj'))]
    if not targets:
        raise RuntimeError('No target projections matched')
    lora = LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=['q_proj', 'v_proj'], bias='none')
    model = get_peft_model(model, lora)
    lora_record = {key: sorted(val) if isinstance(val, set) else val for key, val in lora.to_dict().items()}
    write_json(root / 'training_spec.json', {'spec': SPEC, 'target_modules': targets, 'lora': lora_record,
               'snapshot': str(SNAPSHOT), 'data_sha256': DATA_SHA, 'threads': 4, 'dtype': 'float32'})
    guard()
    train_adapter(model, tokenizer, rows, SPEC, root, prepared=(ds, lengths), extra_callbacks=[Guard()])


if __name__ == '__main__':
    main()
