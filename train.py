#!/usr/bin/env python3
"""CPU GSM8K SFT through the public Transformers, TRL and PEFT APIs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from common import (MemoryMonitor, chat_text, configure_runtime, directory_bytes,
                    gsm8k_subset, load_model, math_prompt, write_json)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--output_dir", default="outputs/smoke")
    p.add_argument("--run_name", default="smoke")
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--max_seq_length", type=int, default=384)
    p.add_argument("--train_samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--target_modules", nargs="+", default=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--results_dir", default="outputs/experiments")
    args = p.parse_args()
    results_dir = Path(args.results_dir)
    configure_runtime(args.threads, args.seed)
    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import DataCollatorForSeq2Seq, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    result_path = results_dir / ("train_" + args.run_name + "_summary.json")
    if result_path.exists() or Path(args.output_dir).exists():
        raise FileExistsError("Refusing to overwrite an existing experiment")
    start_all = time.perf_counter()
    with MemoryMonitor() as memory:
        model, tokenizer = load_model(args.model_name_or_path)
        modules = {name: mod for name, mod in model.named_modules()
                   if name.rsplit(".", 1)[-1] in args.target_modules}
        counts = Counter(name.rsplit(".", 1)[-1] for name in modules)
        inspection = {"requested_targets": args.target_modules,
                      "hit_counts": {name: counts[name] for name in args.target_modules},
                      "matched_module_count": len(modules),
                      "matched_modules": {n: type(m).__name__ for n, m in modules.items()}}
        write_json(results_dir / ("lora_module_inspection_" + args.run_name + ".json"), inspection)
        if not modules or any(not isinstance(m, torch.nn.Linear) for m in modules.values()):
            raise ValueError("Missing targets or non-linear match; inspect saved module inventory")
        active_targets = [name for name in args.target_modules if counts[name]]
        base_parameters = sum(x.numel() for x in model.parameters())
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
            target_modules=active_targets, task_type=TaskType.CAUSAL_LM))
        model.config.use_cache = False
        if not args.no_gradient_checkpointing:
            model.enable_input_require_grads()
        trainable, total = model.get_nb_trainable_parameters()
        parameter_info = {"base_parameters": base_parameters, "total_parameters": total,
                          "trainable_parameters": trainable,
                          "trainable_percentage": 100 * trainable / total,
                          "target_modules": active_targets, "target_hit_counts": dict(counts),
                          "r": 8, "alpha": 16, "dropout": 0.05, "bias": "none"}
        model.print_trainable_parameters()
        ds = gsm8k_subset("train", args.train_samples, args.seed)
        lengths, records, manifest = [], [], []
        for row in ds:
            messages = [{"role": "user", "content": math_prompt(row["question"])},
                        {"role": "assistant", "content": row["answer"]}]
            text = chat_text(tokenizer, messages)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            lengths.append(len(ids))
            ids = ids[:args.max_seq_length]
            # Full causal-LM SFT, explicitly including question and answer tokens.
            records.append({"input_ids": ids, "attention_mask": [1]*len(ids), "labels": ids.copy()})
            manifest.append({"sample_id": row["sample_id"], "question": row["question"],
                             "answer": row["answer"], "tokens": lengths[-1]})
        stats = {"samples": len(lengths), "min": min(lengths),
                 "median": float(np.median(lengths)), "p90": float(np.percentile(lengths, 90)),
                 "p95": float(np.percentile(lengths, 95)), "max": max(lengths),
                 "max_seq_length": args.max_seq_length,
                 "over_limit_count": sum(n > args.max_seq_length for n in lengths),
                 "over_limit_ratio": sum(n > args.max_seq_length for n in lengths)/len(lengths),
                 "seed": args.seed, "loss_mask": "full sequence, pad labels -100",
                 "truncation": "right truncation"}
        write_json(results_dir / ("token_length_stats_" + args.run_name + ".json"), stats)
        write_json(results_dir / ("train_manifest_" + args.run_name + ".json"), manifest)
        print("TOKEN_STATS", json.dumps(stats), flush=True)

        class Timings(TrainerCallback):
            def __init__(self):
                self.steps = []
            def on_step_begin(self, a, state, control, **kwargs):
                self.start = time.perf_counter()
            def on_log(self, a, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    item = {"step": state.global_step, "seconds": time.perf_counter()-self.start,
                            **logs}
                    self.steps.append(item)
                    print("STEP", json.dumps(item), flush=True)

        timings = Timings()
        config = SFTConfig(
            output_dir=args.output_dir, use_cpu=True,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate, max_steps=args.max_steps,
            max_length=args.max_seq_length, packing=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            gradient_checkpointing=not args.no_gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=False, fp16=False, optim="adamw_torch", lr_scheduler_type="constant",
            warmup_steps=0, logging_steps=1, save_strategy="no",
            report_to="none", dataloader_pin_memory=False, dataloader_num_workers=0,
            seed=args.seed, data_seed=args.seed, disable_tqdm=True,
        )
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, args=config,
            train_dataset=Dataset.from_list(records),
            data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
            callbacks=[timings])
        write_json(results_dir / ("train_" + args.run_name + "_config.json"), {
            "cli": vars(args), "sft_config": config.to_dict(), "lora": parameter_info,
            "dtype": "float32", "optimizer": "torch.optim.AdamW"})
        before_training = memory.process.memory_info().rss
        start = time.perf_counter()
        print("TRAIN_START rss_bytes=" + str(before_training), flush=True)
        result = trainer.train()
        train_seconds = time.perf_counter()-start
        # Save the adapter, tokenizer and public Trainer state. No private save APIs.
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        trainer.save_state()
        trainer.save_metrics("train", result.metrics)
    summary = {"status": "completed", "config": vars(args), "model": args.model_name_or_path,
               "parameters": parameter_info, "token_lengths": stats, "steps": timings.steps,
               "completed_steps": trainer.state.global_step, "train_seconds": train_seconds,
               "seconds_per_step": train_seconds/trainer.state.global_step,
               "total_wall_seconds": time.perf_counter()-start_all,
               "rss_before_training_bytes": before_training, "memory": memory.as_dict(),
               "checkpoint_bytes": directory_bytes(args.output_dir),
               "start_loss": timings.steps[0]["loss"], "final_loss": timings.steps[-1]["loss"],
               "trainer_metrics": result.metrics}
    write_json(result_path, summary)
    print(f"Saved experiment summary: {result_path}", flush=True)


if __name__ == "__main__":
    main()
