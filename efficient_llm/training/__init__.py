"""0.8B SFT / PEFT (LoRA, TaRA) / experiment-tracking research pipeline.

Intentionally import-free: importing this package must never pull torch or
create import cycles between the runner, PEFT and tracking subpackages.
Import concrete modules directly, e.g. ``efficient_llm.training.sft``.
"""
