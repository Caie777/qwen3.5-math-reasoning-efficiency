"""Paired TaRA study settings and strict, path-independent comparisons."""
from copy import deepcopy
from pathlib import Path

PRESETS = {
    name: {"lora_init": init, "lora_r": 8, "lora_alpha": 8,
           "max_steps": 50, "max_seq_length": 384, "train_samples": 256,
           "seed": 3407, "threads": 4, "gradient_accumulation_steps": 4,
           "learning_rate": 2e-4, "no_gradient_checkpointing": False,
           "tara_calibration_samples": 256, "tara_damping_c": 0.01}
    for name, init in (("tara-study-vanilla", "vanilla"), ("tara-study-tara", "tara"))
}
# The balanced variant is checkpoint-only; original presets/defaults are unchanged.
PRESETS["tara-study-tara-balanced"] = {
    **PRESETS["tara-study-tara"], "tara_calibration_samples": 32,
    "tara_factor_balance": "per_rank_l2",
    # Repo-root relative (presets.py lives at <repo>/efficient_llm/training/peft/).
    "tara_init_checkpoint": str(Path(__file__).resolve().parents[3] /
                                "outputs/tara/formal_v1/tara/init_checkpoint"),
}
# Only location/identity fields are excluded; all actual training settings remain.
IDENTITY_FIELDS = frozenset({"preset", "run_name", "output_dir", "results_dir",
                             "formal_run_dir", "tara_init_checkpoint"})


def preset_settings(name):
    settings = deepcopy(PRESETS[name])
    root = Path("outputs/tara") / name
    settings.update(preset=name, run_name=name, output_dir=str(root / "adapter"),
                    results_dir=str(root / "results"))
    return settings


def comparable_settings(settings):
    return {key: value for key, value in settings.items() if key not in IDENTITY_FIELDS}


def settings_diff(left, right):
    """Return every non-identity difference, never silently hide hyperparameters."""
    left, right = comparable_settings(left), comparable_settings(right)
    return {key: {"left": left.get(key), "right": right.get(key)}
            for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)}


def validate_study_pair(left, right):
    diff = settings_diff(left, right)
    if diff != {"lora_init": {"left": "vanilla", "right": "tara"}}:
        raise ValueError(f"Study pair differs beyond initialization: {diff}")
    return diff


def validate_tara_paths(args):
    if args.preset or args.lora_init == "tara":
        root = Path("outputs/tara").resolve()
        for field in ("output_dir", "results_dir"):
            path = Path(getattr(args, field)).resolve()
            if not path.is_relative_to(root) or path == root:
                raise ValueError(f"{field} must be a new subdirectory of {root}")
