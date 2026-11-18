"""Pure-JSON experiment specifications; no framework/model imports or execution.

Defaults are an editable experiment plan, never algorithm constants. Run creation
is screening-only and refuses every existing directory; resume is unsupported.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/peft_experiments"
PLACEMENTS = ("historical", "qv", "attention", "mlp", "all-linear", "custom")


@dataclass(frozen=True)
class ExperimentSpec:
    method: str = "vanilla"
    rank: int = 8
    guided_rank: int | None = None
    alpha: float | None = None
    placement: str = "historical"
    target_modules: tuple[str, ...] = ()
    seed: int = 3407
    sampling_seed: int = 3407
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True
    train_samples: int = 256
    dev_samples: int = 64
    steps: int | None = 25
    epochs: float | None = None
    parent_experiment: str | None = None
    learning_rate: float = 2e-4
    max_seq_len: int = 384
    calibration_samples: int = 32
    guided_artifact: str | None = None
    calibration_max_seq_len: int | None = 384
    model_name_or_path: str = "Qwen/Qwen3.5-0.8B"
    threads: int = 4
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    dev_pool_size: int = 1024
    phase: str = "screening"
    max_new_tokens: int = 256
    smoke: bool = False
    dev_evaluation: bool = True
    save_each_epoch: bool = False


def canonical_json(value):
    """Stable UTF-8 JSON; reject NaN/Inf, non-string keys and non-JSON objects."""
    def validate(item):
        if item is None or isinstance(item, (str, bool, int)):
            return
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("JSON identity must contain finite numbers")
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                validate(child)
            return
        if isinstance(item, dict) and all(isinstance(k, str) for k in item):
            for child in item.values():
                validate(child)
            return
        raise ValueError("Identity must be pure JSON with string object keys")
    validate(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def resolve_spec(spec, *, artifact_identity=None, resolved_targets=None,
                 sampling_identity=None, base_identity=None, parent_identity=None,
                 stage_id=None):
    """Resolve method/rank defaults and bind optional guided-artifact identity.

    A guided plan may be resolved before its artifact exists. Its final run ID
    MUST bind content identity before create_run_directory. Binding creates a new
    resolved dict/hash; no artifact is read or created by this module.
    """
    if isinstance(spec, ExperimentSpec):
        source = asdict(spec)
    elif isinstance(spec, dict):
        source = dict(spec)
    else:
        raise TypeError("Expected ExperimentSpec or JSON object")
    names = {f.name for f in fields(ExperimentSpec)}
    derived = {"schema_version", "random_rank", "peft_scaling", "artifact_identity",
               "resolved_target_modules", "sampling_identity", "base_identity",
               "parent_identity", "stage_id"}
    unknown = set(source) - names - derived
    if unknown:
        raise ValueError(f"Unknown experiment fields: {sorted(unknown)}")
    # Dict epoch plans omit the legacy default step cap. Explicit non-null
    # budgets remain mutually exclusive, including on dataclass inputs.
    if source.get("epochs") is not None and "steps" not in source:
        source["steps"] = None
    resolved = asdict(ExperimentSpec(**{k: v for k, v in source.items() if k in names}))
    epochs, steps = resolved["epochs"], resolved["steps"]
    if epochs is not None:
        if steps is not None:
            raise ValueError("steps and epochs are mutually exclusive; set steps=null for epochs")
        if type(epochs) not in (int, float) or not math.isfinite(epochs) or epochs <= 0:
            raise ValueError("epochs must be finite and positive")
        resolved["epochs"] = float(epochs)
    elif steps is None:
        raise ValueError("Specify a positive steps or epochs budget")
    else:
        _integer(steps, "steps")
    if resolved["method"] not in ("vanilla", "tara", "hybrid", "dora"):
        raise ValueError("method must be vanilla, tara, hybrid or dora")
    if resolved["method"] == "dora" and (resolved["parent_experiment"] is not None
            or parent_identity is not None or source.get("parent_identity") is not None):
        raise ValueError("DoRA does not support parent adapters/continuation")
    if resolved["method"] == "dora" and resolved["save_each_epoch"]:
        raise ValueError("DoRA does not support epoch snapshots (save_each_epoch)")
    if resolved["placement"] not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
    if resolved["phase"] not in ("screening", "verification"):
        raise ValueError("phase must be screening or verification")
    if type(resolved["smoke"]) is not bool:
        raise ValueError("smoke must be a boolean")
    if type(resolved["dev_evaluation"]) is not bool:
        raise ValueError("dev_evaluation must be a boolean")
    if type(resolved["save_each_epoch"]) is not bool:
        raise ValueError("save_each_epoch must be a boolean")
    if resolved["save_each_epoch"] and (epochs is None or not float(epochs).is_integer()
                                         or resolved["method"] != "vanilla"):
        raise ValueError("save_each_epoch requires a whole-number epochs budget and Vanilla LoRA")
    if type(resolved["gradient_checkpointing"]) is not bool:
        raise ValueError("gradient_checkpointing must be a boolean")
    dropout = resolved["lora_dropout"]
    if type(dropout) not in (int, float) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("lora_dropout must be finite and satisfy 0 <= p < 1")
    resolved["lora_dropout"] = float(dropout)
    if resolved["calibration_max_seq_len"] is None:
        resolved["calibration_max_seq_len"] = resolved["max_seq_len"]
    for name in ("rank", "train_samples", "dev_samples", "max_seq_len", "threads", "batch_size",
                 "gradient_accumulation_steps", "dev_pool_size", "calibration_max_seq_len", "max_new_tokens"):
        _integer(resolved[name], name)
    _integer(resolved["seed"], "seed", 0)
    _integer(resolved["sampling_seed"], "sampling_seed", 0)
    _integer(resolved["calibration_samples"], "calibration_samples", 0)
    if resolved["smoke"] and (steps is None or steps > 2 or resolved["dev_samples"] > 2):
        raise ValueError("smoke requires explicit steps<=2 and dev_samples<=2; train/calibration identity is unchanged")
    if resolved["max_seq_len"] < 2 or resolved["calibration_max_seq_len"] < 2:
        raise ValueError("Causal-LM sequence lengths must be >=2")
    if resolved["dev_samples"] > resolved["dev_pool_size"]:
        raise ValueError("dev_samples exceeds the fixed dev pool")
    if resolved["calibration_samples"] > resolved["train_samples"]:
        raise ValueError("calibration_samples must not exceed train_samples")
    rank = resolved["rank"]
    guided = resolved["guided_rank"]
    if guided is None:
        guided = 0 if resolved["method"] in ("vanilla", "dora") else rank if resolved["method"] == "tara" else None
    if guided is None:
        raise ValueError("hybrid requires an explicit guided_rank strictly between 0 and rank")
    _integer(guided, "guided_rank", 0)
    if ((resolved["method"] in ("vanilla", "dora") and guided != 0)
            or (resolved["method"] == "tara" and guided != rank)
            or (resolved["method"] == "hybrid" and not 0 < guided < rank)):
        raise ValueError("guided_rank is incompatible with method/rank")
    resolved["guided_rank"] = guided
    alpha = rank if resolved["alpha"] is None else resolved["alpha"]
    for name, value in (("alpha", alpha), ("learning_rate", resolved["learning_rate"])):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        resolved[name] = float(value)
    targets = resolved["target_modules"]
    if (not isinstance(targets, (list, tuple)) or any(not isinstance(t, str) or not t.strip() for t in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("target_modules must be unique nonempty strings")
    if targets and resolved["placement"] == "historical":
        resolved["placement"] = "custom"
    if (resolved["placement"] == "custom") != bool(targets):
        raise ValueError("Only custom placement takes explicit nonempty target_modules")
    resolved["target_modules"] = list(targets)
    model = resolved["model_name_or_path"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model_name_or_path must be nonempty")
    parent = resolved["parent_experiment"]
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError("parent_experiment must be a nonempty path string or null")
    artifact = resolved["guided_artifact"]
    if artifact is not None and (not isinstance(artifact, str) or not artifact.strip()):
        raise ValueError("guided_artifact must be a nonempty path string or null")
    identity = artifact_identity if artifact_identity is not None else source.get("artifact_identity")
    if identity is not None:
        if not isinstance(identity, dict) or not identity:
            raise ValueError("artifact_identity must be a nonempty content-identity object")
        # This is a binding supplied by the artifact reader; path alone is not content identity.
        canonical_json(identity)
        identity = json.loads(canonical_json(identity))
    if not guided and (artifact is not None or identity is not None):
        raise ValueError("Vanilla/DoRA must not bind/use a guided artifact")
    resolved.update(schema_version=1, random_rank=rank - guided,
                    peft_scaling=resolved["alpha"] / rank, artifact_identity=identity)
    targets_binding = resolved_targets if resolved_targets is not None else source.get("resolved_target_modules")
    if targets_binding is not None:
        if (not isinstance(targets_binding, (list, tuple)) or not targets_binding
                or any(not isinstance(n, str) or not n.strip() for n in targets_binding)
                or len(set(targets_binding)) != len(targets_binding)):
            raise ValueError("resolved_targets must be unique nonempty full module names")
        resolved["resolved_target_modules"] = sorted(targets_binding)
    for name, binding in (("sampling_identity", sampling_identity), ("base_identity", base_identity),
                          ("parent_identity", parent_identity)):
        binding = binding if binding is not None else source.get(name)
        if binding is not None:
            if not isinstance(binding, dict) or not binding:
                raise ValueError(f"{name} must be a nonempty JSON object")
            resolved[name] = json.loads(canonical_json(binding))
    parent_binding = resolved.get("parent_identity", {})
    if "use_rslora" in parent_binding:
        if type(parent_binding["use_rslora"]) is not bool:
            raise ValueError("parent_identity.use_rslora must be a boolean")
        if parent_binding["use_rslora"]:
            resolved["peft_scaling"] = resolved["alpha"] / math.sqrt(rank)
    stage = stage_id if stage_id is not None else source.get("stage_id")
    if stage is not None:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("stage_id must be a nonempty string")
        resolved["stage_id"] = stage
    # Empty additive fields must not change already frozen schema-1 hashes.
    for name in ("epochs", "parent_experiment"):
        if resolved[name] is None:
            del resolved[name]
    if resolved["dev_evaluation"]:
        del resolved["dev_evaluation"]
    if not resolved["save_each_epoch"]:
        del resolved["save_each_epoch"]  # Preserve all historical config hashes.
    canonical_json(resolved)
    return resolved


def spec_hash(spec):
    return hashlib.sha256(canonical_json(resolve_spec(spec)).encode("utf-8")).hexdigest()


def experiment_id(spec):
    resolved = resolve_spec(spec)
    return (f"{resolved['method']}-{resolved['placement']}-r{resolved['rank']}-g{resolved['guided_rank']}"
            f"-s{resolved['seed']}-{spec_hash(resolved)[:12]}")


def create_run_directory(spec, output_root=None):
    """Create a NEW screening run only; no resume, model loading or execution."""
    resolved = resolve_spec(spec)
    if resolved["phase"] != "screening":
        raise ValueError("Run creation is screening-only; verification requires a separate explicit stage")
    if (resolved["guided_rank"] and not resolved.get("parent_experiment")
            and (not resolved["guided_artifact"] or not resolved["artifact_identity"])):
        raise ValueError("Bind a guided artifact path AND its verified content identity before creating a run")
    allowed = OUTPUT_ROOT.resolve()
    root = Path(output_root).resolve() if output_root is not None else allowed
    if not allowed.is_relative_to(ROOT.resolve()) or not root.is_relative_to(allowed):
        raise ValueError("Experiment outputs must stay below outputs/peft_experiments")
    run = root / experiment_id(resolved)
    # exist_ok=False is the no-overwrite/no-resume policy, including empty runs.
    run.mkdir(parents=True, exist_ok=False)
    return run
