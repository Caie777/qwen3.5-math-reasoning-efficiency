"""Resolve placement aliases to explicit full nn.Linear names from a JSON inventory.

No guessing packed attention projections, model loading or Torch dependency.
Only a custom explicit request may include lm_head or a non-block Linear.
"""
from collections import Counter
import hashlib
import json
import re

from efficient_llm.training.config import PLACEMENTS  # noqa: E402
_LINEAR_CLASSES = {"Linear", "nn.Linear", "torch.nn.Linear", "torch.nn.modules.linear.Linear"}
_NAME = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*\Z")


def _entries(inventory):
    if not isinstance(inventory, dict) or not isinstance(inventory.get("linear_modules"), list):
        raise ValueError("Inventory must provide linear_modules JSON entries")
    entries = inventory["linear_modules"]
    names = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid inventory entry")
        name, shape = entry.get("name"), entry.get("weight_shape")
        if (not isinstance(name, str) or not _NAME.fullmatch(name)
                or entry.get("class") not in _LINEAR_CLASSES
                or not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(type(d) is not int or d <= 0 for d in shape)
                or entry.get("out_features") != shape[0] or entry.get("in_features") != shape[1]):
            raise ValueError(f"Inventory entry must be a valid nn.Linear with matching dimensions: {name}")
        block = entry.get("block")
        if block is not None and (not isinstance(block, str) or not _NAME.fullmatch(block)
                                  or not name.startswith(block + ".")):
            raise ValueError(f"Invalid inventory block path: {name}")
        if entry.get("section") not in ("attention", "mlp", "other"):
            raise ValueError(f"Invalid inventory section: {name}")
        names.append(name)
    if not names or len(set(names)) != len(names):
        raise ValueError("Inventory must contain unique nonempty Linear module names")
    return entries


def _patterns(patterns):
    if (not isinstance(patterns, (tuple, list)) or not patterns
            or any(not isinstance(p, str) or not _NAME.fullmatch(p) for p in patterns)
            or len(set(patterns)) != len(patterns)):
        raise ValueError("Custom targets must be unique literal suffixes or full module paths")
    return list(patterns)


def _match(entries, patterns):
    selected, pattern_matches = set(), {}
    for pattern in patterns:
        # A dotted name is a FULL inventory path, never regex or partial path.
        matched = [e["name"] for e in entries if e["name"] == pattern
                   or ("." not in pattern and e["name"].rsplit(".", 1)[-1] == pattern)]
        if not matched:
            raise ValueError(f"Requested target matched no nn.Linear: {pattern}")
        pattern_matches[pattern] = sorted(matched)
        selected.update(matched)
    return selected, pattern_matches


def resolve_placement(inventory, placement="historical", target_modules=None):
    """Return explicit targets plus counts/shape/parameter-budget provenance.

    Historical suffixes come from inventory.formal_adapter_config, not an assumed
    architecture. Attention includes both linear_attn and self_attn Linear
    modules according to the inspected inventory section; qv means only actual
    q_proj/v_proj, never a slice of packed in_proj_qkv. all-linear is BLOCK-only.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown placement: {placement}")
    entries = _entries(inventory)
    if target_modules and placement == "historical":
        placement = "custom"
    if placement != "custom" and target_modules is not None and target_modules != () and target_modules != []:
        raise ValueError("Explicit targets require custom placement")
    eligible = [e for e in entries if e.get("block") is not None and e["name"].rsplit(".", 1)[-1] != "lm_head"]
    pattern_matches = {}
    if placement == "custom":
        selected, pattern_matches = _match(entries, _patterns(target_modules))
    elif placement == "historical":
        config = inventory.get("formal_adapter_config", {})
        selected, pattern_matches = _match(eligible, _patterns(config.get("target_modules")))
    elif placement == "qv":
        selected, pattern_matches = _match(eligible, ["q_proj", "v_proj"])
    else:
        selected = {e["name"] for e in eligible
                    if placement == "all-linear" or e["section"] == placement}
    if not selected:
        raise ValueError(f"Placement selected no Linear modules: {placement}")
    chosen = sorted((e for e in entries if e["name"] in selected), key=lambda e: e["name"])
    names = [e["name"] for e in chosen]
    description = [{"name": e["name"], "weight_shape": list(e["weight_shape"]),
                    "block": e.get("block"), "section": e["section"]} for e in chosen]
    content = json.dumps(description, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"placement": placement, "target_modules": names, "module_count": len(names),
            "suffix_counts": dict(sorted(Counter(n.rsplit(".", 1)[-1] for n in names).items())),
            "section_counts": dict(sorted(Counter(e["section"] for e in chosen).items())),
            "blocks": sorted({e["block"] for e in chosen if e.get("block") is not None}),
            "selected_modules": description, "pattern_matches": pattern_matches,
            "trainable_parameters_per_rank": sum(e["in_features"] + e["out_features"] for e in chosen),
            "selected_base_weight_parameters": sum(e["in_features"] * e["out_features"] for e in chosen),
            "target_identity_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "includes_lm_head": any(n.rsplit(".", 1)[-1] == "lm_head" for n in names),
            "selection_rule": "explicit nn.Linear full names; only custom permits non-block/lm_head"}


def adapter_parameter_count(inventory, target_modules, rank):
    """Ordinary single-adapter A/B parameter count, excluding frozen base/bias."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    names = _patterns(target_modules)
    entries = _entries(inventory)
    by_name = {e["name"]: e for e in entries}
    if any(name not in by_name for name in names):
        raise ValueError("Parameter counting requires resolved full module names")
    return rank * sum(by_name[name]["in_features"] + by_name[name]["out_features"] for name in names)
