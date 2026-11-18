"""JSON inventory placement tests. No model construction or torch dependency."""
import copy
import json
from pathlib import Path
import unittest

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.placement import adapter_parameter_count, resolve_placement  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INVENTORY = ROOT / "outputs/peft_experiments/_preparation_v1/model_inventory.json"

def entry(name, inputs, outputs, section, block="model.layers.0"):
    return {"name": name, "class": "Linear", "weight_shape": [outputs, inputs],
            "in_features": inputs, "out_features": outputs, "block": block, "section": section}

def fixture():
    return {"formal_adapter_config": {"target_modules": ["q_proj", "v_proj", "up_proj"]},
            "linear_modules": [entry("model.layers.0.self_attn.q_proj", 4, 6, "attention"),
                               entry("model.layers.0.self_attn.v_proj", 4, 2, "attention"),
                               entry("model.layers.0.mlp.up_proj", 4, 8, "mlp"),
                               entry("model.layers.1.linear_attn.in_proj_qkv", 4, 12, "attention", "model.layers.1"),
                               entry("model.layers.1.linear_attn.out_proj", 8, 4, "attention", "model.layers.1"),
                               entry("lm_head", 4, 100, "other", None)]}

class ExperimentPlacementTests(unittest.TestCase):
    def test_placement_names_share_the_config_single_source(self):
        import efficient_llm.training.config as experiment_config  # noqa: E402
        import efficient_llm.training.placement as experiment_placement  # noqa: E402
        self.assertIs(experiment_placement.PLACEMENTS, experiment_config.PLACEMENTS)

    def test_aliases_use_inventory_sections_and_explicit_full_names(self):
        inventory = fixture()
        expected = {"historical": 3, "qv": 2, "attention": 4, "mlp": 1, "all-linear": 5}
        for placement, count in expected.items():
            selected = resolve_placement(inventory, placement)
            self.assertEqual(selected["module_count"], count)
            self.assertEqual(selected["target_modules"], sorted(selected["target_modules"]))
            self.assertNotIn("lm_head", selected["target_modules"])
            self.assertFalse(selected["includes_lm_head"])
            self.assertEqual(adapter_parameter_count(inventory, selected["target_modules"], 7),
                             7 * selected["trainable_parameters_per_rank"])
        attention = resolve_placement(inventory, "attention")
        self.assertIn("model.layers.1.linear_attn.in_proj_qkv", attention["target_modules"])
        self.assertNotIn("model.layers.1.linear_attn.in_proj_qkv", resolve_placement(inventory, "qv")["target_modules"])

    def test_custom_suffix_exact_paths_and_explicit_lm_head(self):
        inventory = fixture()
        target = "model.layers.0.self_attn.q_proj"
        custom = resolve_placement(inventory, "custom", [target, "up_proj"])
        self.assertEqual(set(custom["target_modules"]), {target, "model.layers.0.mlp.up_proj"})
        head = resolve_placement(inventory, "custom", ["lm_head"])
        self.assertEqual(head["target_modules"], ["lm_head"])
        self.assertTrue(head["includes_lm_head"])
        self.assertEqual(adapter_parameter_count(inventory, head["target_modules"], 3), 3 * 104)
        default_custom = resolve_placement(inventory, target_modules=["q_proj"])
        self.assertEqual(default_custom["placement"], "custom")
        with self.assertRaisesRegex(ValueError, "no nn.Linear"):
            resolve_placement(inventory, "custom", ["self_attn.q_proj"])

    def test_target_identity_stable_for_inventory_and_pattern_reordering(self):
        inventory = fixture()
        original = copy.deepcopy(inventory)
        one = resolve_placement(inventory, "custom", ["up_proj", "q_proj"])
        inventory["linear_modules"].reverse()
        two = resolve_placement(inventory, "custom", ["q_proj", "up_proj"])
        self.assertEqual(one["target_identity_sha256"], two["target_identity_sha256"])
        self.assertEqual(one["target_modules"], two["target_modules"])
        self.assertEqual(sorted(inventory["linear_modules"], key=lambda e: e["name"]),
                         sorted(original["linear_modules"], key=lambda e: e["name"]))
        changed = fixture()
        changed["linear_modules"][0].update(in_features=5, weight_shape=[6, 5])
        self.assertNotEqual(resolve_placement(changed, "qv")["target_identity_sha256"],
                            resolve_placement(original, "qv")["target_identity_sha256"])

    def test_unknown_patterns_bad_classes_shapes_and_ambiguous_inputs_rejected(self):
        for placement, patterns in (("unknown", None), ("custom", []), ("custom", ["missing"]),
                                    ("custom", ["q_proj", "q_proj"]), ("custom", [".*proj"]),
                                    ("mlp", ["q_proj"])):
            with self.subTest(placement=placement, patterns=patterns), self.assertRaises(ValueError):
                resolve_placement(fixture(), placement, patterns)
        for change in ({"class": "Embedding"}, {"weight_shape": [2, 2]}, {"block": "unrelated"},
                       {"section": "unknown"}, {"in_features": -1}):
            bad = fixture()
            bad["linear_modules"][0].update(change)
            with self.assertRaises(ValueError):
                resolve_placement(bad, "all-linear")
        bad = fixture()
        bad["linear_modules"].append(copy.deepcopy(bad["linear_modules"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            resolve_placement(bad)
        with self.assertRaises(ValueError):
            adapter_parameter_count(fixture(), ["q_proj"], 8)
        with self.assertRaises(ValueError):
            adapter_parameter_count(fixture(), ["lm_head"], True)

    @unittest.skipUnless(INVENTORY.is_file(), "Preparation inventory is an external generated artifact")
    def test_actual_prepared_qwen_inventory_counts_and_parameter_budgets(self):
        inventory = json.loads(INVENTORY.read_text())
        self.assertEqual(len(inventory["linear_modules"]), 187)
        expected = {"historical": (96, 3194880), "qv": (12, 319488),
                    "attention": (114, 2757120), "mlp": (72, 2654208), "all-linear": (186, 5411328)}
        for placement, (count, parameters) in expected.items():
            selected = resolve_placement(inventory, placement)
            self.assertEqual(selected["module_count"], count)
            self.assertEqual(adapter_parameter_count(inventory, selected["target_modules"], 8), parameters)
            self.assertFalse(selected["includes_lm_head"])
        historical = resolve_placement(inventory)
        self.assertEqual(historical["suffix_counts"], inventory["formal_target_counts"])
        attention = resolve_placement(inventory, "attention")
        self.assertEqual(attention["suffix_counts"]["in_proj_qkv"], 18)
        self.assertEqual(attention["suffix_counts"]["out_proj"], 18)
        self.assertEqual(attention["suffix_counts"]["q_proj"], 6)

if __name__ == "__main__":
    unittest.main()
