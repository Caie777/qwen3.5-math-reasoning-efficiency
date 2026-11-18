"""Pure configuration tests: never load a model or run calibration/training."""
import unittest

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.presets import preset_settings, settings_diff, validate_study_pair  # noqa: E402
from efficient_llm.training.sft import parse_args  # noqa: E402

class TaraPresetTests(unittest.TestCase):
    def test_historical_defaults_unchanged(self):
        args = parse_args([])
        self.assertEqual((args.lora_init, args.lora_r, args.lora_alpha), ("vanilla", 8, 16))
        self.assertEqual(args.tara_calibration_samples, 256)
        self.assertEqual(args.tara_damping_c, 0.01)

    def test_preset_only_initialization_diff(self):
        left = vars(parse_args(["--preset", "tara-study-vanilla"]))
        right = vars(parse_args(["--preset", "tara-study-tara"]))
        self.assertEqual(validate_study_pair(left, right),
                         {"lora_init": {"left": "vanilla", "right": "tara"}})
        self.assertEqual(left["lora_alpha"], 8)
        self.assertEqual(left["lora_r"], 8)

    def test_does_not_hide_training_differences(self):
        left = preset_settings("tara-study-vanilla")
        right = preset_settings("tara-study-tara")
        right["learning_rate"] *= 2
        self.assertIn("learning_rate", settings_diff(left, right))
        with self.assertRaises(ValueError):
            validate_study_pair(left, right)

    def test_explicit_override_is_recorded_not_hidden(self):
        args = parse_args(["--preset", "tara-study-tara", "--lora_alpha", "12"])
        self.assertEqual(args.lora_alpha, 12)

    def test_fixed_damping(self):
        with self.assertRaises(SystemExit):
            parse_args(["--preset", "tara-study-tara", "--tara_damping_c", "0.02"])

    def test_vanilla_ignores_tara_only_parameters(self):
        args = parse_args(["--lora_init", "vanilla", "--tara_damping_c", "0.2",
                           "--tara_calibration_samples", "-1"])
        self.assertEqual(args.lora_init, "vanilla")

    def test_historical_paths_rejected(self):
        with self.assertRaises(ValueError):
            parse_args(["--preset", "tara-study-tara", "--output_dir", "outputs/mvp"])
        with self.assertRaises(ValueError):
            parse_args(["--lora_init", "tara"])

if __name__ == "__main__":
    unittest.main()
