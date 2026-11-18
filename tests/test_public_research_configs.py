"""Public clean-clone metadata/bootstrap checks: no downloads/models/training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import efficient_llm.core.common as common  # noqa: E402
import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.training.config import resolve_spec  # noqa: E402
from efficient_llm.training.evaluation_runner import verification_protocol  # noqa: E402
from gsm8k_full_benchmark import protocol_sha256

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/research'


class PublicResearchConfigTests(unittest.TestCase):
    def test_model_revision_is_pinned_only_for_original_hub_model(self):
        self.assertEqual(common.model_revision_kwargs('Qwen/Qwen3.5-0.8B'),
                         {'revision': '2fc06364715b967f1860aea9cf38778875588b17'})
        self.assertEqual(common.model_revision_kwargs('/synthetic/local/merged'), {})

    def test_run_config_works_without_private_default_output_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / 'missing-private-config.json'
            args = experiment.parser().parse_args(['run', '--config', str(CONFIG / 'lora_E_r16_1ep.json')])
            with patch.object(experiment, 'FROZEN_DATA_CONFIG', missing):
                spec = experiment._spec_from_args(args)
        self.assertEqual(spec['train_samples'], 512)
        self.assertEqual(spec['dev_samples'], 256)
        self.assertEqual(len(spec['sampling_identity']['train_sample_ids']), 512)
        self.assertEqual(len(spec['target_modules']), 42)
        self.assertFalse(spec['dev_evaluation'])

    def test_historical_selection_has_public_fallback(self):
        # No model invocation: inventory_model is a fake; ROOT lacks historical outputs.
        with tempfile.TemporaryDirectory() as temp, patch.object(experiment, 'ROOT', Path(temp)), patch.object(experiment, 'inventory_model', return_value={'linear_modules': []}):
            inventory = experiment._inventory(object())
        self.assertEqual(set(inventory['formal_adapter_config']['target_modules']),
                         {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'})

    def test_native_schema_accepts_all_published_run_configs(self):
        paths = sorted(CONFIG.glob('*r16*.json'))
        self.assertEqual(len(paths), 5)
        for path in paths:
            with self.subTest(path=path.name):
                self.assertEqual(resolve_spec(json.loads(path.read_text()))['rank'], 16)

    def test_public_manifest_preserves_protocol_not_historical_file_hash(self):
        frozen = verification_protocol(CONFIG / 'gsm8k_full_protocol.json')
        expected = 'b0a4141347c96e418620a35a0e5592fb009367c48e89f826e39a344bf7c28952'
        self.assertEqual(frozen['protocol_sha256'], expected)
        self.assertEqual(protocol_sha256(frozen['manifest']), expected)
        self.assertEqual(len(frozen['manifest']['rows']), 1319)
        self.assertNotEqual(frozen['manifest_sha256'], 'd4ec6a6ccc98a204477bf02910894ef5515d518f25d955e35d44ced6ccdccf69')
        serialized = json.dumps(frozen['manifest'])
        self.assertNotIn('/home/', serialized)
        self.assertNotIn('lora_artifact', frozen['manifest'])
        self.assertNotIn('cache_dir', frozen['manifest']['dataset'])
        self.assertTrue(all('question' not in row and 'text' not in row for row in frozen['manifest']['rows']))


if __name__ == '__main__':
    unittest.main()
