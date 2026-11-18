"""Execute only a fake interpreter to test shell ordering, failure, and six paths."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from efficient_llm.core.common import ROOT  # noqa: E402


class LearningRateScriptTests(unittest.TestCase):
    def run_script(self, fail_lr=None):
        namespace = ROOT / 'outputs/peft_experiments/_epoch_checkpoint_tests_v1'
        namespace.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='synthetic-shell-', dir=namespace)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'outputs/peft_experiments').mkdir(parents=True)
        fake = root / 'fake_python'
        fake.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args and args[0] == '-':
    os.execv(sys.executable, [sys.executable, *args])
with open('calls.jsonl', 'a') as f:
    f.write(json.dumps(args) + '\\n')
lr = args[args.index('--learning-rate') + 1]
if os.environ.get('MOCK_LR_FAILURE') == lr:
    raise SystemExit(37)
run = Path(args[args.index('--output-root') + 1]) / 'synthetic-run'
entries = []
for epoch in (1, 2):
    experiment = run / 'epochs/epoch-1' if epoch == 1 else run
    adapter = experiment / 'adapter'
    adapter.mkdir(parents=True)
    (adapter / 'adapter_config.json').write_text('{{}}')
    (adapter / 'adapter_model.safetensors').write_bytes(b'synthetic fixture, not a model')
    entries.append({{'epoch':epoch, 'global_step':128*epoch, 'model_id':f'fixture-{{lr}}-{{epoch}}',
                    'training_stage_id':'fixture-stage', 'adapter_path':str(adapter),
                    'completed':True, 'status':'completed'}})
(run / 'epoch_checkpoints.json').write_text(json.dumps({{'training_stage_id':'fixture-stage',
    'epoch_checkpoints':entries, 'continuity':{{'single_trainer_train_call':True,
    'optimizer_reinitialized_between_epochs':False,'scheduler_reinitialized_between_epochs':False}}}}))
''')
        fake.chmod(0o755)
        source = (ROOT / 'run_lora_lr_compare_2ep_v1.sh').read_text()
        source = source.replace('/home/caie/projects/qwen3.5-0.8b-lora-cpu-inference', str(root))
        source = source.replace('PY="$PWD/.venv-tara/bin/python"', 'PY="$PWD/fake_python"')
        script = root / 'test-suite.sh'
        script.write_text(source)
        env = {**os.environ, 'MOCK_LR_FAILURE': fail_lr or ''}
        result = subprocess.run(['bash', str(script)], cwd=root, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        calls = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
        return root, result, calls

    def test_three_ordered_base_runs_output_six_exact_paths(self):
        root, result, calls = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([args[args.index('--learning-rate') + 1] for args in calls], ['2e-4', '1e-4', '5e-5'])
        self.assertTrue(all('--parent-experiment' not in args and '--steps' not in args for args in calls))
        self.assertTrue(all('--save-each-epoch' in args and '--no-dev-evaluation' in args for args in calls))
        table = root / 'outputs/peft_experiments/lr_r16_2ep_20261107_v1/checkpoints.tsv'
        rows = table.read_text().splitlines()
        self.assertEqual(len(rows), 7)
        paths = [line.split('\t')[2] for line in rows[1:]]
        self.assertEqual(len(set(paths)), 6)
        self.assertTrue(all(Path(path).is_absolute() and Path(path).is_dir() for path in paths))
        self.assertTrue(all(path in result.stdout for path in paths))

    def test_first_training_failure_stops_later_learning_rates(self):
        root, result, calls = self.run_script(fail_lr='2e-4')
        self.assertEqual(result.returncode, 37)
        self.assertEqual(len(calls), 1)
        self.assertIn('later runs NOT started', result.stderr)
        logs = root / 'outputs/peft_experiments/lr_r16_2ep_20261107_v1/logs'
        self.assertTrue((logs / 'lr_2e-4.log').exists())
        self.assertFalse((logs / 'lr_1e-4.log').exists())
        self.assertFalse((logs / 'lr_5e-5.log').exists())


if __name__ == '__main__':
    unittest.main()
