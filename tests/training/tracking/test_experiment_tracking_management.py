"""Offline tests: all created/deleted files live in synthetic integration fixtures."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.tracking.cli as tracking  # noqa: E402
from efficient_llm.training.tracking.checkpoints import execute_prune, inspect_checkpoint, plan_prune, verify_relocation  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / 'outputs/peft_experiments/_mlflow_integration_v1'

class MemoryStore:
    def __init__(self, records=()):
        self.data = {(r['kind'], r['id']): deepcopy(r) for r in records}

    def records(self, kind=None):
        return [deepcopy(r) for key, r in sorted(self.data.items()) if kind is None or key[0] == kind]

    def get(self, kind, identity):
        return deepcopy(self.data.get((kind, identity)))

    def upsert(self, records):
        result = []
        for record in records:
            key = record['kind'], record['id']
            self.data[key] = {**self.data.get(key, {}), **deepcopy(record)}
            result.append(deepcopy(self.data[key]))
        return result

class ManagementTests(unittest.TestCase):
    def setUp(self):
        FIXTURES.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='management-', dir=FIXTURES)
        self.home = Path(self.temporary.name)
        self.root = self.home / 'project'
        self.root.mkdir()
        self.tracking_dir = self.root / 'experiment_tracking'
        self.model = self.make_model('parent-0123456789abcdef')
        self.store = MemoryStore([self.model])

    def tearDown(self):
        self.temporary.cleanup()

    def make_model(self, identity, parent=None):
        directory = self.root / 'outputs/peft_experiments' / identity / 'adapter'
        directory.mkdir(parents=True)
        expected = {}
        for name, content in {'adapter_model.safetensors': b'FAKE SYNTHETIC WEIGHTS ' + identity.encode(),
                              'adapter_config.json': b'{"peft_type":"LORA"}',
                              'tara_residual.safetensors': b'FAKE RESIDUAL',
                              'tara_residual.json': b'{"synthetic":true}'}.items():
            (directory / name).write_bytes(content)
            expected[name] = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
        (directory / 'trainer_state.json').write_text('{"keep":true}')
        return {'kind': 'model', 'id': identity, 'model_id': identity,
                'method': 'hybrid', 'rank': 8, 'scope': 'synthetic', 'smoke': False,
                'config': {'method': 'hybrid', 'rank': 8, 'guided_rank': 4},
                'checkpoint_path': str(directory), 'expected_files': expected,
                'checkpoint_status': 'available', 'parent_model_id': parent,
                'self_contained': True, 'incremental': False,
                'created_at': '2026-01-01T12:00:00+00:00',
                'source_paths': [str(directory.parent / 'config.json')]}

    def manage(self, action, **kwargs):
        return tracking.manage_record(self.store, self.store.get('model', self.model['id']), action,
            root=self.root, tracking_dir=self.tracking_dir, **kwargs)

    def test_real_inspection_distinguishes_available_missing_corrupt(self):
        self.assertEqual(inspect_checkpoint(self.model, root=self.root)['checkpoint_status'], 'available')
        weight = Path(self.model['checkpoint_path']) / 'adapter_model.safetensors'
        weight.write_bytes(b'bad')
        self.assertEqual(inspect_checkpoint(self.model, root=self.root)['checkpoint_status'], 'corrupt')
        weight.unlink()
        self.assertEqual(inspect_checkpoint(self.model, root=self.root)['checkpoint_status'], 'incomplete')

    def test_dry_run_never_deletes_or_writes_actions(self):
        result = self.manage('prune')
        self.assertTrue(result['dry_run'])
        self.assertTrue(result['eligible'])
        self.assertTrue((Path(self.model['checkpoint_path']) / 'adapter_model.safetensors').is_file())
        self.assertFalse((self.tracking_dir / 'actions').exists())
        self.assertTrue((self.tracking_dir / '.management.lock').is_file())

    def test_execute_requires_reason(self):
        with self.assertRaisesRegex(ValueError, 'reason'):
            self.manage('prune', execute=True)

    def test_synthetic_prune_keeps_metadata_and_model_lineage(self):
        child = self.make_model('child-0123456789abcdef', self.model['id'])
        self.store.upsert([child])
        result = self.manage('prune', execute=True, reason='synthetic fixture cleanup')
        self.assertTrue(result['executed'])
        directory = Path(self.model['checkpoint_path'])
        self.assertFalse((directory / 'adapter_model.safetensors').exists())
        self.assertFalse((directory / 'tara_residual.safetensors').exists())
        for name in ('adapter_config.json', 'tara_residual.json', 'trainer_state.json'):
            self.assertTrue((directory / name).is_file())
        updated = self.store.get('model', self.model['id'])
        self.assertEqual(inspect_checkpoint(updated, root=self.root)['checkpoint_status'], 'pruned')
        self.assertEqual(self.store.get('model', child['id'])['parent_model_id'], self.model['id'])
        receipts = list((self.tracking_dir / 'actions').glob('*.json'))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())['state'], 'committed')

    def test_stale_caller_cannot_bypass_new_protection(self):
        stale = deepcopy(self.model)
        self.manage('protect', reason='protect after caller read')
        preview = tracking.manage_record(self.store, stale, 'prune', root=self.root,
                                        tracking_dir=self.tracking_dir)
        self.assertFalse(preview['eligible'])
        with self.assertRaisesRegex(ValueError, 'protected'):
            tracking.manage_record(self.store, stale, 'prune', execute=True, reason='stale synthetic caller',
                                   root=self.root, tracking_dir=self.tracking_dir)

    def test_concurrent_stale_preview_serializes_behind_protect_and_lock_reenters(self):
        started, finished = threading.Event(), threading.Event()
        results, failures = [], []
        stale = deepcopy(self.model)
        def query():
            started.set()
            try:
                results.append(tracking.manage_record(self.store, stale, 'prune', root=self.root,
                                                       tracking_dir=self.tracking_dir))
            except Exception as exc:
                failures.append(exc)
            finally:
                finished.set()
        with tracking.management_lock(self.tracking_dir, root=self.root):
            thread = threading.Thread(target=query)
            thread.start()
            self.assertTrue(started.wait(2))
            self.assertFalse(finished.wait(0.05))
            self.manage('protect', reason='serialized concurrent protection')
            tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                                  root=self.root, tracking_dir=self.tracking_dir)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertFalse(results[0]['eligible'])
        self.assertTrue(self.store.get('model', self.model['id'])['management']['protected'])

    def test_shared_checkpoint_alias_protection_activity_and_child_dependencies(self):
        alias = {**deepcopy(self.model), 'id': 'alias-id', 'model_id': 'alias-id',
                 'management': {'protected': True}}
        self.store.upsert([alias])
        preview = self.manage('prune')
        self.assertFalse(preview['eligible'])
        self.assertTrue(any('protected' in reason for reason in preview['blocked_reasons']))
        alias['management'] = {'protected': False}
        alias['active_pid'] = os.getpid()
        self.store.upsert([alias])
        self.assertTrue(any('active' in reason for reason in self.manage('prune')['blocked_reasons']))
        alias['active_pid'] = None
        self.store.upsert([alias])
        child = self.make_model('alias-child', alias['id'])
        child['incremental'] = True
        self.store.upsert([child])
        self.assertTrue(any('incremental' in reason for reason in self.manage('prune')['blocked_reasons']))

    def test_relocate_rejects_target_bound_to_other_model(self):
        destination = self.root / 'outputs/shared-copy'
        shutil.copytree(self.model['checkpoint_path'], destination)
        alias = {**deepcopy(self.model), 'id': 'other-binding', 'checkpoint_path': str(destination)}
        self.store.upsert([alias])
        with self.assertRaisesRegex(ValueError, 'already bound'):
            self.manage('relocate', destination=destination, reason='must reject shared binding')

    def test_malformed_semantic_receipts_warn_without_breaking_sync(self):
        actions = self.tracking_dir / 'actions'
        actions.mkdir(parents=True)
        base = {'schema_version': 1, 'kind': 'model', 'id': self.model['id'], 'action': 'protect',
                'state': 'committed', 'created_at': '2026-01-01T00:00:00+00:00',
                'record_patch': {'management': {'updated_at': '2026-01-01T00:00:00+00:00'}}}
        invalid = [[], {**base, 'id': []}, {**base, 'record_patch': None},
                   {**base, 'created_at': {}}, {**base, 'record_patch': {'management': []}},
                   {**base, 'record_patch': {'management': {'updated_at': base['created_at'], 'protected': 'yes'}}}]
        for index, value in enumerate(invalid):
            (actions / f'bad-{index}.json').write_text(json.dumps(value))
        result = tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                                       root=self.root, tracking_dir=self.tracking_dir)
        self.assertEqual(len(result['warnings']), len(invalid))
        self.assertEqual(result['count'], 1)

    def test_atomic_commit_replace_failure_preserves_prepared_recovery_evidence(self):
        with patch.object(tracking.os, 'replace', side_effect=OSError('synthetic replace failure')):
            with self.assertRaisesRegex(OSError, 'replace failure'):
                self.manage('prune', execute=True, reason='atomic synthetic failure fixture')
        receipts = list((self.tracking_dir / 'actions').glob('*.json'))
        self.assertEqual(len(receipts), 1)
        receipt = json.loads(receipts[0].read_text())
        self.assertEqual(receipt['state'], 'prepared')
        self.assertEqual(set(receipt['expected_deleted_files']),
                         {'adapter_model.safetensors', 'tara_residual.safetensors'})
        self.assertTrue(all(len(item['sha256']) == 64 for item in receipt['prune_plan']['files']))
        self.assertTrue((Path(self.model['checkpoint_path']) / 'adapter_config.json').is_file())
        result = tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                                       root=self.root, tracking_dir=self.tracking_dir)
        self.assertTrue(any('incomplete management action' in warning for warning in result['warnings']))

    def test_partial_delete_keeps_prepared_receipt(self):
        def partial(record, records, **kwargs):
            (Path(record['checkpoint_path']) / 'adapter_model.safetensors').unlink()
            raise OSError('synthetic partial delete')
        with patch.object(tracking, 'execute_prune', side_effect=partial):
            with self.assertRaisesRegex(OSError, 'partial delete'):
                self.manage('prune', execute=True, reason='partial synthetic fixture')
        receipt = json.loads(next((self.tracking_dir / 'actions').glob('*.json')).read_text())
        self.assertEqual(receipt['state'], 'prepared')
        self.assertTrue((Path(self.model['checkpoint_path']) / 'tara_residual.safetensors').exists())

    def test_protected_model_blocks_prune_and_sync_preserves_protection(self):
        self.manage('protect', reason='continuation candidate')
        self.assertFalse(self.manage('prune')['eligible'])
        tracking.sync_records(self.store, {'records': [self.model], 'warnings': ['source warning']},
                              root=self.root, tracking_dir=self.tracking_dir)
        self.assertTrue(self.store.get('model', self.model['id'])['management']['protected'])
        self.manage('unprotect', reason='synthetic release')
        self.assertTrue(self.manage('prune')['eligible'])

    def test_active_pid_and_writer_evaluation_block(self):
        for activity in ({'active_pid': os.getpid()}, {'active_writer': True}):
            evaluation = {'kind': 'evaluation', 'id': 'eval', 'model_id': self.model['id'], **activity}
            plan = plan_prune(self.model, [evaluation], self.root)
            self.assertFalse(plan['eligible'])
            self.assertTrue(any('active' in r for r in plan['blocked_reasons']))

    def test_active_continuation_child_blocks_ancestor(self):
        child = self.make_model('active-child-0123456789abcdef', self.model['id'])
        child['active_pid'] = os.getpid()
        self.assertFalse(plan_prune(self.model, [child], self.root)['eligible'])

    def test_untracked_weights_block_prune(self):
        (Path(self.model['checkpoint_path']) / 'adapter_model-extra.bin').write_bytes(b'unknown')
        self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])

    @contextmanager
    def sleeper(self, *arguments):
        process = subprocess.Popen([sys.executable, '-B', '-c',
            "import time; print('ready', flush=True); time.sleep(30)", *arguments],
            cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), 'ready')
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            process.stdout.close()

    def test_unsynced_loading_child_process_absolute_parent_blocks_dry_run(self):
        parent = str(Path(self.model['checkpoint_path']).parent)
        with self.sleeper('--parent-experiment', parent) as process:
            preview = plan_prune(self.model, root=self.root)
            self.assertFalse(preview['eligible'])
            self.assertTrue(any(str(process.pid) in reason for reason in preview['blocked_reasons']))
        self.assertTrue(plan_prune(self.model, root=self.root)['eligible'])
        self.assertTrue((Path(self.model['checkpoint_path']) / 'adapter_model.safetensors').exists())

    def test_relative_parent_and_inline_adapter_loading_processes_block(self):
        relative = str(Path(self.model['checkpoint_path']).parent.relative_to(self.root))
        for arguments in (('--parent-experiment', relative),
                          ('--experiment-dir', relative),
                          ('--adapter_path=' + self.model['checkpoint_path'],)):
            with self.subTest(arguments=arguments), self.sleeper(*arguments):
                self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])

    def test_unrelated_loading_process_does_not_block(self):
        with self.sleeper('--parent-experiment', 'outputs/a-different-model'):
            self.assertTrue(plan_prune(self.model, root=self.root)['eligible'])

    def test_process_access_denied_and_management_exclusion(self):
        from types import SimpleNamespace
        import efficient_llm.training.tracking.checkpoints as checkpoints  # noqa: E402
        process = SimpleNamespace(pid=os.getpid() + 100000,
            cmdline=lambda: ['python', 'efficient_llm.training.runner.py', 'run', '--parent-experiment', 'relative-parent'],
            cwd=lambda: (_ for _ in ()).throw(PermissionError('synthetic denied')),
            name=lambda: 'python')
        fake = SimpleNamespace(process_iter=lambda: iter([process]),
                               AccessDenied=PermissionError, NoSuchProcess=ProcessLookupError)
        with patch.dict(sys.modules, {'psutil': fake}):
            reasons = checkpoints.active_process_reasons(self.model, root=self.root)
            self.assertTrue(any('AccessDenied' in reason for reason in reasons))
            process.cmdline = lambda: ['python', 'efficient_llm.training.runner.py', 'track', 'prune', self.model['id']]
            self.assertEqual(checkpoints.active_process_reasons(self.model, root=self.root), [])
            process.cmdline = lambda: (_ for _ in ()).throw(PermissionError('synthetic denied'))
            self.assertTrue(checkpoints.active_process_reasons(self.model, root=self.root))

    def test_filesystem_owner_blocks_even_with_stale_database(self):
        owner = Path(self.model['checkpoint_path']).parent / '.attempt_owner.json'
        owner.write_text(json.dumps({'pid': os.getpid()}))
        self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])

    def test_nested_active_verification_lock_blocks_but_released_lock_does_not(self):
        import fcntl
        output = Path(self.model['checkpoint_path']).parent / 'full_verification'
        output.mkdir()
        path = output / 'verification_state.lock'
        with path.open('wb') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])
        self.assertTrue(plan_prune(self.model, root=self.root)['eligible'])

    def test_lock_blocks_prune(self):
        (Path(self.model['checkpoint_path']).parent / 'eval.lock').write_text('synthetic lock')
        self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])

    def test_base_unknown_hash_symlink_traversal_and_hardlink_block(self):
        base = {**self.model, 'method': 'base'}
        self.assertFalse(plan_prune(base, root=self.root)['eligible'])
        unknown = deepcopy(self.model)
        unknown['expected_files']['adapter_model.safetensors']['sha256'] = None
        self.assertFalse(plan_prune(unknown, root=self.root)['eligible'])
        traversal = deepcopy(self.model)
        traversal['expected_files']['../escape.bin'] = {'sha256': 'a' * 64}
        self.assertFalse(plan_prune(traversal, root=self.root)['eligible'])
        directory = Path(self.model['checkpoint_path'])
        link = directory.parent / 'link'
        link.symlink_to(directory, target_is_directory=True)
        self.assertFalse(plan_prune({**self.model, 'checkpoint_path': str(link)}, root=self.root)['eligible'])
        os.link(directory / 'adapter_model.safetensors', directory / 'hardlinked-copy')
        self.assertFalse(plan_prune(self.model, root=self.root)['eligible'])

    def test_incremental_unknown_or_missing_child_blocks_ancestor(self):
        child = self.make_model('child-0123456789abcdef', self.model['id'])
        self.assertTrue(plan_prune(self.model, [child], self.root)['eligible'])
        for patch in ({'incremental': True}, {'self_contained': None}, {'checkpoint_path': str(self.home / 'absent')}):
            self.assertFalse(plan_prune(self.model, [{**child, **patch}], self.root)['eligible'])

    def test_relocate_verified_target_never_moves_and_sync_preserves_path(self):
        destination = self.root / 'outputs/new-location'
        shutil.copytree(self.model['checkpoint_path'], destination)
        result = self.manage('relocate', destination=destination, reason='synthetic copy')
        self.assertEqual(result['record']['checkpoint_path'], str(destination))
        self.assertTrue(Path(self.model['checkpoint_path']).is_dir())
        tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                              root=self.root, tracking_dir=self.tracking_dir)
        self.assertEqual(self.store.get('model', self.model['id'])['checkpoint_path'], str(destination))

    def test_external_relocation_readonly_and_external_prune_rejected(self):
        # This is outside the synthetic project root, but still inside our allowed fixture tempdir.
        destination = self.home / 'external-disk-copy'
        shutil.copytree(self.model['checkpoint_path'], destination)
        result = self.manage('relocate', destination=destination, reason='external disk fixture')
        self.assertEqual(result['record']['checkpoint_status'], 'available')
        preview = self.manage('prune')
        self.assertFalse(preview['eligible'])
        with self.assertRaises(ValueError):
            self.manage('prune', execute=True, reason='must reject external execute')
        self.assertTrue((destination / 'adapter_model.safetensors').exists())

    def test_missing_or_pruned_relocation_restores_available(self):
        destination = self.home / 'restore-copy'
        shutil.copytree(self.model['checkpoint_path'], destination)
        self.manage('prune', execute=True, reason='synthetic fixture pruning')
        result = self.manage('relocate', destination=destination, reason='recover verified copy')
        self.assertEqual(result['record']['checkpoint_status'], 'available')
        self.assertFalse(result['record']['managed_pruned'])
        self.assertFalse(result['record']['management']['pruned'])

    def test_relocate_mismatch_or_extra_weights_rejected(self):
        destination = self.home / 'bad-copy'
        shutil.copytree(self.model['checkpoint_path'], destination)
        (destination / 'adapter_model.safetensors').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            verify_relocation(self.model, destination, self.root)
        shutil.copy2(Path(self.model['checkpoint_path']) / 'adapter_model.safetensors', destination)
        (destination / 'adapter_model-extra.bin').write_bytes(b'unexpected')
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            verify_relocation(self.model, destination, self.root)

    def test_receipts_restore_management_after_store_rebuild(self):
        self.manage('protect', reason='recover protection')
        new_store = MemoryStore()
        result = tracking.sync_records(new_store, {'records': [self.model], 'warnings': ['warning']},
                                       root=self.root, tracking_dir=self.tracking_dir)
        self.assertEqual(result['warnings'], ['warning'])
        self.assertTrue(new_store.get('model', self.model['id'])['management']['protected'])
        tracking.sync_records(new_store, {'records': [self.model], 'warnings': []},
                              root=self.root, tracking_dir=self.tracking_dir)
        self.assertEqual(len(new_store.records()), 1)

    def test_pending_strict_protocol_and_full_verification(self):
        model = {**self.model, 'scope': 'production'}
        identity = {'protocol_sha256': 'a' * 64, 'manifest_sha256': 'b' * 64}
        full = {'kind': 'evaluation', 'id': 'full', 'model_id': model['id'],
                'verified_full_test': True, **identity}
        self.assertEqual(tracking.pending_models([model, full], identity), [])
        for patch in ({'verified_full_test': False}, {'protocol_sha256': 'c' * 64},
                      {'manifest_sha256': 'd' * 64}, {'verified_full_test': 'true'}):
            self.assertEqual(len(tracking.pending_models([model, {**full, **patch}], identity)), 1)
        self.assertEqual(tracking.pending_models([self.model], identity), [])

    def test_dev_threshold_excludes_screen_and_sort_filters(self):
        model = {**self.model, 'scope': 'production'}
        dev = {'kind': 'evaluation', 'id': 'dev', 'model_id': model['id'],
               'evaluation_scope': 'dev', 'split': 'train', 'metrics': {'accuracy': 0.25},
               'status': 'completed', 'integrity': {'passed': True}}
        screen = {**dev, 'id': 'screen', 'evaluation_scope': 'screen', 'split': 'test',
                  'metrics': {'accuracy': 0.99}}
        rows = tracking.pending_models([model, dev, screen], {'protocol_sha256': 'a', 'manifest_sha256': 'b'})
        args = argparse.Namespace(rank=8, method='hybrid', dev_min=0.2, include_smoke=False,
                                  created_after='2026-01-01', created_before='2026-01-02', sort='-dev_accuracy')
        self.assertEqual(len(tracking.filter_records(rows, args)), 1)
        args.dev_min = 0.3
        self.assertEqual(tracking.filter_records(rows, args), [])

    def test_invalid_dev_accuracy_is_not_used_for_filtering(self):
        model = {**self.model, 'scope': 'production'}
        invalid = {'kind': 'evaluation', 'id': 'invalid-dev', 'model_id': model['id'],
                   'evaluation_scope': 'dev', 'split': 'train', 'metrics': {'accuracy': 0.99},
                   'status': 'failed', 'integrity': {'passed': False}}
        self.assertIsNone(tracking._dev_accuracy(model['id'], [model, invalid]))
        invalid.update(status='completed')
        self.assertIsNone(tracking._dev_accuracy(model['id'], [model, invalid]))

    def test_query_rank_prefilters_before_large_checkpoint_hashing(self):
        other = self.make_model('rank4-synthetic')
        other['rank'] = 4
        self.store.upsert([other])
        parser = argparse.ArgumentParser()
        tracking.add_parser(parser.add_subparsers(dest='command', required=True))
        args = parser.parse_args(['track', 'list', '--rank', '4', '--include-smoke'])
        original = tracking._refresh
        with patch.object(tracking, '_refresh', wraps=original) as refresh, redirect_stdout(io.StringIO()):
            result = tracking.dispatch(args, root=self.root, store=self.store)
        self.assertEqual([r['id'] for r in result], [other['id']])
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual(refresh.call_args.args[0]['id'], other['id'])

    def test_lineage_stable_and_cycles_rejected(self):
        child = self.make_model('child-0123456789abcdef', self.model['id'])
        chain = tracking.lineage([self.model, child], child['id'])
        self.assertEqual([r['id'] for r in chain['ancestors']], [child['id'], self.model['id']])
        with self.assertRaisesRegex(ValueError, 'cycle'):
            tracking.lineage([{**self.model, 'parent_model_id': child['id']}, child], child['id'])

    def test_alias_resolution_ambiguity(self):
        self.assertEqual(tracking.resolve_record(self.store, 'model', 'parent-012')['id'], self.model['id'])
        self.assertEqual(tracking.resolve_record(self.store, 'model', '0123456789abcdef')['id'], self.model['id'])
        second = {**self.model, 'id': 'other-id'}
        self.store.upsert([second])
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            tracking.resolve_record(self.store, 'model', '0123456789abcdef')

    def test_parser_dispatch_structured_json_and_base_external_preserved(self):
        parser = argparse.ArgumentParser()
        tracking.add_parser(parser.add_subparsers(dest='command', required=True))
        args = parser.parse_args(['track', '--tracking-dir', str(self.tracking_dir), 'list', '--include-smoke'])
        output = io.StringIO()
        with redirect_stdout(output):
            result = tracking.dispatch(args, root=self.root, store=self.store)
        self.assertEqual(json.loads(output.getvalue()), tracking.compact_output('list', result))
        self.assertIn('expected_files', result[0])
        self.assertEqual(args.tracking_dir, str(self.tracking_dir))
        base = {'kind': 'model', 'id': 'base-x', 'method': 'base', 'checkpoint_status': 'external', 'checkpoint_path': None}
        self.assertEqual(tracking._refresh(base, self.root)['checkpoint_status'], 'external')

    def test_default_compact_print_and_explicit_details_keep_api_records(self):
        full = deepcopy(self.model)
        full.update(snapshots={'summary': {'raw': 'large'}}, rows_metadata=[{'raw': 'row'}])
        self.store.upsert([full])
        parser = argparse.ArgumentParser()
        tracking.add_parser(parser.add_subparsers(dest='command', required=True))
        for details in (False, True):
            arguments = ['track', 'list', '--include-smoke'] + (['--details'] if details else [])
            output = io.StringIO()
            with redirect_stdout(output):
                result = tracking.dispatch(parser.parse_args(arguments), root=self.root, store=self.store)
            printed = json.loads(output.getvalue())[0]
            self.assertEqual('snapshots' in printed, details)
            self.assertEqual('rows_metadata' in printed, details)
            self.assertIn('snapshots', result[0])
        summary = tracking.compact_output('sync', {'records': [full], 'count': 1, 'warnings': ['warning']})
        self.assertNotIn('records', summary)
        self.assertEqual(summary['counts_by_kind'], {'model': 1})
        self.assertEqual(summary['warnings'], ['warning'])
        show = tracking.compact_output('show', full)
        self.assertIn('config', show)
        self.assertNotIn('snapshots', show)
        self.assertNotIn('rows_metadata', show)

    def test_none_bytes_supported_and_missing_required_identity_incomplete(self):
        record = deepcopy(self.model)
        for identity in record['expected_files'].values():
            identity['bytes'] = None
        self.assertEqual(inspect_checkpoint(record, root=self.root)['checkpoint_status'], 'available')
        record['expected_files'].pop('adapter_config.json')
        self.assertEqual(inspect_checkpoint(record, root=self.root)['checkpoint_status'], 'incomplete')

    @unittest.skipUnless(os.environ.get('RUN_MLFLOW_MANAGEMENT_INTEGRATION') == '1',
                         'opt-in real MLflow worker; all data remains synthetic')
    def test_real_mlflow_bridge_management_roundtrip(self):
        from efficient_llm.training.tracking.mlflow_store import TrackingStore  # noqa: E402
        self.store = TrackingStore(self.tracking_dir, python=ROOT / '.venv-mlflow/bin/python', root=self.root)
        first = self.store.upsert([self.model])[0]
        self.assertTrue(first['mlflow_run_id'])
        self.manage('protect', reason='MLflow synthetic protection')
        tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                              root=self.root, tracking_dir=self.tracking_dir)
        self.assertTrue(self.store.get('model', self.model['id'])['management']['protected'])
        self.manage('unprotect', reason='MLflow synthetic release')
        destination = self.home / 'mlflow-external-copy'
        shutil.copytree(self.model['checkpoint_path'], destination)
        self.manage('prune', execute=True, reason='MLflow synthetic fixture deletion')
        tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                              root=self.root, tracking_dir=self.tracking_dir)
        self.assertEqual(self.store.get('model', self.model['id'])['checkpoint_status'], 'pruned')
        self.manage('relocate', destination=destination, reason='MLflow verified restore')
        tracking.sync_records(self.store, {'records': [self.model], 'warnings': []},
                              root=self.root, tracking_dir=self.tracking_dir)
        final = self.store.get('model', self.model['id'])
        self.assertEqual(final['checkpoint_status'], 'available')
        self.assertEqual(final['checkpoint_path'], str(destination))
        self.assertFalse(final['managed_pruned'])
        self.assertEqual(final['mlflow_run_id'], first['mlflow_run_id'])
        self.assertEqual(len(self.store.records(kind='model')), 1)

    def test_protocol_identity_uses_internal_protocol_and_raw_manifest_bytes(self):
        manifest = self.home / 'manifest.json'
        manifest.write_text(json.dumps({'scope': 'full', 'protocol_sha256': 'a' * 64}))
        identity = tracking.protocol_identity(manifest)
        self.assertEqual(identity['protocol_sha256'], 'a' * 64)
        self.assertEqual(identity['manifest_sha256'], hashlib.sha256(manifest.read_bytes()).hexdigest())

if __name__ == '__main__':
    unittest.main()
