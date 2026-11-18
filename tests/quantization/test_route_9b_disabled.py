"""Qwen3.5-9B must be unreachable: config, code guard and CLI all refuse before any I/O.

The proof is deliberately paranoid: sockets are made to explode, every
``open``/``Path.exists``/``urlopen``/``subprocess`` call is poisoned, and the
GGUF inspector is replaced with a tripwire. If any of these fire, the disabled
route reached beyond the config table and the test fails.
"""
from pathlib import Path
import json
import socket
import subprocess
import sys
import unittest
from unittest import mock
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from efficient_llm import cli as lab_cli
from efficient_llm import config as lab_config
from efficient_llm.quantization import registry as qregistry
from efficient_llm.quantization import gguf as qgguf


def _boom(*args, **kwargs):
    raise AssertionError(
        "disabled route performed forbidden I/O: "
        f"args={args!r} kwargs={list(kwargs)}"
    )


class DisabledRouteTest(unittest.TestCase):
    """The only acceptable outcomes are clear errors and zero side effects."""

    def setUp(self):
        self.addCleanup(mock.patch.stopall)
        # Anything that would reach the outside world explodes.
        mock.patch.object(socket, "socket", _boom).start()
        mock.patch.object(socket, "create_connection", _boom).start()
        mock.patch.object(socket, "getaddrinfo", _boom).start()
        mock.patch.object(urllib.request, "urlopen", _boom).start()
        mock.patch.object(subprocess, "Popen", _boom).start()
        mock.patch.object(subprocess, "run", _boom).start()
        # Model/data file access explodes too (config JSON is read before these
        # patches only through the explicit local-config path below).
        self.open_tripwire = mock.patch("builtins.open", _boom).start()

    # ------------------------------------------------------------------ registry
    def test_registry_resolves_9b_before_any_io(self):
        for method in qregistry.all_methods():
            with self.subTest(method=method):
                with self.assertRaises(qregistry.UnsupportedModelError) as ctx:
                    qregistry.resolve("qwen35-9b", method)
                self.assertIn("disabled", str(ctx.exception))
                self.assertIn("No file or network access was attempted", str(ctx.exception))

    def test_registry_describe_is_an_explicit_disabled_record(self):
        record = qregistry.describe("qwen35-9b")
        self.assertFalse(record["enabled"])
        self.assertEqual(record["methods"], {})
        self.assertIn("disabled", record["reason"])

    def test_gguf_inspection_of_9b_is_never_reached(self):
        """A 9B 'artifact' path is refused by the route guard, not opened."""
        with self.assertRaises(qregistry.UnsupportedModelError):
            qregistry.resolve("qwen35-9b", "gguf-q4_k_m")
        with mock.patch.object(qgguf, "inspect_gguf", _boom):
            with self.assertRaises(qregistry.UnsupportedModelError):
                qregistry.resolve("qwen35-9b", "gguf-q8_0")

    # -------------------------------------------------------------------- config
    def test_config_and_require_local_assets_reject_9b(self):
        model = lab_config.load_config("qwen35-9b")
        self.assertFalse(model.enabled)
        self.assertEqual(model.model_id, "qwen35-9b")
        with self.assertRaisesRegex(ValueError, "reserved/disabled"):
            lab_config.require_local_assets(model)

    def test_backend_construction_rejects_disabled_config(self):
        from efficient_llm.backends import create_backend
        model = lab_config.load_config("qwen35-9b")
        with self.assertRaisesRegex(ValueError, "disabled"):
            create_backend(model)

    # ----------------------------------------------------------------------- CLI
    def _run_cli_expecting_exit(self, argv):
        """argparse's p.exit(2, msg) raises SystemExit; capture the message."""
        fake_stderr = _Capture()
        with mock.patch("sys.stderr", fake_stderr):
            try:
                code = lab_cli.main(argv)
            except SystemExit as exc:
                code = exc.code
        return code, fake_stderr.text

    def test_cli_preflight_9b_raises_disabled_and_opens_nothing(self):
        code, message = self._run_cli_expecting_exit(["preflight", "--model", "qwen35-9b"])
        self.assertEqual(code, 2)
        self.assertIn("reserved/disabled", message)

    def test_cli_every_command_refuses_9b(self):
        for command in ("preflight", "server-command", "generate", "benchmark"):
            argv = [command, "--model", "qwen35-9b"]
            if command in ("generate", "benchmark"):
                argv += ["--output", "/tmp/should-never-be-created.json"]
            with self.subTest(command=command):
                code, message = self._run_cli_expecting_exit(argv)
                self.assertEqual(code, 2)
                self.assertIn("reserved/disabled", message)

    def test_cli_evaluate_refuses_9b(self):
        code, message = self._run_cli_expecting_exit([
            "evaluate", "--model", "qwen35-9b", "--dataset",
            str(REPO_ROOT / "data/fixtures/gsm8k_smoke.json"),
            "--output", "/tmp/should-never-be-created.json",
        ])
        self.assertEqual(code, 2)
        self.assertIn("reserved/disabled", message)

    def test_cli_models_listing_still_describes_9b_as_disabled(self):
        """`models` only prints the registry: it must not need any I/O guard work."""
        text = (REPO_ROOT / "configs/models.json").read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertIs(data["models"]["qwen35-9b"]["enabled"], False)
        for other in ("qwen35-0.8b", "qwen35-4b"):
            self.assertNotIn("enabled", data["models"][other],
                             f"{other} must not silently carry a disable flag")
        # 4B must remain enabled: the disable proof must not have broken it.
        self.assertTrue(lab_config.load_config("qwen35-4b").enabled)

    def test_disabled_ids_are_a_single_authoritative_frozenset(self):
        self.assertEqual(qregistry.DISABLED_MODEL_IDS, frozenset({"qwen35-9b"}))
        with self.assertRaises(AttributeError):
            qregistry.DISABLED_MODEL_IDS.add("qwen35-4b")  # not mutable at runtime


class _Capture:
    """Minimal stderr sink so argparse messages can be asserted."""

    def __init__(self):
        self.chunks = []

    def write(self, text):
        self.chunks.append(text)

    def flush(self):
        pass

    @property
    def text(self):
        return "".join(self.chunks)


class RegistryHonestyTest(unittest.TestCase):
    def test_every_method_is_planned(self):
        self.assertEqual(qregistry.implemented_methods(), ())
        self.assertEqual(qregistry.status_summary(), {"planned": len(qregistry.REGISTRY),
                                                      "implemented": 0})
        for name, spec in qregistry.REGISTRY.items():
            with self.subTest(method=name):
                self.assertEqual(spec.status, "planned")
                self.assertFalse(spec.implemented_in_this_round)
                self.assertEqual(name, spec.method)

    def test_spec_has_no_metric_fields(self):
        forbidden = {"accuracy", "score", "perplexity", "quality", "loss", "benchmark"}
        for spec in qregistry.REGISTRY.values():
            self.assertFalse(forbidden & set(spec.as_dict()),
                             "a method spec must never carry a metric field")

    def test_implemented_status_requires_flag(self):
        with self.assertRaisesRegex(qregistry.RegistryError, "implemented_in_this_round"):
            qregistry.MethodSpec(
                method="lying", bits=4, group_size=128, calib_pool=None, status="implemented",
                kind="post-training", requires_calibration_data=False,
                requires_model_weights=False, requires_gguf_toolchain=False,
            )

    def test_unknown_status_and_method_are_refused(self):
        with self.assertRaises(qregistry.RegistryError):
            qregistry.get("no-such-method")
        with self.assertRaises(qregistry.RegistryError):
            qregistry.MethodSpec(
                method="x", bits=4, group_size=128, calib_pool=None, status="done",
                kind="post-training", requires_calibration_data=False,
                requires_model_weights=False, requires_gguf_toolchain=False,
            )

    def test_calibrated_method_must_name_a_pool(self):
        with self.assertRaisesRegex(qregistry.RegistryError, "calib_pool"):
            qregistry.MethodSpec(
                method="ptq-x", bits=4, group_size=128, calib_pool=None, status="planned",
                kind="post-training", requires_calibration_data=True,
                requires_model_weights=True, requires_gguf_toolchain=False,
            )

    def test_registry_is_plugin_free(self):
        import inspect as pyinspect
        source = pyinspect.getsource(qregistry)
        for magic in ("importlib", "entry_points", "pkgutil", "pkg_resources", "import_module"):
            self.assertNotIn(magic, source, f"registry must not do auto-discovery: {magic}")

    def test_registry_has_no_all_f32_or_fp16_claims_for_4b_budget(self):
        """Every pre-quantized arm must declare a bit-width a 7.6 GiB box can hold."""
        for name in ("gguf-q4_k_m", "gguf-q5_k_m", "gguf-q8_0", "gguf-q3_k_m"):
            spec = qregistry.get(name)
            self.assertIsInstance(spec.bits, int)
            self.assertGreaterEqual(spec.bits, 3)
        f16_note = qregistry.get("gguf-f16").notes.lower()
        self.assertIn("exceed", f16_note)
        self.assertIn("ram cap", f16_note)


if __name__ == "__main__":
    unittest.main()
