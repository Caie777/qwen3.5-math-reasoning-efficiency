"""Offline-first unified inference, local GSM8K evaluation and small C1 benchmark."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import sys
from urllib.parse import urlsplit

from .config import ROOT, load_config, require_local_assets

# One shared default. v1.json also declares generation.max_new_tokens; a missing
# value must fall back to the SAME number, never to a second hardcoded 64.
DEFAULT_MAX_NEW_TOKENS = 512


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="list public model routes; no weights loaded")

    # Benchmark Protocol V1 entry points (additive; no existing flag changes).
    manifest_command = sub.add_parser(
        "benchmark-manifest",
        help="print the V1 split manifest status per dataset/split; never downloads",
    )
    manifest_command.add_argument("--config", "--protocol", dest="config", type=Path, default=None,
                                  help="benchmark config (default configs/benchmark/v1.json); "
                                       "--protocol is an accepted alias")
    manifest_command.add_argument("--json", action="store_true", default=True,
                                  help="emit machine-readable JSON (default)")

    freeze_command = sub.add_parser(
        "benchmark-freeze",
        help="freeze (or verify) the Benchmark Protocol V1 sample manifests from local data",
    )
    freeze_command.add_argument("--out", type=Path, default=None,
                                help="manifest directory (default data/manifests/benchmark_protocol_v1)")
    freeze_command.add_argument("--datasets-root", type=Path, default=None,
                                help="local dataset root (default $QWEN35_DATASETS or /home/caie/datasets)")
    freeze_command.add_argument("--seed", type=int, default=3407)
    freeze_command.add_argument("--config", "--protocol", dest="config", type=Path, default=None,
                                help="benchmark config (default configs/benchmark/v1.json); "
                                     "its protocol_version and manifest_dir decide the output")
    freeze_command.add_argument("--overwrite", action="store_true",
                                help="re-freeze a NOT-YET-PUBLISHED version (e.g. fixing V1.1 "
                                     "during review); a published version must never be rewritten")
    freeze_command.add_argument("--verify-only", action="store_true",
                                help="recompute in memory and compare with the frozen files; writes nothing")

    compare_command = sub.add_parser(
        "compare-runs",
        help="paired comparison of two run records (McNemar + bootstrap CI); refuses "
             "runs that differ in protocol, split, sample IDs or token budget",
    )
    compare_command.add_argument("run_a", type=Path, help="run record of arm A")
    compare_command.add_argument("run_b", type=Path, help="run record of arm B")
    compare_command.add_argument("--label-a", default="A")
    compare_command.add_argument("--label-b", default="B")
    compare_command.add_argument("--seed", type=int, default=3407)
    compare_command.add_argument("--resamples", type=positive_int, default=50000)

    assets_command = sub.add_parser(
        "benchmark-assets",
        help="report the frozen split inventory and tier sizes; never downloads",
    )
    assets_command.add_argument("--manifests", type=Path, default=None,
                                help="manifest directory (default data/manifests/benchmark_protocol_v1)")
    assets_command.add_argument("--datasets-root", type=Path, default=None)

    for command in ("preflight", "server-command", "generate", "evaluate", "benchmark"):
        c = sub.add_parser(command)
        c.add_argument("--model", default="qwen35-4b")
        c.add_argument("--local-config", type=Path)
        if command == "preflight":
            c.add_argument("--check-server", action="store_true")
        if command in ("generate", "evaluate", "benchmark"):
            c.add_argument("--max-new-tokens", type=positive_int, default=32)
            c.add_argument("--output", type=Path, required=True, help="new output JSON; never overwritten")
        if command in ("generate", "benchmark"):
            c.add_argument("--prompt", default="Compute 2 + 3. End with #### <number>.")
        if command == "evaluate":
            c.add_argument("--dataset", type=Path, required=True, help="local GSM8K JSON list or JSONL; no download")
            c.add_argument("--limit", type=positive_int, default=2)
        if command == "benchmark":
            c.add_argument("--warmup", type=int, default=1)
            c.add_argument("--repeats", type=positive_int, default=3)
            c.add_argument("--config", "--protocol", dest="config", type=Path, default=None,
                           help="benchmark config selecting the perf tier (default configs/benchmark/v1.json)")
    run_command = sub.add_parser(
        "benchmark-run",
        help="evaluate the four V1 benchmarks separately and write a unified run record",
    )
    run_command.add_argument("--model", default="qwen35-4b")
    run_command.add_argument("--local-config", type=Path)
    run_command.add_argument("--config", "--protocol", dest="config", type=Path, default=None,
                             help="benchmark config (default configs/benchmark/v1.json); "
                                  "--protocol is an accepted alias")
    run_command.add_argument("--tier", choices=("smoke", "standard", "full"), default="smoke")
    run_command.add_argument("--tasks", default=None,
                             help="default: all four benchmarks; 'math' is supported for V1.1 frozen dev Smoke diagnostics")
    run_command.add_argument("--math-pair", choices=("off", "on"),
                             help="V1.1 MATH dev prefix: off=24/1024, on=6/1536; includes a Thinking gate")
    run_command.add_argument("--http-timeout-seconds", type=positive_int, default=None,
                             help="generation HTTP timeout, only with --math-pair (default: 1800 seconds)")
    run_command.add_argument("--probe-only", action="store_true",
                             help="with --math-pair, write the 64-token A/B probe instead of evaluating samples")
    run_command.add_argument("--max-new-tokens", type=positive_int, default=None,
                             help="override the config's generation budget")
    run_command.add_argument("--fixtures", action="store_true",
                             help="offline self-check on the synthetic study fixtures; the result is "
                                  "labelled a fixture run and is NEVER a benchmark score")
    run_command.add_argument("--fixture-dir", type=Path, default=None)
    run_command.add_argument("--limit", type=positive_int, default=None,
                             help="per-benchmark row cap; only valid together with --fixtures")
    run_command.add_argument("--resume", type=Path, default=None,
                             help="per-sample journal directory: completed samples are reused and "
                                  "new ones appended, so an interrupted long run continues instead "
                                  "of restarting (identity-checked against the current run)")
    run_command.add_argument("--math-degraded-policy", choices=("rational_only", "normalized_string"),
                             default="rational_only")
    run_command.add_argument("--arc-text-fallback", action="store_true")
    run_command.add_argument("--output", type=Path, required=True, help="new output JSON; never overwritten")
    return p


def server_command(config):
    """Print a reproducible CPU llama-server command; never launch implicitly."""
    if config.backend != "llama_cpp":
        raise ValueError("server-command is for llama_cpp; existing vLLM launchers remain unchanged")
    url = urlsplit(config.base_url)
    if url.scheme != "http" or url.hostname not in ("localhost", "127.0.0.1", "::1") or url.path.rstrip("/") != "/v1":
        raise ValueError("server-command requires a plain HTTP loopback /v1 endpoint (TLS is not configured)")
    return [str(config.llama_server_executable), "--model", config.model_path, "--alias", config.served_model,
            "--host", url.hostname, "--port", str(url.port if url.port is not None else 80),
            "--threads", str(config.threads), "--threads-batch", str(config.threads),
            "--ctx-size", str(config.context_length),
            "--n-gpu-layers", "0", "--parallel", "1", "--jinja",
            "--reasoning", "auto", "--reasoning-format", "deepseek", "--no-cache-prompt",
            "--cache-ram", "0", "--no-cache-idle-slots", "--no-context-shift", "--no-ui"]


def check_server(config):
    from .backends import create_backend

    if config.backend == "transformers":
        raise ValueError("--check-server applies only to HTTP backends")
    return create_backend(config).inspect_server()


def load_rows(path, limit):
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a nonempty JSON list or JSONL of GSM8K records")
    if limit > len(rows):
        raise ValueError(f"requested {limit} samples, local dataset only has {len(rows)}")
    selected = rows[:limit]
    for row in selected:
        if not isinstance(row, dict) or not {"sample_id", "question", "answer"} <= row.keys():
            raise ValueError("each row needs explicit sample_id, question and answer; IDs are not synthesized")
    return selected, hashlib.sha256(raw).hexdigest()


def write_result(path, result):
    # Reserve exclusively. Failures never overwrite historical artifacts.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _benchmark_config(path):
    """Load a benchmark protocol config; the default is configs/benchmark/v1.json."""
    from .core.benchmark import load_protocol

    return load_protocol(path)


def _manifest_payload(args):
    from .core.benchmark import manifest_report
    from .data.loaders import data_status

    protocol = _benchmark_config(args.config)
    payload = manifest_report(protocol)
    payload["data"] = data_status(protocol)
    payload["note"] = (
        "A split is 'generated' only when its manifest file exists on disk. Until then every count "
        "shown is the V1 protocol target, not a measured dataset size."
    )
    return payload


def _fixture_slices(tasks, limit, directory):
    """Rows for an explicit offline self-check; labelled as fixtures everywhere."""
    from .data.loaders import load_fixture

    sets = {}
    for task in tasks:
        fixture = load_fixture(task, directory)
        rows = [dict(row) for row in fixture.rows]
        if limit is not None:
            if limit > len(rows):
                raise ValueError(f"requested {limit} rows for {task}, fixture only has {len(rows)}")
            rows = rows[:limit]
        sets[task] = (rows, fixture)
    return sets


def _run_benchmark(args, config):
    """benchmark-run: four separate accuracies + a unified run record."""
    from contextlib import ExitStack
    from dataclasses import replace

    from .backends import create_backend
    from .core.benchmark import create_adapter, sha256_json
    from .core.experiment import (
        BackendIdentity, DataIdentity, ModelIdentity, artifact_receipt, build_run_record,
        environment_snapshot, write_run_record,
    )
    from .evaluation.answers import AnswerPolicy
    from .evaluation.protocol import EvaluationProtocol, GenerationSettings
    from .evaluation.report import evaluate_tasks

    if args.limit is not None and not args.fixtures:
        raise ValueError("--limit applies only to --fixtures self-checks; real runs use the split manifest")
    protocol = _benchmark_config(args.config)
    tier = protocol.tier(args.tier)
    pair = args.math_pair
    if args.probe_only and not pair:
        raise ValueError("--probe-only requires --math-pair")
    if args.http_timeout_seconds is not None and not pair:
        raise ValueError("--http-timeout-seconds requires --math-pair")
    if pair and (args.fixtures or args.tasks or args.max_new_tokens is not None
                 or protocol.protocol_version != "benchmark-protocol-v1_1"
                 or tier.name != "smoke" or tier.splits != ("dev",)):
        raise ValueError("--math-pair uses the V1.1 frozen dev prefix with fixed tasks and budget")
    if pair and (config.backend != "llama_cpp" or config.model_id not in ("qwen35-4b", "qwen35-4b-bf16")
                 or config.threads != 4 or config.context_length != 4096 or config.adapter_path):
        raise ValueError("--math-pair requires a Q4 or BF16 llama.cpp route, 4 threads, and context 4096")
    pair_count = 24 if pair == "off" else 6 if pair else None
    tasks = ("math",) if pair else (tuple(item.strip() for item in args.tasks.split(","))
                                    if args.tasks else protocol.dataset_names)
    tier_record = (dict(name="math_pair", splits=["dev"], per_benchmark=pair_count,
                        description="MATH paired deployment diagnostic, not the Smoke or Standard score")
                   if pair else tier.as_dict())
    for task in tasks:
        if task not in protocol.dataset_names:
            raise ValueError(f"unknown benchmark {task!r}; choose from {list(protocol.dataset_names)}")
    math_diagnostic = (
        tasks == ("math",) and not args.fixtures
        and protocol.protocol_version == "benchmark-protocol-v1_1"
        and tier.name == "smoke" and tier.splits == ("dev",)
        and tier.rows_per_benchmark("math") == 6
    )
    if tasks != protocol.dataset_names and not (math_diagnostic or pair):
        raise ValueError(
            "Run all four benchmarks, or use --tasks math only for the V1.1 frozen dev Smoke "
            f"diagnostic; got {list(tasks)}"
        )
    split = tier.splits[0] if len(tier.splits) == 1 else None
    if split is None:
        raise ValueError("a tier must target exactly one split so accuracies are never mixed")
    budget = args.max_new_tokens
    if budget is None:
        budget = int(protocol.generation.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS)
    generation = GenerationSettings(
        max_new_tokens=budget,
        temperature=float(protocol.generation.get("temperature", 0.0)),
        do_sample=bool(protocol.generation.get("do_sample", False)),
        top_p=float(protocol.generation.get("top_p", 1.0)),
        top_k=int(protocol.generation.get("top_k", 0)),
        seed=int(protocol.generation.get("seed", protocol.seed)),
        thinking_mode={True: "enabled", False: "disabled"}.get(protocol.generation.get("enable_thinking"), "unspecified"),
    )
    if pair:
        generation = GenerationSettings(max_new_tokens=1024 if pair == "off" else 1536,
                                        thinking_mode="disabled" if pair == "off" else "enabled")
    budget = generation.max_new_tokens

    def wanted_rows(task):
        return pair_count if pair else tier.rows_per_benchmark(task)

    evaluation = EvaluationProtocol(
        tasks=tasks, generation=generation, split=split,
        answer_policy=AnswerPolicy(math_degraded_policy=args.math_degraded_policy,
                                   arc_text_fallback=args.arc_text_fallback),
    )
    real_data = all(protocol.is_generated(name, split) for name in tasks)
    if args.fixtures:
        slices = _fixture_slices(tasks, args.limit if args.limit is not None
                                 else max(1, min(tier.rows_per_benchmark(name) for name in tasks)),
                                 args.fixture_dir)
        datasets = {task: rows for task, (rows, _) in slices.items()}
        data_source = "study_fixture"
    else:
        if not real_data:
            raise ValueError(
                "benchmark data is not generated for this tier: run `python -m efficient_llm.cli "
                "benchmark-manifest` to see per-split status. Use --fixtures for an offline self-check; "
                "no download is attempted and no accuracy can be reported."
            )
        # Frozen-manifest path, driven by the TIER so the row count actually
        # matches what the tier declares (smoke 6 / standard 128 / full test).
        # This needs only local files (no `datasets` package, no network) and is
        # the ONLY way a real accuracy is produced: sample IDs come from the
        # frozen manifest, never from a fresh random draw.
        from .data.frozen import load_frozen

        datasets, data_source = {}, "frozen_manifest"
        for task in tasks:
            frozen_dataset = load_frozen(task, split, manifests=protocol.manifest_dir)
            wanted = wanted_rows(task)
            if len(frozen_dataset) < wanted:
                raise ValueError(
                    f"{task}:{split} has {len(frozen_dataset)} frozen rows but tier "
                    f"{tier.name!r} needs {wanted}; refusing to report a short accuracy"
                )
            # A tier SMALLER than the split is a deterministic PREFIX of the frozen
            # order (never a resample), so smoke/standard stay subset of full.
            selected = frozen_dataset.first(wanted) if wanted < len(frozen_dataset) else frozen_dataset
            datasets[task] = selected.normalized_rows()

    adapters = {task: create_adapter(task) for task in tasks}
    rows_sha256 = {task: sha256_json(rows) for task, rows in datasets.items()}
    data_identities = {}
    for task in tasks:
        rows = datasets[task]
        ids = [adapters[task].validate_row(row, index)[0] for index, row in enumerate(rows)]
        # The data identity comes from the FROZEN MANIFEST, not from the protocol's
        # primary dataset spec: a split can legitimately come from a different
        # repository/revision than its benchmark's training pool (MATH -> MATH-500).
        identity = _manifest_identity(protocol, task, split) if not args.fixtures else {}
        data_identities[task] = DataIdentity(
            dataset=identity.get("dataset") or protocol.datasets[task].name,
            revision=identity.get("revision") or protocol.datasets[task].revision,
            split=split, sample_ids=tuple(ids),
            manifest_sha256=(None if args.fixtures
                             else _manifest_digest(protocol, task, split)),
            source_kind=data_source,
            file_sha256=({"fixture": slices[task][1].sha256} if args.fixtures
                         else identity.get("file_sha256")),
        )

    # Transport timeout is not part of the resume identity: failed requests
    # may be retried with a longer wait, without regenerating completed rows.
    backend = (create_backend(config, timeout_seconds=args.http_timeout_seconds or 1800)
               if pair else create_backend(config))
    backend.configure_generation(generation)
    model_identity = ModelIdentity.from_model_config(config)
    server_info = local_receipt = None
    if config.backend == "llama_cpp":
        try:
            server_info = backend.inspect_server()
        except ValueError:
            # Do not send generations to an unhealthy or unrelated route. A
            # fresh run still writes per-sample errors; never reuse a journal
            # when the backend identity cannot be observed.
            if args.resume is not None or pair:
                raise
        if pair:
            from .quantization.gguf import inspect_gguf

            gguf = inspect_gguf(config.model_path, with_sha256=False)
            expected_type = 32 if config.model_id.endswith("-bf16") else 15
            if (not gguf.ok or gguf.architecture != "qwen35" or gguf.file_type_id != expected_type
                    or not server_info.get("reported_model_path_matches_config")
                    or server_info.get("context_length") != 4096 or server_info.get("total_slots") != 1
                    or server_info.get("server_version") != "b12257-17701e48d"
                    or not gguf.chat_template_sha256
                    or gguf.chat_template_sha256 != server_info.get("chat_template_sha256")):
                raise ValueError("MATH pair needs the expected GGUF, matching server path/template, b12257, context 4096 and one slot")
        local_receipt = artifact_receipt(config.model_path)
        model_identity = replace(model_identity, artifact_kind="gguf", artifact_sha256=local_receipt["sha256"])
        effective_context = server_info.get("context_length") if server_info else None
        if effective_context is not None and budget >= effective_context:
            raise ValueError("max-new-tokens must be smaller than the server context length (prompt also needs space)")
    run_identity = {
        "identity_version": 2,
        "protocol_version": protocol.protocol_version,
        "protocol_sha256": protocol.sha256,
        "tier": tier_record["name"],
        "split": split,
        "evaluation_sha256": evaluation.sha256,
        "generation": generation.as_dict(),
        "model": config.model_id,
        "backend": config.backend,
        # Include the configured endpoint/alias, local model and launcher paths
        # etc., without publishing those values in the journal header.
        "model_config_sha256": sha256_json(asdict(config)),
        "local_artifact_sha256": local_receipt["sha256"] if local_receipt else None,
        "observed_server_sha256": sha256_json(server_info) if server_info else None,
        "data": {task: sha256_json({"identity": identity.as_dict(), "rows_sha256": rows_sha256[task]})
                 for task, identity in data_identities.items()},
    }
    thinking_probe = None
    if pair:
        from .evaluation import answers
        from .inference.thinking_probe import probe_thinking

        run_identity["math_checker_sha256"] = hashlib.sha256(Path(answers.__file__).read_bytes()).hexdigest()
        if args.probe_only:
            payload = probe_thinking(backend, generation)
            write_result(args.output, {"model": config.model_id, "artifact": local_receipt,
                                       "server": server_info, "thinking_probe": payload})
            return 0
    with ExitStack() as stack:
        journals = None
        if args.resume is not None:
            from .evaluation.journal import journal_for

            journals = {task: stack.enter_context(journal_for(args.resume, run_identity, task, split))
                        for task in tasks}
            resumed = {task: len(journal) for task, journal in journals.items()}
            print(f"resume: {sum(resumed.values())} completed sample(s) on disk {resumed}",
                  file=sys.stderr)
        if pair:
            thinking_probe = probe_thinking(backend, generation)
        evaluation_out = evaluate_tasks(adapters, datasets, backend, evaluation, split=split,
                                        journals=journals)

    results = {task: {key: value for key, value in report.items()
                      if key in ("accuracy", "coverage", "provisional", "accuracy_rule",
                                 "correct", "graded", "total", "completion", "truncation",
                                 "checking", "unparseable_predictions", "failed_samples")}
               for task, report in evaluation_out["per_task"].items()}
    metadata = evaluation_out["backend_metadata"]
    backend_identity = BackendIdentity(
        name=config.backend,
        version=(metadata.get("torch_version") or metadata.get("transformers_version")),
        server_version=metadata.get("server_version"),
        transport=metadata.get("transport") or metadata.get("device"),
        metadata=metadata,
    )
    status = evaluation_out["status"]
    if args.fixtures:
        status = "fixture_selfcheck"
    record = build_run_record(
        model=model_identity, backend=backend_identity, data=data_identities,
        generation={**generation.as_dict(), "answer_policy": evaluation.answer_policy.as_dict()},
        results=results,
        protocol={"protocol_version": protocol.protocol_version, "config_sha256": protocol.config_sha256,
                  "protocol_sha256": protocol.sha256, "tier": tier_record, "split": split,
                  "prompt_rules": {task: evaluation.prompt_rule(task) for task in tasks},
                  "evaluation_sha256": evaluation.sha256,
                  **({"diagnostic": "math_pair", "thinking_arm": pair,
                      "selection": "ordered prefix of the frozen MATH dev manifest"} if pair else
                     {"diagnostic": "math_smoke_subset"} if math_diagnostic else {})},
        environment=environment_snapshot(), result_file=str(args.output),
        performance=evaluation_out["performance"],
        notes=[
            ("OFFLINE SELF-CHECK on synthetic study fixtures: this run says nothing about model "
             "quality and is not a benchmark accuracy." if args.fixtures else
             "Rows come from the pinned upstream dataset identity recorded in `data`."),
            f"data source: {data_source}",
        ],
        status=status,
    )
    # The record must describe exactly what the tier declared. A mismatch here
    # would silently publish a "smoke" number computed over the full test split.
    if not args.fixtures:
        mismatches = {}
        for task, body in evaluation_out["per_task"].items():
            wanted = wanted_rows(task)
            if int(body.get("total") or 0) != wanted:
                mismatches[task] = {"declared": wanted, "reported": body.get("total")}
        if mismatches:
            raise ValueError(f"tier {tier.name!r} row counts do not match the run: {mismatches}")
    record["per_task"] = evaluation_out["per_task"]
    # evaluate_tasks collects records in adapter insertion order. Keep complete
    # per-task samples (including failures), so overlapping IDs across tasks are
    # unambiguous and compare-runs can use the same artifact without a journal.
    offset = 0
    for task, body in record["per_task"].items():
        end = offset + body["total"]
        samples = evaluation_out["samples"][offset:end]
        if tuple(sample["sample_id"] for sample in samples) != data_identities[task].sample_ids:
            raise ValueError(f"{task}: evaluated sample order does not match data identity")
        body["samples"] = samples
        record["data"][task]["rows_sha256"] = rows_sha256[task]
        offset = end
    if offset != len(evaluation_out["samples"]):
        raise ValueError("sample records do not match per-task counts")
    record["backend_metadata"] = metadata
    if pair:
        record["thinking_probe"] = thinking_probe
        record["notes"].append("Compare BF16/Q4 within a mode as deployment arms, not pure quantization loss. "
                               "On/Off have different budgets and sample counts.")
    if local_receipt is not None:
        record["declared_artifact"] = {**local_receipt, "identity_verified_against_server": False}
    record["resume_identity_sha256"] = sha256_json(run_identity)
    write_run_record(args.output, record)
    from .core.experiment import summarize_for_console

    print(json.dumps(summarize_for_console(record), indent=2, ensure_ascii=False, allow_nan=False))

    # A run where every sample failed (e.g. the backend is unreachable) is NOT a
    # successful experiment: the record is written for the audit trail, but the
    # exit status must tell the caller that no accuracy was produced.
    total_failed = sum(int(task.get("failed_samples") or 0) for task in results.values())
    total_rows = sum(int(task.get("total") or 0) for task in results.values())
    if total_rows and total_failed == total_rows:
        print(
            "error: every sample failed; no accuracy was produced. The run record was "
            "written for the audit trail but must not be read as a result.",
            file=sys.stderr,
        )
        return 3
    return 0


def _manifest_identity(protocol, dataset: str, split: str) -> dict:
    """dataset/revision/file hashes recorded inside a frozen split manifest."""
    from .data.manifest import read_manifest

    try:
        manifest = read_manifest(protocol.manifest_path(dataset, split))
    except (FileNotFoundError, ValueError):
        return {}
    identity = dict(manifest.get("dataset_identity") or {})
    return {"dataset": identity.get("dataset"),
            "revision": identity.get("revision"),
            "file_sha256": identity.get("file_sha256")}


def adapter_id(adapter, row, index):
    """Stable per-row id, taken from the upstream index (never re-randomised)."""
    sample_id = row.get("sample_id", index)
    return str(sample_id)


def _manifest_digest(protocol, dataset, split):
    from .data.manifest import read_manifest

    try:
        manifest = read_manifest(protocol.manifest_path(dataset, split))
    except (FileNotFoundError, ValueError):
        return None
    return manifest["content_sha256"]


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    # Unified interface never resolves remote weights/datasets implicitly.
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    try:
        if args.command == "models":
            print((ROOT / "configs/models.json").read_text(encoding="utf-8"))
            return 0
        if args.command == "benchmark-manifest":
            print(json.dumps(_manifest_payload(args), indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "benchmark-freeze":
            from .data.freeze import freeze_all
            import tempfile
            # Default target = the manifest directory the ACTIVE protocol declares,
            # so freezing follows configs/benchmark/v1.json instead of a stale constant.
            protocol = _benchmark_config(args.config)
            out_dir = Path(args.out) if args.out else Path(protocol.manifest_dir)
            if not out_dir.is_absolute():
                out_dir = ROOT / out_dir
            version = protocol.protocol_version
            if args.verify_only:
                with tempfile.TemporaryDirectory() as tmp:
                    fresh = freeze_all(out_dir=Path(tmp), seed=args.seed,
                                       root=args.datasets_root,
                                       protocol_version=version)
                from .data.frozen import describe_frozen
                # `describe_frozen` exposes the manifest's stored content_sha256
                # (a hash of identity+seed+rule+samples). The in-memory value in
                # freeze_all["splits"] is `manifest_digest`, which hashes the whole
                # manifest body, so the two are NOT the same number by design.
                # Compare like with like: recompute the content hash for each split.
                frozen_now = describe_frozen(out_dir)
                mismatches = []
                for key, info in fresh["splits"].items():
                    dataset, split = key.split(":", 1)
                    stored = frozen_now.get(dataset, {}).get(split, {}).get("content_sha256")
                    fresh_content = info["content_sha256"]
                    if stored != fresh_content:
                        mismatches.append({"split": key, "frozen": stored,
                                           "recomputed": fresh_content})
                ok = not mismatches
                print(json.dumps({"verify": "ok" if ok else "MISMATCH",
                                  "mismatches": mismatches,
                                  "recomputed": {k: v["count"] for k, v in fresh["splits"].items()},
                                  "frozen": {d: {sp: v["count"] for sp, v in parts.items()}
                                             for d, parts in frozen_now.items()}},
                                 indent=2, ensure_ascii=False))
                return 0 if ok else 1
            # --overwrite is only for re-freezing a version that is not yet published
            # history (e.g. V1.1 being corrected during review). A PUBLISHED version
            # must never be silently rewritten; V1's manifests stay untouched.
            summary = freeze_all(out_dir=out_dir, seed=args.seed,
                                 root=args.datasets_root, protocol_version=version,
                                 overwrite=args.overwrite)
            print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "compare-runs":
            from .evaluation.compare import ComparisonError, compare_records
            try:
                report = compare_records(args.run_a, args.run_b, seed=args.seed,
                                         resamples=args.resamples,
                                         label_a=args.label_a, label_b=args.label_b)
            except ComparisonError as exc:
                print(json.dumps({"comparable": False, "reason": str(exc)},
                                 indent=2, ensure_ascii=False), file=sys.stderr)
                return 2
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "benchmark-assets":
            from .data.frozen import describe_frozen, load_tier
            from .core.benchmark import FULL_TOTAL, STANDARD_TOTAL
            # Split inventory needs NO row data: read the frozen manifests alone so
            # this command works on any interpreter (no pyarrow required).
            inventory = describe_frozen(args.manifests)
            report = {"manifests": inventory, "tiers": {}}
            tier_splits = {
                "smoke": [("gsm8k", "dev"), ("math", "dev"), ("svamp", "dev"),
                          ("arc_challenge", "dev")],
                "standard": [("gsm8k", "dev"), ("math", "dev"), ("svamp", "dev"),
                             ("arc_challenge", "dev")],
                "full": [("gsm8k", "test"), ("math", "test"), ("svamp", "test"),
                         ("arc_challenge", "test")],
            }
            for tier, parts in tier_splits.items():
                missing = [f"{d}:{sp}" for d, sp in parts
                           if sp not in inventory.get(d, {})]
                if missing:
                    report["tiers"][tier] = {
                        "status": "not_available",
                        "reason": f"frozen manifests missing for {missing}; nothing is invented",
                    }
                    continue
                counts = {}
                for dataset, split in parts:
                    count = int(inventory[dataset][split]["count"])
                    # smoke is a deterministic PREFIX of each dev split, never a resample.
                    counts[dataset] = 6 if tier == "smoke" else count
                report["tiers"][tier] = {
                    "status": "frozen",
                    "counts": counts,
                    "total": sum(counts.values()),
                    "splits": {d: sp for d, sp in parts},
                    "note": ("prefix of the frozen dev split (6 rows)" if tier == "smoke"
                             else "whole frozen split"),
                }
            report["declared"] = {"standard_total": STANDARD_TOTAL, "full_total": FULL_TOTAL}
            # Row-level loadability is reported separately, honestly, when the local
            # data files (and pyarrow) are actually present.
            checks = {}
            for tier in ("smoke", "standard", "full"):
                try:
                    loaded = load_tier(tier, root=args.datasets_root, manifests=args.manifests)
                    checks[tier] = {"rows_loaded": {k: len(v) for k, v in loaded.items()}}
                except Exception as exc:
                    checks[tier] = {"rows_loaded": None,
                                    "load_error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            report["row_loading"] = checks
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if args.command == "benchmark-run":
            config = load_config(args.model, args.local_config)
            require_local_assets(config)
            if args.output.exists():
                raise FileExistsError(f"refusing existing output: {args.output}")
            return _run_benchmark(args, config)
        config = load_config(args.model, args.local_config)
        require_local_assets(config)
        if args.command == "server-command":
            print(shlex.join(server_command(config)))
            return 0
        if args.command == "preflight":
            executable = config.llama_server_executable if config.backend == "llama_cpp" else None
            info = {"config": config.as_public_dict(), "local_assets": "present",
                    "llama_server_executable_present": (executable.is_file() and os.access(executable, os.X_OK)
                                                        if executable is not None else None),
                    "status": "assets_only; runtime/model compatibility not validated"}
            if args.check_server:
                info["server"] = check_server(config)
                info["status"] = ("server_ready; no generation or weights identity verification performed"
                                  if config.backend == "llama_cpp" else
                                  "served_alias_found; no generation or weights identity verification performed")
            print(json.dumps(info, indent=2))
            return 0
        if args.output.exists():
            raise FileExistsError(f"refusing existing output: {args.output}")
        benchmark_config = None
        if args.command == "benchmark" and args.config is not None:
            # --config only ADDS the declared tier context; the explicit flag still wins.
            benchmark_config = _benchmark_config(args.config)
        if args.max_new_tokens >= config.context_length:
            raise ValueError("max-new-tokens must be smaller than context_length (prompt also needs space)")
        if args.command == "benchmark" and (not 0 <= args.warmup <= 10 or args.repeats > 100):
            raise ValueError("benchmark is deliberately bounded: warmup 0..10, repeats 1..100")
        rows = dataset_hash = None
        if args.command == "evaluate":
            if args.limit > 32:
                raise ValueError("safe CLI caps evaluation at 32 examples; full evaluations use explicit research protocols")
            rows, dataset_hash = load_rows(args.dataset, args.limit)
            from .evaluation import validate_rows
            # Validation occurs before loading a model or making HTTP requests.
            validate_rows(rows)
        from .backends import create_backend
        from .evaluation import benchmark, evaluate_gsm8k
        backend = create_backend(config)
        if config.backend != "transformers":
            server = backend.inspect_server()
            effective_context = server.get("context_length")
            if effective_context is not None and args.max_new_tokens >= effective_context:
                raise ValueError("max-new-tokens must be smaller than the server context length (prompt also needs space)")
        if args.command == "generate":
            result = {"schema_version": 1, "task": "generate", "backend_metadata": backend.metadata(),
                      "generation": asdict(backend.generate(args.prompt, args.max_new_tokens))}
        elif args.command == "evaluate":
            result = evaluate_gsm8k(backend, rows, args.max_new_tokens)
            result["dataset_provenance"] = {"source": "operator-supplied local GSM8K-format data; official dataset identity is unverified",
                "file_sha256": dataset_hash, "selection": "first limit rows in local file order; not a new random sample",
                "warning": "fixture/small subset is not full GSM8K accuracy; use identical IDs and protocol across models"}
        else:
            result = benchmark(backend, args.prompt, args.max_new_tokens, args.warmup, args.repeats)
            if benchmark_config is not None:
                result["benchmark_config"] = {
                    "config_path": benchmark_config.config_path,
                    "config_sha256": benchmark_config.config_sha256,
                    "protocol_version": benchmark_config.protocol_version,
                    "tiers": {name: tier.as_dict() for name, tier in benchmark_config.tiers.items()},
                    "generation": dict(benchmark_config.generation),
                    "note": ("--max-new-tokens was passed explicitly and takes precedence over the "
                             "config's generation budget; tier row counts are protocol targets and are "
                             "not used by this repeated-prompt benchmark"),
                }
        result["model_config"] = config.as_public_dict()
        result["runtime"] = {"python": platform.python_version(), "platform": platform.system(),
                             "machine": platform.machine()}
        result["declared_artifact"] = {"bytes": Path(config.model_path).stat().st_size
                                      if Path(config.model_path).is_file() else None,
                                      "identity_verified_against_server": False,
                                      "note": "record artifact source/revision/SHA256 and server build externally for publication"}
        write_result(args.output, result)
        print(f"Wrote {args.output}")
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        p.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
