# Thinking / Final / EOS research tools

Run these research entry points from the checkout root with `python -m scripts.<module>` on Linux or WSL. They are separate from the packaged benchmark CLI. The run/replay tools depend on POSIX file locking and atomic publication; native Windows is not supported. The public token parser and the existing GSM8K numeric extractor do not require a model, tokenizer, or the old checkout. They separate generated token IDs at a verified Thinking boundary, only grade text in the resulting Final span, and distinguish a valid Final, EOS, correctness, and a budget hit. The repetition flag is a token-pattern heuristic, not evidence of semantic looping.

## Local inputs and configuration

Use the repository's locked CPU training environment for operations that load Qwen. The standard-library reporting and mock tests do not need that environment. `analyze_thinking_v4` needs the `tokenizers` package and the exact `tokenizer.json` used for its archived trace; it does not run inference. The data-freeze tools need `pyarrow` for the official GSM8K Train parquet; SFT preparation also needs the frozen tokenizer and Transformers. Training/evaluation use the locked CPU stack (`torch`, `transformers`, `peft`, `numpy`, `psutil`, `datasets`, and their dependencies). No entry point here downloads missing assets. Review the frozen hashes and manifests before running; a path override selects a local asset, not a new model revision or data split.

| Variable | Purpose |
| --- | --- |
| `THINKING_SNAPSHOT` | Local `Qwen/Qwen3.5-0.8B` snapshot at revision `2fc06364715b967f1860aea9cf38778875588b17`. Otherwise the scripts look under `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME/hub`, or the repo's `.cache/huggingface/hub` if present; the final fallback is the standard XDG/user cache. |
| `THINKING_TRAIN_PARQUET` | Local pinned `openai/gsm8k` `main` Train parquet. The data scripts verify its SHA-256 and row count; without an override they use the pinned Hub cache path or the archive's old project cache. |
| `THINKING_OUTPUTS` | Relocate the output/archived run tree for prepare/freeze, evaluation, interventions and V4 trace analysis. Independent reports/audit tools take explicit root/annotation inputs; pass `--root` where supported rather than relying on the variable. |
| `THINKING_OLD_PROJECT` | Root of a local historical archive for exclusion manifests and audit data. The prepare/freeze CLIs also take `--old-project`. Ordinary scoring does not need it. |
| `THINKING_PARSER`, `THINKING_EXTRACTOR`, `THINKING_COMMON` | Optional trusted **Python source files** for compatibility with sealed archives. Default to the bundled token parser, public GSM8K extractor and packaged CPU helper, respectively. These options execute code; never point them at untrusted files. Historical stock parser code imports the selected extractor as `eval_gsm8k`. |
| `THINKING_HISTORICAL_EVAL` | Original SFT evaluator source used as an identity input for intervention V1; does not execute that historical evaluator. Its recorded path and bytes must still match the manifest. |
| `THINKING_TEST_ARCHIVE=1` | Opt into local tokenizer/format archive tests only when the complete historical bundle is available. Mock tests work without this flag. |

Examples that do not call a model:

```sh
python -m scripts.evaluate_thinking_sft --help
python -m scripts.intervene_thinking_v5 --help
python -m scripts.report_thinking_v4 --root /path/to/archived-v4-run --stdout json
python -m unittest discover -s tests -p 'test_*thinking*.py'
```

## What a public checkout cannot replay by itself

- The pilot diagnosis reads externally supplied pilot outputs and annotations. Preparation and freezing require the real historical exclusion evidence (diagnosis, original PEFT sampling/Train manifests and, for later versions, the earlier sealed data/configurations/reports). The repo does not supply these private historical inputs, the trained adapter, any Thinking output tree, private annotations, or V4/V5 protocol artifacts required as identity inputs. No synthetic or empty replacements are substituted.
- Minimal SFT training accepts only the original frozen `data.json` and validation receipt. The paired evaluator can start a **new** run with compatible local inputs and the public helpers; it does not attest that this is the historical run. V1 forced-close replay requires its original absolute source paths, historical Base records, runtime identity, and bytes. V2–V5 also enforce predecessor asset fingerprints and gates where applicable; V5 stage 64 cannot run without a passing stage-16 gate.
- `--resume` remains strict. Changing paths, shared-source bytes, package versions, or a manifest can invalidate historical identity. Path options do not relax hashes or migrate journals. Use the original environment and archives for an exact replay, or start a new output tree where the entry point supports a new run. Do not edit manifests to force a resume. Archive reports can still read valid saved artifacts without decrypting, loading or regenerating a model.

For other research runners, [the paired evaluator](<../scripts/evaluate_thinking_sft.py>) exposes `SNAPSHOT`, `PARSER`, `EXTRACTOR`, `COMMON`, `legacy_parser()` and `runtime_common()`. Include the actual source paths, snapshot and shared evaluator in the runner's provenance inventory; do not infer dependencies from a sibling checkout.
