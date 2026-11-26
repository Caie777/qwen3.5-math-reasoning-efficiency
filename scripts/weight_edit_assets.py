"""Pinned local inputs and opt-in small patch downloads for Weight Editing V1/V2."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / 'outputs/weight_editing_assets'
PROTOCOL = ROOT / 'docs/weight_editing_reproduction.md'
FROZEN_NAMES = {1: 'frozen_audited.json', 2: 'frozen.json'}
TRAIN_REV = '740312add88f781978c0658806c59bc2815b9866'
ORIGINAL_FROZEN = {
    1: '5552fb406f9cf94e298ac183bcc6ef05f2f87065eeaf347306dfb84f57c5b844',
    2: 'a564b4371dd2a3d4852c3c779e21dfcbfdcb0881593e9632265ae6fdcb82f0b3',
}
MATERIALIZED_FROZEN = {
    1: '9ca7a3f255689309115fd0f94c75f6271dec8320c2f08cae0f6baa31c9535d62',
    2: 'adb8ffb98b047165a44c69c7f96835d14ad65c9a17ad40e45353f7c87a6e71ff',
}
# Project-generated zero-based offsets into the pinned official Train parquet.
ORDERED_IDS = {
    1: {'samples': (4071, 4277, 4829, 4193, 7169, 182, 5015, 229, 5759, 5823, 6748, 4539,
                    520, 4867, 6538, 2967, 2427, 5164, 4498, 7181, 2589, 5214, 1232, 7141,
                    4325, 3784, 800, 7259, 5519, 3948, 3622, 3522),
        'samples_4096': (5015, 7169, 6748, 4193, 4539, 4277, 2427, 4071, 800, 4325, 4867, 7181,
                         5519, 5823, 7259, 3784)},
    2: {'on': (6532, 4823, 5314, 5997, 5743, 1510, 2907, 6410, 3089, 5824, 6632, 3851,
               2394, 7418, 1513, 4952, 1568, 1943, 6205, 3361, 2366, 2287, 3190, 6865,
               136, 5908, 6105, 329, 5633, 1967, 5545, 654),
        'off': (4824, 3398, 1415, 6109, 4115, 1984, 5595, 1525, 293, 4795, 3156, 1105,
                2350, 5643, 5502, 6169)},
}
ASTRA = ('https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/'
         '4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/edit/')
CLC = ('https://raw.githubusercontent.com/zichuanxu/closing-the-loop/'
       'f0c8d2b9d542bb02a170f2794d2bb2a93c79e7d1/edits/clc_sel.json')
PATCHES = {
    'astra/manifest.json': (ASTRA + 'manifest.json', 1326, '83185c1db46e3dafb34af645f8c5ce033c09cc99d4512b9e1b8e3aba9d269225'),
    'astra/edit.npz': (ASTRA + 'edit.npz', 387619, 'e92a92aafd1f1068b4fd94aa0fbe081ba3ddea2047ee7bcac7161d861be299e7'),
    'clc/clc_sel.json': (CLC, 46880, '2b92aef798d1db797e5b7643b318387839458999115ec0d6ae6cc588bd6362f1'),
}
MODEL_HASHES = {
    'chat_template.jinja': '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80',
    'config.json': 'b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204',
    'merges.txt': 'a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d',
    'model.safetensors-00001-of-00001.safetensors': '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696',
    'model.safetensors.index.json': 'd8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e',
    'preprocessor_config.json': '27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516',
    'tokenizer.json': '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
    'tokenizer_config.json': '49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c',
    'video_preprocessor_config.json': '7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13',
    'vocab.json': 'ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003',
}
VERSIONS = ('torch', 'transformers', 'tokenizers', 'psutil', 'numpy', 'safetensors')
DECODING = dict(dtype='float32', attention='sdpa', threads=4, seed=3407, thinking=True,
                do_sample=False, num_beams=1, use_cache=True, close_id=248069, eos_id=248046)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def asset_root(path=None, default=DEFAULT_ASSETS):
    return Path(path or os.environ.get('WEIGHT_EDIT_ASSETS') or default).expanduser().resolve()


def worker_env(thinking):
    return {**thinking.offline_env(),
            **{f'THINKING_{name}': str(getattr(thinking, name).resolve())
               for name in ('SNAPSHOT', 'PARSER', 'EXTRACTOR', 'COMMON')}}


def publish_new(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(blob)


def _checked_patch(raw, rel):
    _, size, digest = PATCHES[rel]
    if len(raw) != size or sha(raw) != digest:
        raise ValueError(f'Pinned patch size or SHA-256 mismatch: {rel}')


def validate_patch(path, rel):
    with Path(path).open('rb') as handle:
        _checked_patch(handle.read(PATCHES[rel][1]+1), rel)


def fetch_patches(dest, version):
    rels = [r for r in PATCHES if version == 1 or r.startswith('clc/')]
    for rel in rels:
        path = dest / rel
        if path.is_file():
            validate_patch(path, rel)
            continue
        url, size, _ = PATCHES[rel]
        with urlopen(Request(url, headers={'User-Agent': 'weight-edit-reproduction'}), timeout=25) as r:
            blob = r.read(size+1)
        _checked_patch(blob, rel)
        publish_new(path, blob)
    return rels


def materialize(version, parquet):
    from scripts import freeze_thinking_v2 as thinking

    if thinking.v1.DATA_REVISION != TRAIN_REV:
        raise ValueError('GSM8K Train revision changed')
    rows = thinking.v1.source_rows(parquet)  # pinned SHA-256 checked before reading
    groups = {group: [dict(sample_id=str(i), **rows[i], gt=thinking.gt(rows[i]['answer'])) for i in ids]
              for group, ids in ORDERED_IDS[version].items()}
    payload = thinking.v1.encode_json(dict(schema_version=1, dataset_revision=TRAIN_REV,
                                          source_frozen_sha256=ORIGINAL_FROZEN[version], **groups))
    if sha(payload) != MATERIALIZED_FROZEN[version]:
        raise ValueError('Materialized GSM8K rows disagree with the audited ordered rows')
    return payload


def validate_frozen(version, path, *, portable=False):
    acceptable = {ORIGINAL_FROZEN[version]}
    if portable:
        acceptable.add(MATERIALIZED_FROZEN[version])
    digest = sha(path.read_bytes())
    if digest not in acceptable:
        raise ValueError(f'Frozen V{version} input does not match the audited rows: {path}')
    return digest


def validate_portable_inputs(hashes, assets, version):
    actual = hashes['model']
    harmless = {'README.md', 'LICENSE', '.gitattributes'}
    if any(actual.get(k) != v for k,v in MODEL_HASHES.items()) or set(actual)-MODEL_HASHES.keys()-harmless:
        raise ValueError('Use the pinned official Qwen3.5-0.8B snapshot (THINKING_SNAPSHOT); unexpected files or hashes')
    for rel in PATCHES:
        arm, name = rel.split('/')
        if version == 1 or arm == 'clc':
            validate_patch(assets[arm + '_assets']/name, rel)
            if hashes[arm + '_assets'].get(name) != PATCHES[rel][2]:
                raise ValueError(f'Sealed patch differs from the verified source: {rel}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    fetch = subs.add_parser('fetch-patches', help='download only small pinned public patch files')
    fetch.add_argument('--edit-assets', type=Path, help='destination (or WEIGHT_EDIT_ASSETS)')
    freeze = subs.add_parser('materialize', help='materialize ordered rows from a local official Train parquet only')
    freeze.add_argument('--train-parquet', type=Path, required=True)
    freeze.add_argument('--root', type=Path, required=True, help='fresh experiment directory')
    for sub in (fetch, freeze):
        sub.add_argument('--version', type=int, choices=(1, 2), required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'fetch-patches':
            dest = asset_root(args.edit_assets)
            print(json.dumps({'asset_directory': str(dest), 'verified': fetch_patches(dest, args.version)}))
        else:
            out = args.root / FROZEN_NAMES[args.version]
            payload = materialize(args.version, args.train_parquet)
            publish_new(out, payload)
            print(json.dumps({'frozen': str(out), 'sha256': sha(payload)}))
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
