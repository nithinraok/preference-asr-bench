#!/usr/bin/env python3
"""
Rebuild the Preference-ASR audio from public sources.

The released manifest (data/preference_asr_testset.jsonl) ships with relative
audio paths but, for the public release, WITHOUT the audio files. This script
fetches the exact clips referenced by the manifest and writes them to the
expected relative paths so the benchmark becomes runnable.

Sources
-------
Six corpora are reproduced byte-for-byte from the Open ASR Leaderboard test
data:

    hf-audio/esb-datasets-test-only-sorted   (config = dataset name)

For these, the on-disk filename equals the HuggingFace sample ``id`` (path
separators replaced by "_", any audio extension stripped, saved as 16 kHz mono
FLAC) -- identical to how the benchmark clips were originally extracted.

VoxPopuli is pulled from its actual source, where the manifest filenames are the
dataset's own ``file_name`` field (already 16 kHz mono WAV):

    ArtificialAnalysis/VoxPopuli-Cleaned-AA   (audio/<file_name>)

Gated datasets
--------------
GigaSpeech and SPGISpeech are gated on HuggingFace. You must (1) accept their
terms on the dataset page and (2) provide an HF token (``--hf-token`` or the
HF_TOKEN env var / ``huggingface-cli login``). Their licenses prohibit
*re-distribution* of audio but allow you to download it yourself for research.

Usage
-----
    pip install "datasets>=2.18" huggingface_hub soundfile librosa numpy tqdm

    python download_audio.py                              # all corpora
    python download_audio.py --datasets librispeech ami   # a subset
    python download_audio.py --manifest data/preference_asr_testset.jsonl --root .
"""

import argparse
import io
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf
from tqdm import tqdm

HF_ESB = "hf-audio/esb-datasets-test-only-sorted"
VOX_REPO = "ArtificialAnalysis/VoxPopuli-Cleaned-AA"

# HuggingFace split(s) to load per esb config. LibriSpeech test is split into
# clean/other; we load both and let the id filter pick the referenced clips.
ESB_SPLITS = {
    "ami": ["test"],
    "common_voice": ["test"],
    "earnings22": ["test"],
    "gigaspeech": ["test"],
    "librispeech": ["test.clean", "test.other"],
    "spgispeech": ["test"],
}
GATED = {"gigaspeech", "spgispeech"}
ALL_DATASETS = list(ESB_SPLITS) + ["voxpopuli"]

TARGET_SR = 16000


def id_to_flac_name(sample_id: str) -> str:
    """Reproduce the original filename derivation: slashes -> '_', drop the
    audio extension, append '.flac'."""
    safe = sample_id.replace("/", "_").replace("\\", "_")
    for ext in (".wav", ".flac", ".mp3", ".ogg", ".opus"):
        if safe.lower().endswith(ext):
            safe = safe[: -len(ext)]
            break
    return f"{safe}.flac"


def decode_audio(audio_field):
    """Decode the raw {'bytes','path'} audio field with soundfile, mix to mono."""
    audio_bytes = audio_field.get("bytes") if isinstance(audio_field, dict) else None
    if audio_bytes is None:
        return None, None
    with io.BytesIO(audio_bytes) as buf:
        arr, sr = sf.read(buf, dtype="float32")
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    return arr, sr


def to_16k(arr, sr, dataset, out_name):
    """Resample to 16 kHz, reproducing the original earnings22 quirk where the
    '4432298' call was already 16 kHz and the rest were treated as 22.05 kHz."""
    import librosa
    if dataset == "earnings22":
        if out_name.startswith("4432298"):
            return arr.astype(np.float32)
        return librosa.resample(arr, orig_sr=22050, target_sr=TARGET_SR).astype(np.float32)
    if sr != TARGET_SR:
        return librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
    return arr.astype(np.float32)


def load_esb_config(dataset, hf_token):
    """Load + concatenate the configured split(s) with audio decoding disabled."""
    from datasets import load_dataset, concatenate_datasets, Features, Value
    parts = []
    for split in ESB_SPLITS[dataset]:
        ds = load_dataset(HF_ESB, dataset, split=split, token=hf_token or True)
        feats = ds.features.copy()
        feats["audio"] = {"bytes": Value("binary"), "path": Value("string")}
        parts.append(ds.cast(Features(feats)))
    return concatenate_datasets(parts) if len(parts) > 1 else parts[0]


def fetch_esb(dataset, needed, audio_dir, hf_token):
    """Write esb clips whose derived filename is referenced by the manifest."""
    ds = load_esb_config(dataset, hf_token)
    for sample in tqdm(ds, desc=f"{dataset}"):
        name = id_to_flac_name(sample["id"])
        if name not in needed:
            continue
        out_path = os.path.join(audio_dir, name)
        if os.path.exists(out_path):
            continue
        arr, sr = decode_audio(sample["audio"])
        if arr is None:
            continue
        sf.write(out_path, to_16k(arr, sr, dataset, name), TARGET_SR, format="FLAC")


def fetch_voxpopuli(needed, audio_dir, hf_token):
    """Pull VoxPopuli clips directly from the AA source repo by file_name."""
    from huggingface_hub import hf_hub_download
    for name in tqdm(sorted(needed), desc="voxpopuli"):
        out_path = os.path.join(audio_dir, name)
        if os.path.exists(out_path):
            continue
        try:
            cached = hf_hub_download(
                repo_id=VOX_REPO, filename=f"audio/{name}",
                repo_type="dataset", token=hf_token or True,
            )
        except Exception:
            continue  # reported as missing in the summary
        shutil.copyfile(cached, out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/preference_asr_testset.jsonl",
                    help="Path to the test-set manifest (relative to --root).")
    ap.add_argument("--root", default=".",
                    help="Release root; audio is written under <root>/data/<dataset>/.")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Subset of datasets to fetch (default: all referenced).")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                    help="HF token for gated datasets (gigaspeech, spgispeech).")
    args = ap.parse_args()

    manifest_path = args.manifest if os.path.isabs(args.manifest) \
        else os.path.join(args.root, args.manifest)
    if not os.path.isfile(manifest_path):
        sys.exit(f"Manifest not found: {manifest_path}")

    needed = defaultdict(set)
    for line in open(manifest_path, encoding="utf-8"):
        o = json.loads(line)
        needed[o["dataset"]].add(os.path.basename(o["audio_filepath"]))

    targets = args.datasets or sorted(needed)
    report = {}
    for ds in targets:
        if ds not in needed:
            print(f"[skip] {ds}: not referenced by manifest")
            continue
        if ds not in ALL_DATASETS:
            print(f"[skip] {ds}: unknown dataset")
            continue
        audio_dir = os.path.join(args.root, "data", ds)
        os.makedirs(audio_dir, exist_ok=True)

        present = lambda: sum(1 for n in needed[ds]
                              if os.path.exists(os.path.join(audio_dir, n)))
        if present() == len(needed[ds]):
            print(f"[ok]   {ds}: all {len(needed[ds])} clips already present")
            report[ds] = (len(needed[ds]), 0)
            continue

        print(f"\n=== {ds}: fetching {len(needed[ds]) - present()}/{len(needed[ds])} clips ===")
        try:
            if ds == "voxpopuli":
                fetch_voxpopuli(needed[ds], audio_dir, args.hf_token)
            else:
                fetch_esb(ds, needed[ds], audio_dir, args.hf_token)
        except Exception as e:
            print(f"[error] {ds}: {e}")
            if ds in GATED:
                print("        This dataset is gated -- accept its terms on the "
                      "HF page and pass --hf-token / set HF_TOKEN.")

        have = present()
        report[ds] = (have, len(needed[ds]) - have)
        if have < len(needed[ds]):
            missing = sorted(n for n in needed[ds]
                             if not os.path.exists(os.path.join(audio_dir, n)))
            print(f"[warn] {ds}: {len(missing)} clips unresolved, e.g. {missing[:3]}")

    print("\n================ SUMMARY ================")
    ok = True
    for ds in targets:
        if ds in report:
            have, miss = report[ds]
            if miss:
                ok = False
            print(f"  {'OK ' if miss == 0 else '!! '}{ds:<14} {have}/{have + miss} present")
    if not ok:
        print("\nSome clips are missing -- most likely a gated dataset without a "
              "valid --hf-token. See warnings above.")
        sys.exit(1)
    print("\nAll referenced audio is present. The benchmark is ready to run.")


if __name__ == "__main__":
    main()
