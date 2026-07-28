#!/usr/bin/env python3
"""
Rebuild the Preference-ASR audio from public sources.

The Preference-ASR dataset (manifest + redistributable audio) is hosted on the
Hugging Face dataset ``nvidia/preference-asr-bench``. This script fetches the
manifest (if it is not already present locally) and the exact audio clips it
references, writing them to the expected relative paths so the benchmark becomes
runnable.

Corpora
-------
The benchmark covers four corpora: AMI, LibriSpeech, Common Voice, and
VoxPopuli.

AMI, LibriSpeech and Common Voice audio is reproduced from the Open ASR
Leaderboard test data:

    hf-audio/esb-datasets-test-only-sorted   (config = dataset name)

For these, the on-disk filename equals the HuggingFace sample ``id`` (path
separators replaced by "_", any audio extension stripped, saved as 16 kHz mono
FLAC) -- identical to how the benchmark clips were originally extracted.

VoxPopuli is pulled from its actual source, where the manifest filenames are the
dataset's own ``file_name`` field (already 16 kHz mono WAV):

    ArtificialAnalysis/VoxPopuli-Cleaned-AA   (audio/<file_name>)

Common Voice (text only)
------------------------
The Preference-ASR release ships Common Voice **text labels only** -- its audio
is not redistributed. This script can still reconstruct the Common Voice audio
for you directly from the ESB source above; it is never served from an NVIDIA
mirror.

Mirror (authorized users)
-------------------------
AMI, LibriSpeech and VoxPopuli may also be pulled in one shot from an HF dataset
mirror that stores each clip at ``data/<corpus>/<filename>`` -- exactly the
layout this script writes. Pass ``--mirror-repo <org/name>`` (and a token with
read access if the mirror is private). Common Voice is never in the mirror -- its
audio is not redistributable -- so it always falls back to the ESB source.

Usage
-----
    pip install "datasets>=2.18" huggingface_hub soundfile librosa numpy tqdm

    python download_audio.py                              # all corpora
    python download_audio.py --datasets librispeech ami   # a subset
    python download_audio.py --manifest data/preference_asr_testset.jsonl --root .
    python download_audio.py --mirror-repo org/preference-asr-bench   # via mirror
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
DATASET_REPO = "nvidia/preference-asr-bench"   # hosts the manifest + redistributable audio
MANIFEST_IN_REPO = "data/preference_asr_testset.jsonl"

# HuggingFace split(s) to load per esb config. LibriSpeech test is split into
# clean/other; we load both and let the id filter pick the referenced clips.
ESB_SPLITS = {
    "ami": ["test"],
    "common_voice": ["test"],
    "librispeech": ["test.clean", "test.other"],
}
ALL_DATASETS = list(ESB_SPLITS) + ["voxpopuli"]

# Corpora that an HF mirror (``--mirror-repo``) is allowed to serve. Common Voice
# is deliberately excluded -- its audio is not redistributable, so it is only ever
# reconstructed from the ESB source by the user themselves (the manifest ships
# Common Voice text only).
MIRROR_DATASETS = {"ami", "librispeech", "voxpopuli"}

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


def to_16k(arr, sr):
    """Resample to 16 kHz mono."""
    import librosa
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
        sf.write(out_path, to_16k(arr, sr), TARGET_SR, format="FLAC")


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


def fetch_from_mirror(dataset, needed, audio_dir, repo, hf_token):
    """Pull clips for ``dataset`` from an HF dataset mirror that stores them at
    ``data/<dataset>/<filename>`` (e.g. an internal preference-asr-bench mirror)."""
    from huggingface_hub import hf_hub_download
    for name in tqdm(sorted(needed), desc=f"{dataset} (mirror)"):
        out_path = os.path.join(audio_dir, name)
        if os.path.exists(out_path):
            continue
        try:
            cached = hf_hub_download(
                repo_id=repo, filename=f"data/{dataset}/{name}",
                repo_type="dataset", token=hf_token or True,
            )
        except Exception:
            continue  # reported as missing in the summary
        shutil.copyfile(cached, out_path)


def ensure_manifest(manifest_path, dataset_repo, hf_token):
    """Make sure the manifest exists locally; if not, fetch it from the HF
    dataset (the manifest is not bundled in the code repo)."""
    if os.path.isfile(manifest_path):
        return
    from huggingface_hub import hf_hub_download
    print(f"Manifest not found locally; downloading from {dataset_repo} ...")
    cached = hf_hub_download(repo_id=dataset_repo, filename=MANIFEST_IN_REPO,
                            repo_type="dataset", token=hf_token or True)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    shutil.copyfile(cached, manifest_path)
    print(f"Manifest written to {manifest_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=MANIFEST_IN_REPO,
                    help="Path to the test-set manifest (relative to --root). "
                         "Auto-downloaded from --dataset-repo if absent.")
    ap.add_argument("--dataset-repo", default=DATASET_REPO,
                    help="HF dataset that hosts the manifest (and the "
                         "redistributable audio).")
    ap.add_argument("--root", default=".",
                    help="Release root; audio is written under <root>/data/<dataset>/.")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Subset of datasets to fetch (default: all referenced).")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                    help="HF token (only needed for a private --mirror-repo).")
    ap.add_argument("--mirror-repo", default=None,
                    help="Optional HF dataset repo (org/name) that mirrors the "
                         "redistributable corpora (AMI, LibriSpeech, VoxPopuli) at "
                         "data/<corpus>/<file>. When set, those corpora are pulled "
                         "from here instead of the public sources; Common Voice "
                         "always uses the ESB source.")
    args = ap.parse_args()

    manifest_path = args.manifest if os.path.isabs(args.manifest) \
        else os.path.join(args.root, args.manifest)
    try:
        ensure_manifest(manifest_path, args.dataset_repo, args.hf_token)
    except Exception as e:
        sys.exit(f"Manifest not found locally and could not be fetched from "
                 f"{args.dataset_repo}: {e}")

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
            if args.mirror_repo and ds in MIRROR_DATASETS:
                fetch_from_mirror(ds, needed[ds], audio_dir,
                                  args.mirror_repo, args.hf_token)
            elif ds == "voxpopuli":
                fetch_voxpopuli(needed[ds], audio_dir, args.hf_token)
            else:
                fetch_esb(ds, needed[ds], audio_dir, args.hf_token)
        except Exception as e:
            print(f"[error] {ds}: {e}")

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
        print("\nSome clips are missing -- see warnings above.")
        sys.exit(1)
    print("\nAll referenced audio is present. The benchmark is ready to run.")


if __name__ == "__main__":
    main()
