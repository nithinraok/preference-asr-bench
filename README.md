# Preference-ASR

A benchmark **test set** for evaluating ASR systems on their ability to follow
natural-language *preference instructions*. Standard ASR test sets use
inconsistent conventions for numbers, disfluencies, entities, and casing, and
standard normalizers erase exactly the format distinctions users care about. As
a result they cannot measure whether a model produces output in the style a user
asked for. Preference-ASR pairs each audio clip with an instruction and a
matching reference, and is scored with a **preference-aware normalizer** that
selectively skips the normalization step the instruction is testing.

Built from seven open-source corpora (LibriSpeech, AMI, VoxPopuli, Common Voice,
SPGISpeech, GigaSpeech, Earnings-22) via a two-stage LLM-assisted pipeline with
human verification.

> **Audio is not included in this repository.** Only the manifest and tooling
> ship here; fetch the audio from its public sources with `download_audio.py`
> (see [Getting the audio](#getting-the-audio)). This keeps the repo light and
> respects the source corpora's licenses (GigaSpeech and SPGISpeech disallow
> audio redistribution).

## Layout

```
data/
  preference_asr_testset.jsonl   # test set (5,170 instruction instances)
  <corpus>/                      # audio, created by download_audio.py (git-ignored)
download_audio.py                # fetch audio from public sources (see below)
normalizer/
  preference_normalizer.py       # preference-aware normalizer for WER
  normalizer.py                  # vendored Open ASR Leaderboard normalizer (Apache-2.0)
  english_abbreviations.py       # vendored spelling map (Apache-2.0)
README.md
```

All `audio_filepath` values are relative to the repo root (e.g.
`data/ami/AMI_*.flac`), so run `download_audio.py` and your evaluation from the
repo root.

## Test set format

Each line is one JSON object:

```json
{
  "audio_filepath": "data/ami/AMI_EN2002a_H00_MEE073_0063079_0063650.flac",
  "duration": 5.71,
  "text": "Probably just two or two or three of whatever ...",
  "preference_text": "Probably just 2 or 2 or 3 of whatever ...",
  "instruction": "Perform speech recognition ... Inverse Normalize numbers to written form.",
  "preference_type": "normalization",
  "sub_category": ["numbers"],
  "direction": "itn",
  "dataset": "ami"
}
```

- `text` — original ground-truth transcript.
- `preference_text` — reference rewritten to satisfy the instruction (score against this).
- `instruction` — the natural-language preference instruction given to the model.
- `preference_type` — one of `normalization`, `entities`, `disfluencies`, `case`, `standard`.
- `sub_category` — fine-grained tags (e.g. `numbers`, `person_name`, `repetitions`, `lower_case`).
- `direction` — `tn`/`itn` (normalization) or `keep`/`remove` (disfluencies); absent otherwise.

## Categories

| Category | Sub-categories | Description |
|---|---|---|
| **normalization** | numbers, symbols, website_links | TN (written→spoken) or ITN (spoken→written) |
| **entities** | person, company, product, location, organization, drug, event | Entity names provided in the instruction for context biasing (incl. false positives) |
| **disfluencies** | repetitions, filler_words, false_starts, wrong_grammar | Keep or remove disfluencies per the instruction |
| **case** | lower_case, proper_punctuated_capitalized_format | Output casing preference |
| **standard** | — | No-preference baseline rows |

## Statistics

Unique audio clips per preference type, after priority dedup
(normalization > entities > disfluencies > case). Each clip yields one or two
instruction instances (e.g. both TN and ITN), giving **5,170** total rows in the
file over **3,210** unique preference clips (+335 standard baseline clips).

| Dataset | Norm. | Ent. | Disfl. | Case | Total |
|---|---|---|---|---|---|
| AMI | 25 | 6 | 163 | 213 | 407 |
| Common Voice | 17 | 98 | 3 | 234 | 352 |
| Earnings-22 | 102 | 37 | 108 | 90 | 337 |
| GigaSpeech | 88 | 118 | 132 | 181 | 519 |
| LibriSpeech | 23 | 92 | 34 | 445 | 594 |
| SPGISpeech | 105 | 72 | 41 | 198 | 416 |
| VoxPopuli | 49 | 257 | 58 | 221 | 585 |
| **Total** | **409** | **680** | **539** | **1,582** | **3,210** |

## Getting the audio

This repo ships manifests only. Fetch the audio for the clips the manifest
references from their public sources:

```bash
pip install "datasets>=2.18" huggingface_hub soundfile librosa numpy tqdm
python download_audio.py                       # all corpora
python download_audio.py --datasets librispeech ami   # a subset
```

Six corpora are fetched from `hf-audio/esb-datasets-test-only-sorted` (matched
exactly by sample id) and VoxPopuli from `ArtificialAnalysis/VoxPopuli-Cleaned-AA`
(matched exactly by `file_name`); all are written to the relative paths the
manifest expects. **GigaSpeech and SPGISpeech are gated**: accept their terms on
HuggingFace and pass `--hf-token` (or set `HF_TOKEN`). Any clip that cannot be
fetched is reported at the end.

## Evaluation

Score the model hypothesis against `preference_text` using the preference-aware
normalizer, passing each row so it can skip the step the instruction targets:

```python
from normalizer import PreferenceAwareNormalizer

norm = PreferenceAwareNormalizer()
ref = norm.normalize_entry(row["preference_text"], row)
hyp = norm.normalize_entry(model_output, row)
# then accumulate WER over (ref, hyp)
```

The normalizer skips: TN/ITN of numbers/symbols/links for `normalization`,
filler removal for `disfluencies` (keep), and lowercasing for `case` — so WER
reflects whether the model obeyed the instruction. `entities` and `standard` use
standard normalization.

## Licenses — read before redistributing audio

This repo distributes **manifests only, not audio** — `download_audio.py` fetches
each clip from its source. The seven corpora do **not** share one license, and
two of them prohibit redistribution of audio (hence the manifests-only design):

| Corpus | License | Audio redistribution |
|---|---|---|
| LibriSpeech | CC BY 4.0 | ✅ with attribution |
| AMI | CC BY 4.0 | ✅ with attribution |
| Common Voice | CC0 1.0 | ✅ public domain |
| VoxPopuli | CC0 (European Parliament source) | ✅ keep EP source notice |
| Earnings-22 | CC BY-SA 4.0 | ⚠️ allowed, but derivatives must stay **ShareAlike** |
| GigaSpeech | SpeechColab gated agreement | ❌ no — fetch via the SpeechColab agreement |
| SPGISpeech | Kensho, academic / non-commercial | ❌ no — register/download from Kensho |

**This repo distributes manifests + a downloader only — it does not republish
GigaSpeech or SPGISpeech audio.** GigaSpeech and SPGISpeech further restrict
their transcripts and derivatives; obtain the right to use those from the
original providers.

This repository is dual-licensed (see [`LICENSE`](LICENSE)):

- **Code** (`download_audio.py`, `normalizer/`) — Apache-2.0 (the vendored
  normalizer files are © OpenAI / HuggingFace, from the Open ASR Leaderboard).
- **Dataset annotations** (`instruction` / `preference_text` in the manifest) —
  CC BY-SA 4.0 (ShareAlike, to honor Earnings-22's license).
- **Source audio and original transcripts** — retain their per-corpus licenses
  above; this repo does not relicense them.

## Citation

If you use Preference-ASR, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

> N. R. Koluguri, S. Meister, N. Karpov, P. Zelasko, D. Raj, J. Balam, and
> B. Ginsburg, "Preference-ASR: A Preference-Aware Test Set for Benchmarking ASR
> in the Era of Speech LLMs," *under review at Interspeech 2026*.

Please also cite the seven source corpora.
