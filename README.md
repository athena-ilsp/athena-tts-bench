# AthenaTTS-Bench

AthenaTTS-Bench is a framework for evaluating how text-to-speech systems
handle linguistic challenges. The included Modern Greek benchmark accompanies
the accepted IEEE SLT 2026 paper by Georgios Syllas, Kosmas Kritsis, Georgios
Paraskevopoulos, and Vassilis Katsouros.

- **[Extend the framework to another language](docs/NEW_LANGUAGE_QUICKSTART.md).**
  Try an offline French example that compares `12` with `douze`. The guide
  also shows how to [use an LLM to suggest Wikipedia articles and draft regex rules](docs/NEW_LANGUAGE_QUICKSTART.md#use-an-llm-to-help-build-your-dataset).
- **[Inspect the Greek benchmark](docs/SLT2026_INPUTS.md).** The frozen texts,
  normalization outputs, system registry and manifests are available. Scores,
  listener data, audio, checkpoints and paper reproduction are pending.
  See [release progress](docs/RELEASE_PLAN.md).

## What carries over to another language?

| You can reuse | You provide or adapt |
| --- | --- |
| Wikipedia collection, revision tracking, seeded sampling and dataset validation | Reviewed sentences, language-specific segmentation and scenarios |
| Synthesis and WhisperX transcription manifests | TTS voices, a compatible ASR model and the tools to run them |
| Raw text and comparisons with externally normalized variants | Rules or prompts for numbers, dates, abbreviations and other local conventions |
| WAV checks, transcript scoring and score summaries | A tested policy for tokenization, accents and spelling, plus locally validated judge prompts if used |

Start with `raw` and supply your own normalized variants. The built-in `regex`
and `llm` dataset methods leave non-Greek text unchanged. The default scorer
folds accents and splits words on whitespace, which can hide errors or distort
word error rates in other languages. See the [collection and language review guide](docs/WIKIPEDIA_DATASETS.md).

## Paper scope

The accepted experiment uses 140 sentences (20 in each of seven scenarios),
three normalization conditions (`raw`, `regex`, `llm`), and 12 system slots:
5,040 core clips, with a separate 560-clip held-out validation set and a
30-listener study. The mixed-voice VITS slot retains its original assignment.
The development-only `vits_el_1gpu` system is excluded from the paper roster.

## Validate the paper inputs

```bash
python3 scripts/validate_slt2026_inputs.py
```

The [paper input guide](docs/SLT2026_INPUTS.md) describes the exact 140 texts,
420 normalized inputs, 5,040 core clips and 560 held-out clips, voice/reference
mappings, preserved historical warnings, and asset availability. Validation is
offline; audio and weights are not required.

## Offline quickstart

Use Python 3.10 or newer, from the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/validate_datasets.py --datasets-dir examples/offline/datasets --strict-word-count
python scripts/offline_example.py
python -m pytest -q
```

Installation fetches Python packages. The example and tests then run without
network access, GPU models, or API credentials. The three example sentences
are synthetic fixtures, separate from the paper's selected 140 sentences.

Build example raw/rule-normalized variants with:

```bash
python scripts/build_preprocessed_datasets.py \
  --input-dir examples/offline/datasets \
  --output-dir outputs/offline/preprocessed --method raw --method regex
```

The distribution name is `athena-tts-bench`; existing Python imports remain
`greekttsbench` and `preprocessing`. Install into a dedicated environment.

## Included code

- Dataset validation, normalization, and synthesis/transcription manifest builders.
- Normalization-aware WER/CER and orthographic comparison scores.
- WAV quality checks, saved judge-output parsers, and score summaries.
- Optional model wrappers for UTMOS, ECAPA, and audio judging.

The imported implementation is preserved byte-for-byte; see
[code provenance](docs/PROVENANCE.md). For new experiments, supply explicit
paths and configuration as shown in the [language guide](docs/NEW_LANGUAGE_QUICKSTART.md).
For the paper, use the saved manifests and Krikri outputs. The generic LLM
defaults differ from the paper configuration.
Optional inference dependencies and executed environments still require
separate verification; see [environments](environments/README.md).

## Citation and licensing

Paper metadata is in [CITATION.cff](CITATION.cff). Proceedings/DOI metadata will
be added once confirmed. The code license remains to be selected by the
owners; see [licensing status](docs/LICENSING.md) and
[third-party notices](THIRD_PARTY_NOTICES.md).
