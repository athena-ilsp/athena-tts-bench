# AthenaTTS-Bench release progress

## Extending the framework to another language

You can start a new experiment now, independently of the SLT 2026 results
release. The [language quickstart](NEW_LANGUAGE_QUICKSTART.md) shows how to
write and test a small French regex rule and prepare jobs for both `12`
and `douze` offline.

You can [ask an LLM for help](NEW_LANGUAGE_QUICKSTART.md#use-an-llm-to-help-build-your-dataset)
suggesting article titles, labeling sentences and drafting normalization
rules. The collector retrieves the source text from Wikipedia. The resulting
regex rules run locally without a model.

| Stage | Available today | What needs work for each language |
| --- | --- | --- |
| Build a dataset | Bring your own JSON or [collect Wikipedia candidates](WIKIPEDIA_DATASETS.md) with revision links, filters and seeded sampling. | Review sentence boundaries and source quality with fluent speakers. Define and balance the scenarios. |
| Compare text variants | Pair raw text with externally prepared variants by sentence ID. | Supply local rules or prompts. The built-in dataset methods leave non-Greek text unchanged. |
| Prepare speech jobs | Generate synthesis manifests and WhisperX commands that carry the dataset language. | Choose and run compatible TTS and ASR systems. Check the language code and voice for each system. |
| Evaluate outputs | Check WAV files and compute word and character error rates from saved transcripts. | Test how scoring handles spelling, accents and word boundaries. Adapt the Greek judge prompts and validate metrics against local listener ratings. |

The included benchmark covers Modern Greek. A new language needs its own
reviewed dataset and evaluation protocol before its scores can be interpreted
or compared across languages. Keep new datasets, configurations and results
separate from the frozen `slt2026` files.

## SLT 2026 release progress

The authors have submitted the camera-ready paper. The release preserves the
accepted experiment's sampling, exclusions, scoring and statistical methods.

| Step | Scope | Status |
| --- | --- | --- |
| 1 | Python package, offline example, tests and CI | [Available](../README.md#offline-quickstart) |
| 2 | 140 texts, 420 normalized inputs, paper protocol, system registry and core/held-out manifests | [Available](SLT2026_INPUTS.md) |
| 3 | Frozen scores, sanitized study exports, versioned prompts, expected outputs and paper reproduction | Pending |
| 4 | Verified asset index/download tools, licenses, complete guides and release audit | Pending |

### Verification before releasing scores

A private copy with SHA-256 hashes preserves the currently available source,
normalization outputs, manifests, metric records, and the 30 top-level survey
exports. Older nested survey snapshots are excluded. The archived manuscript
has yet to be verified against the submitted version. Each table and figure
still needs to be matched to its inputs.

- Preserve original sentence and utterance IDs and normalized text.
- Keep the existing subset of 5,040 core and 560 held-out clips, excluding
  `vits_el_1gpu`.
- Preserve VITS sentence-to-speaker assignment and actual generation settings.
- Preserve missing and failed rows. Verify the expected metric counts during
  export. The core set has an expected 18 missing WER scores and 4,990 parsed
  judge rows. The held-out set has an expected 3 missing WER scores and 556
  parsed judge rows.
- Preserve accepted aggregation, weighting, rounding, and paired tests.
- Reconcile 30 listeners, 930 primary Part-A observations, 30 repeats, and
  240 Part-B observations before publishing sanitized trial records.
- Document any differences from the manuscript for author review and keep
  the original data and computations intact.

### Offline paper reproduction

Step 3 will include frozen scores, the exact judge prompts and settings,
approved study records and analysis code. The planned command
`python scripts/reproduce_paper.py --preset slt2026` is still pending.
It will use saved scores offline. Rescoring audio and generating new speech
require separate model environments and assets.

### Inputs still to confirm

- Exact submitted manuscript/bibliography/figure for the final expected cells.
- Code license chosen by the owners, and separate text/model/audio terms.
- Consent and redistribution status for minimized study records and natural
  recordings. The original participant exports remain private.
- Deployed questionnaire, trial mappings, and original training projects
  where these are absent from the evaluation workspace.

Audio and checkpoints approved for distribution will have versioned
downloads and checksums. The final paper release will be immutable. Later
experiments get separate presets and result directories.

### Training and release process

Training recipes and corpus preparation are planned for a separate repository.
You can use an existing TTS system for a new language experiment. Training
code and private corpora are outside this evaluation release.

The maintainer reviews and pushes each release step as a separate commit
before the next step begins.
