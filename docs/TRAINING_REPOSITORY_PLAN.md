# Plan: consolidated TTS training repository

Status: planning only. Destination repository: **to be supplied by the maintainer**.
Inventory date: 2026-09-22. No destination repository has been created and no
training code, datasets, or checkpoints have been migrated by this document.

## Purpose and scope

Create one repository containing our task-relevant data preparation, captioning,
training, fine-tuning, adapter merging, model export, and inference handoff code,
with pinned references to the public projects it depends on. Cover every trained
system evaluated in SLT 2026, plus the stock Chatterbox baseline needed to explain
the comparison. Preserve the provenance of code contributed by upstream authors
inside our forks; a fork is not entirely original project code.

AthenaTTS-Bench remains the home of evaluation texts, manifests, scores, and paper
reproduction. The new repository owns training recipes and model/data lineage.
Connect them through the existing [system registry](../configs/slt2026/systems.json)
and [model asset IDs](../configs/slt2026/model_assets.json), with immutable release
references rather than duplicated, independently edited benchmark inputs.

The current Wikipedia collector produces candidate evaluation text. Training TTS
also requires paired speech and transcripts; it does not supply that speech.
Include instructions for bringing a new language's paired data, adapting text and
speaker processing, and checking model language support. Equivalent quality across
languages is not promised.

## 1. Source repositories and code to recover

These are locally discovered origins and HEADs, **not verified historical training
revisions**. During migration, recover the checkout used for each actual run,
including local modifications, nested external checkouts, and cluster-only files.
Preserve source snapshots before refactoring. Do not reset or clean source repos.

| Our repository | Discovery HEAD | Candidate code and records to consolidate |
| --- | --- | --- |
| [gsyllas/vits](https://github.com/gsyllas/vits) | `e28ddca30e5eb353f9bdae76ffa548ea1f7572c9` | Greek data preparation, `train.py`/`train_ms.py`, Greek text/phoneme processing, `configs/greek_ms_from_scratch_4gpu.json`, distributed launchers, speaker mapping, inference/export modifications |
| [gsyllas/finetune-hf-vits](https://github.com/gsyllas/finetune-hf-vits) | `d3144d24fa48d0c0ed346f746a9bf512220b9955` | `run_vits_finetuning.py`, discriminator conversion, modified training utilities, male/female configs, dataset adapters, SLURM wrappers, checkpoint selection/export |
| [gsyllas/chatterbox-tts](https://github.com/gsyllas/chatterbox-tts) (local checkout named `greek-chatterbox`) | `e50b0c11a3c19356493e03e7e3b84f6e1483c0f2` | `configs/greek.env`, metadata conversion, silence audit/trimming, `scripts/02_finetune_t3.sh`, prefetch and SLURM scripts, runtime upstream patches, LoRA merge and multilingual inference |
| [gsyllas/parler-tts](https://github.com/gsyllas/parler-tts) | `5885c30ce3b98a6a8d8d7eae199b7152a981b86f` | Training modifications, `leonardo/configs/multi_v2_det.json` and `multi_v2_llm.json`, launchers, preprocessing/cache code, model export and speaker descriptions |
| [gsyllas/dataspeech](https://github.com/gsyllas/dataspeech) | `461ed816c6be9d7b47748524c80d86514e324fea` | Corpus assembly, annotation/tagging, deterministic and LLM descriptions, named-speaker mapping, `leonardo/login/04_prepare_named_variant.sh`, pipeline configs and jobs |
| [gsyllas/tts-preprocessing](https://github.com/gsyllas/tts-preprocessing) | `675a377a4ca3ad80cffc2079167afaa757a8f7f6` | Audio audit/preparation, `process_datasets.py`, metadata handling, filtering, normalization and exclusion reports; verify which versions actually fed the paper runs |
| [gsyllas/SLT_evaluation](https://github.com/gsyllas/SLT_evaluation) | `74191335e9bd4d9d7ef5b7475912a8498947b0ef` | Selected synthesis wrappers, checkpoint references, run handoff notes and compatibility patches needed to link trained artifacts to evaluated systems |

Additional recovery sources:

- `tts_dataset_tool/prepare_tts_dataset.py` exists locally without a Git origin.
  Establish authorship, license, and actual use before importing it.
- Recover the independent Parler Colab notebooks, training configs, base adaptation
  and LoRA steps. A synthesis wrapper is not a substitute for the training notebook.
- Recover Leonardo run directories, resolved job environments, logs, training state,
  dataset manifests, cache metadata, and checkpoint hashes. Record missing items.
- At discovery, VITS, MMS, Parler, preprocessing, and evaluation workspaces contain
  local changes or untracked files. Inventory relevant files and their hashes;
  do not assume HEAD includes them or import unrelated workspace files.

For each imported file, record origin URL, historical commit if known, original
path, source SHA-256, destination path, local patch, license, and the run(s) using
it. Keep unknowns explicit. Include all relevant project code, but exclude caches,
credentials, private recordings, unrelated experiments, and machine environments.

## 2. Public projects to reference and pin

Use references plus exact revisions for public dependencies. Keep our wrappers and
patches in the new repo. If upstream code must be included, retain its license and
attribution and document the imported revision. Do not clone a moving default
branch during a supposedly reproducible training run.

| Public source | Role |
| --- | --- |
| [jaywalnut310/vits](https://github.com/jaywalnut310/vits) | Original VITS implementation behind our scratch-training fork |
| [ylacombe/finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) | MMS/VITS fine-tuning and discriminator conversion |
| [facebook/mms-tts-ell](https://huggingface.co/facebook/mms-tts-ell) | Greek MMS base model; pin actual weights, tokenizer, config and conversion inputs |
| [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) | Chatterbox model implementation and upstream model references |
| [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning) | Plan A T3 training harness used by our wrapper, including its LoRA/merge path |
| [davidbrowne17/chatterbox-streaming](https://github.com/davidbrowne17/chatterbox-streaming) | Streaming/deployment integration in our Chatterbox project; establish its precise role in the evaluated run |
| [huggingface/parler-tts](https://github.com/huggingface/parler-tts) | Parler model/training implementation; recover exact multilingual Mini base revision per run |
| [huggingface/dataspeech](https://github.com/huggingface/dataspeech) | Upstream speech annotation/description pipeline behind our fork |
| [Kyubyong/css10](https://github.com/Kyubyong/css10) | CSS10 corpus reference; recover exact Greek source files and revision |
| [Mozilla Common Voice](https://commonvoice.mozilla.org/) | Corpus reference; identify the exact Greek release and cleaned-subset derivation |

Our Chatterbox notes also reference
[stlohrey/chatterbox-finetuning](https://github.com/stlohrey/chatterbox-finetuning),
[JarodMica/chatterbox](https://github.com/JarodMica/chatterbox),
[99eren99/chatterbox-multilingual-finetuning](https://github.com/99eren99/chatterbox-multilingual-finetuning),
and [petermg/Chatterbox-TTS-Extended](https://github.com/petermg/Chatterbox-TTS-Extended).
Inventory any project-specific modifications and document these as alternatives
or ancillary tools unless run evidence establishes a paper dependency. Do not
misidentify the separate streaming LoRA workflow as the paper's Plan A LoRA run.

Also pin transitive components actually used: PyTorch/CUDA, Transformers,
Accelerate, Datasets, PEFT, tokenizer/phonemizer and eSpeak resources, codecs,
audio libraries, annotation models, and caption-generation models. Derive these
from recovered environments and execution records, not today's latest releases.
Keep code licenses, base-weight terms, and dataset terms separate.

## 3. Training-data inventory

The following counts are reported in the available historical manuscript. They
are starting evidence, **not verified counts after each model's filtering or final
train/validation split**, and must be checked against the submitted camera-ready
and actual training manifests.

| Proposed corpus ID | Source | Reported size | Availability and required recovery |
| --- | --- | --- | --- |
| `cv_el_clean` | Common Voice Greek, cleaned multispeaker subset | 14,312 utterances; about 17 h | Public source; recover release, cleaning/selection code, source IDs, speaker IDs, split seed and exact subset manifest |
| `css10_el` | CSS10 Greek audiobook | 1,843 utterances; about 4 h | Public source; recover archive/version, selection and transcript/audio processing |
| `news_male` | Proprietary male news speaker, four outlets | 12,220 segments; 38.9 h; 44.1 kHz source | Private; recover internal lineage, segmentation, verified transcripts and exclusions; no raw public redistribution is planned |
| `news_female` | Proprietary female news speaker, five outlets | 10,120 segments; 37.8 h; 44.1 kHz source | Private; same internal recovery and release limitation |
| `male_small` | Separate proprietary male speaker | 2,570 segments; 3.5 h; 44.1 kHz source | Private; identify corpus and speaker independently from `news_male`; preserve Colab/base-training lineage |

Create a data card and versioned manifest specification for every corpus. Capture:

- Source version, acquisition reference, provenance, language, speaker mapping,
  recording conditions, original sampling rate, and permitted uses/access route.
- Original and training transcript relationship; Unicode handling, verbalization,
  punctuation, number/acronym treatment, and any normalization applied in practice.
- Segmentation, silence trimming, resampling, channel conversion, duration bounds,
  quality filters and duplicate detection, with parameters and rejection reasons.
- Counts/hours before and after every stage, exact split membership and hashes,
  per-speaker distribution, random seeds, and deterministic regeneration commands.
- For descriptions: annotation inputs, tag thresholds, templates, prompts, model
  revisions/settings, speaker-name mapping, failed outputs and repair policy.

The historical manuscript describes normalized Greek transcripts and reserved
natural recordings excluded from every training/fine-tuning set. Verify these
claims from data; do not apply a new normalizer and call the result historical.
Keep training validation, benchmark held-out natural speech, and inference voice
references as separate roles. Check overlap using source recording/segment IDs,
raw and processed audio hashes, and source time ranges where available; filename
changes alone must not hide shared audio. Document unavailable overlap evidence.

Public-data recipes should enable users to rebuild the permitted public inputs or
bring their own paired corpus. Private corpora receive public cards and synthetic
schema examples; retain restricted manifests/audio/transcripts privately unless
release rights are established. Publish permitted metadata only. Public-data-only
training is a new recipe, not reproduction of private-data paper checkpoints.

## 4. Per-system training coverage

Use these eight existing asset IDs. They map to twelve benchmark system slots;
female/male rendering of one checkpoint does not necessarily mean two trainings.
The recipes below are reported lineage to verify, not completed reproducibility
claims. Rates are the benchmark output rates; recover preprocessing rates too.

| Asset ID | Benchmark system(s) | Reported training data and method | Required recipe/artifact |
| --- | --- | --- | --- |
| `vits_4gpu` | `vits_el_4gpu` | All five corpora; multispeaker training from scratch; reported 300 epochs; 22.05 kHz | Four-GPU config/launcher, Greek symbol/phoneme pipeline, full speaker map, split files, selected `G_90000.pth`, matching config and inference patch |
| `mms_female` | `vits_hf_single_female` | `news_female`; Greek MMS single-speaker fine-tune; 16 kHz | Base/conversion lineage, resolved female config, actual completed epochs/steps, tokenizer, selected checkpoint |
| `mms_male` | `vits_hf_single_male` | `news_male`; Greek MMS single-speaker fine-tune; 16 kHz | Equivalent male recipe and independently verified checkpoint selection |
| `chatterbox_base` | `chatterbox_el_base_female`, `chatterbox_el_base_male` | Stock multilingual zero-shot baseline; no project training; 24 kHz | Exact upstream weights/components and female/male reference provenance; record upstream training information only as documented by upstream |
| `chatterbox_lora3` | `chatterbox_el_lora3_female`, `chatterbox_el_lora3_male` | `news_male` + `news_female`; reported three-epoch T3-only LoRA; 24 kHz | Plan A harness and runtime patches, effective config, adapter, rank/alpha/targets, base revision, merge command and `t3_finetuned_merged.safetensors` |
| `parler_det` | `parler_tts_el_det_vasiliki`, `parler_tts_el_det_michalis` | All five corpora; reported 200 epochs; deterministic descriptions; 44.1 kHz | Exact Mini base, deterministic dataset snapshot, named speakers, `multi_v2_det.json`, final checkpoint and conditioning contract |
| `parler_llm` | `parler_tts_el_llm_vasiliki`, `parler_tts_el_llm_michalis` | Same reported audio as det; 200 epochs; LLM descriptions; 44.1 kHz | LLM description snapshot/generation pipeline, audio/split equivalence check, `multi_v2_llm.json`, final checkpoint |
| `parler_colab` | `greek_male_lora_colab` | Greek adaptation using `cv_el_clean` + `css10_el` + `male_small`, followed by adaptation on `male_small`; 44.1 kHz | Both training stages and notebooks, base revision, LoRA config/weights, merge behavior and evaluated compatibility patch |

For every trained asset recover optimizer, learning rate/schedule, warmup, losses,
effective batch size, accumulation, epochs AND steps, seed, precision, hardware,
GPU count, distributed settings, duration/text limits, frozen/trainable modules,
resume history, checkpoint selection criterion and resolved command/config.
Record estimates separately from measured runtimes/VRAM. Keep inference settings
and reference clips distinct from training hyperparameters.

For the Colab lineage, existing evaluation notes identify the base
[`syllasgiorgos/parler-tts-mini-multilingual-to-greek-v1.1_deterministic_50_epochs`](https://huggingface.co/syllasgiorgos/parler-tts-mini-multilingual-to-greek-v1.1_deterministic_50_epochs)
and adapter [`syllasgiorgos/test_Lora_finetune_colab`](https://huggingface.co/syllasgiorgos/test_Lora_finetune_colab).
The evaluated adapter was a **local patched copy**, removing `corda_config` for
PEFT 0.13.2 compatibility. Recover original and patched hashes and the patch;
the current hosted adapter alone does not establish the evaluated artifact.

## 5. Known uncertainties to resolve before labeling recipes historical

1. **MMS epochs and validation:** the available manuscript reports 50 epochs per
   voice; both discovered single-speaker configs specify 25. They also set
   `eval_split_name` to `train`. Recover effective job arguments, resume history,
   trainer state and dataset layout. State what was actually run; do not silently
   replace historical validation behavior with a newly designed split.
2. **Parler det/LLM lineage:** the manuscript describes two separately trained
   models, but an older evaluation handoff note says one shared checkpoint with
   different prompts. Match actual inference checkpoint hashes to training runs
   and dataset snapshots before settling this. Compare det/LLM audio and splits.
3. **Caption generation:** current dataspeech notes mention Qwen and older Llama
   defaults, plus optional Omni experiments. Recover the generator and exact
   descriptions consumed by the paper runs. Do not equate an optional pipeline
   or today's regenerated LLM text with the original training descriptions.
4. **Chatterbox versions:** resolve stock versus fine-tuned T3 initialization,
   component revisions, target-step-to-epoch calculation, LoRA merge provenance,
   and the exact external harness checkout. Existing notes cover multiple runs.
5. **VITS speaker/text processing:** recover the complete speaker map, including
   how Common Voice speakers were grouped, and the symbol/phonemizer compatibility
   changes used for inference. The benchmark uses female ID 0 and male ID 1;
   that does not establish the full training speaker assignment.
6. **Colab and missing assets:** recover both training stages, exact notebook
   revisions and adapter patch. Hosted names and epoch counts in model names
   alone are insufficient evidence of a run.
7. **Data and paper revision:** reconcile nominal corpus totals with per-model
   consumed rows and held-out exclusions. The locally available manuscript is
   historical, not yet verified as the submitted camera-ready source.

Use a per-item status such as `verified`, `reported`, `conflicting`, or `missing`,
with evidence pointers. Preserve unresolved findings instead of inventing values.
Keep older VITS one-GPU/full-Chatterbox/other experiments outside the paper preset;
include relevant recovered experimental code in a clearly identified archive.

## 6. Proposed destination layout

```text
README.md                       # quickstart, scope, availability, benchmark link
CITATION.cff
LICENSES/                       # approved project and upstream notices
provenance/                     # source manifest, patches, historical evidence index
upstream.lock.json              # URLs, commits, model revisions, hashes
configs/                        # resolved historical configs and separate examples
data/
  registry/                     # corpora, schema, speaker maps, availability
  cards/                        # one card per corpus
  recipes/                      # import, clean, split, resample, export
  splits/                       # permitted manifests; restricted-data instructions
captions/                       # annotation, deterministic and LLM pipelines
training/
  vits/
  mms/
  chatterbox/
  parler/                       # det, llm and independent Colab stages
notebooks/                      # recovered, sanitized notebooks with source lineage
environments/                   # isolated, pinned environments per family/pipeline
launchers/                      # portable commands and optional SLURM templates
inference/                      # load/merge/export and benchmark handoff
models/                         # model cards and small artifact registry, no weights
scripts/                        # preflight, validation, explicit asset retrieval
tests/fixtures/                 # synthetic paired-data and caption examples
docs/                           # training guides, language adaptation, known gaps
```

These are proposed paths, not currently implemented commands. Adapt organization
as source recovery reveals shared code. Parameterize storage/cache/output roots,
keep HPC accounts and private paths out of defaults, and disable automatic Hub
pushes/uploads. Store large permitted assets outside Git with versioned download
locations and hashes. Explicitly mark assets unavailable when no release exists.

## 7. Migration sequence and inspection points

Execute only after the maintainer provides the destination. Make one reviewable
local commit per step, report changes and verification, then stop for inspection.
The maintainer pushes; the agent never pushes. Resume the next step when directed.
If a step becomes too large, split it into smaller commits with the same review
cycle. Do not bundle a full retraining campaign into repository migration.

| Step | Deliverable | Acceptance check |
| --- | --- | --- |
| T0 | Source/run inventory, private snapshots of relevant dirty changes, historical commit/asset evidence and unresolved-items ledger | All eight assets and twelve slots map to sources; gaps explicitly recorded; no source repo altered |
| T1 | Destination skeleton, notices, provenance schema, pinned upstream references and environment strategy | Each planned import has origin/license status; no private payloads or automatic upload commands |
| T2 | Shared corpus preparation, five data cards, schemas, public acquisition recipes, split/exclusion checks and synthetic fixture | Fixture prepares offline; missing private data gives actionable guidance; audit counts and overlap checks work |
| T3 | Dataspeech annotation, named speakers, deterministic and LLM description paths | Deterministic fixture output stable; LLM outputs traceable to frozen prompts/model/settings; failed descriptions visible |
| T4 | VITS scratch-training recipe and benchmark export adapter | Config/speaker/symbol checks, tiny training/checkpoint reload where resources permit; historical artifact mapping verified or clearly incomplete |
| T5 | Separate male/female MMS recipes and discriminator conversion | Base/tokenizer/config compatibility, resolved epoch discrepancy or explicit unresolved status, tiny run/reload |
| T6 | Chatterbox baseline loading, T3 LoRA training, adapter merge and export | Base/adapter compatibility, frozen module selection, merge/load/synthesis smoke check |
| T7 | Parler det/LLM recipes plus recovered Colab base/adapter stages | Dataset/audio equivalence report, description/tokenizer checks, load/merge/synthesis smoke checks; lineage conflicts surfaced |
| T8 | Model cards, permitted asset downloads, beginner and new-language guides, release audit | Clean-install fixture workflow works; all IDs link back to AthenaTTS-Bench; reproducibility/availability status accurate per asset |

Use lightweight CPU checks for schemas, preprocessing, split leakage, metadata,
and config validation. Run meaningful small GPU training/load checks when hardware
and source assets are available; record anything not executed. A smoke check does
not establish paper-quality reproduction. Full retraining and comparison require
separate runs with their own outputs and resource estimates.

## 8. Completion criteria and later inputs

The repository is ready when a reader can identify the data and exact code behind
each system, prepare permitted public or user-supplied paired data, run a documented
training route, and export a model through a clear inference contract. Each route
must state whether it is historically verified, a usable substitute recipe, or
blocked by missing evidence/assets. Do not claim exact checkpoint reproduction
from private-data-free examples or bit-identical GPU training.

Inputs still to obtain during the relevant steps:

- Destination repository URL from the maintainer.
- Historical cluster snapshots/logs, checkpoints and effective environments;
  any missing owned repositories or external notebook sources.
- Submitted camera-ready source for resolving reported versus executed settings.
- Code-license decisions, corpus/weight release permissions, permitted metadata
  scope and asset hosting locations.
- Available hardware for training smoke checks, followed separately by any desired
  full retraining runs.

This planning document can move into the future training repository at T1, with
AthenaTTS-Bench retaining a link. Benchmark score/study release work continues under
its separate [release plan](RELEASE_PLAN.md).
