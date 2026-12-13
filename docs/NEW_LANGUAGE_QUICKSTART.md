# Extend AthenaTTS-Bench to another language

You can source all your evaluation sentences from Wikipedia if you find
enough suitable examples. You can also bring your own text. In either case,
the manifest builders can pair each sentence with multiple readings and voices.

- [Use an LLM to find candidates and develop rules](#use-an-llm-to-help-build-your-dataset).
- [Try a small regex normalizer offline](#try-a-french-example-offline).
- [Collect and review Wikipedia text](#collect-build-validate).

## Use an LLM to help build your dataset

You can work with an assistant such as ChatGPT or Gemini outside the
repository. The collector fetches the actual text and revision links from
Wikipedia. The assistant can suggest sources, help label sentences and draft
Python rules. These steps require no changes to the Greek benchmark.

**1. Find articles.** Tell the assistant which language, dialect and TTS
challenges you want to test.

> Suggest 20 article titles in French for French Wikipedia covering transport,
> sports and science. Prioritize articles likely to contain times, measurements
> and abbreviations. Return one title per line. Leave out article text and URLs.

Save the suggestions in `titles.txt`. In the [fetch command](#collect-build-validate),
replace the two `--title` options and `--max-pages 2` with
`--titles-file titles.txt --max-pages 20`. Inspect the snapshot's `skipped`
list and use the offline build to extract candidates.

**2. Label the collected text.** Give the assistant batches of candidate
IDs and text, along with your scenario definitions.

> For each supplied ID, return the ID, a proposed scenario, the exact span
> that justifies it and any ambiguity a French speaker should check. Use
> “uncertain” if none fits. Keep the source sentences unchanged. Report gaps
> in coverage without inventing examples.

Match the labels back to the saved IDs and have a fluent reviewer verify
them. Keep article, revision and history links. If a scenario is sparse,
collect more articles or report the gap. Track any edited or newly generated
sentences separately so readers can identify which text came from Wikipedia.

**3. Draft a normalizer.** Set aside evaluation sentences first. Use separate
development examples with readings approved by a fluent speaker.

> Write a Python `normalize(text: str) -> str` function using only `re`.
> For this exercise, expand “dans 12 minutes” to “dans douze minutes”.
> Preserve “ligne 12”, “dans 112 minutes” and “dans 12,5 minutes”.
> Preserve punctuation and unrelated text. Include tests for these cases
> and for applying the function twice. List cases the rule does not cover.

Review the code and test it on unseen examples before freezing the rules.
Save the rules and tests with your experiment. The rules run locally without
an LLM. The repository's Gemini integration is for audio judging only.

**Optional third condition.** To compare the regex rules with an LLM's own
readings, ask for a normalized string per sentence ID. Check that the IDs
match, preserve the originals and save the outputs under `variants/fr_llm/`
using the same format as `fr_regex` below. Record the prompt, model, settings
and failures. With `["raw", "fr_regex", "fr_llm"]` in `preprocessing_methods`,
the builder prepares three jobs per sentence per voice.

## Try a French example offline

This example prepares two jobs for one voice. One uses “Le train part dans
12 minutes.” The other uses “Le train part dans douze minutes.” The rule
only covers this phrase. You need Python 3.10+ and a checkout of the repository.

Run these blocks from the repository root in a Bash-compatible shell. The
first creates a fresh `outputs/fr-demo/` directory and the configuration files
that the manifest builders need. The example uses a placeholder voice.

```bash
python3 - <<'PY'
from pathlib import Path
from greekttsbench.datasets import write_json

root = Path("outputs/fr-demo")
root.mkdir(parents=True, exist_ok=False)
text = "Le train part dans 12 minutes."
sentence = {
    "id": "train_01", "text": text, "word_count": 6,
    "source_url": "https://example.org/fr-demo",
    "characteristics": {"has_digit": True},
}
dataset = {
    "dataset_id": "fr_numbers_v1", "language": "fr", "scenario": "numbers",
    "source": ["Synthetic example"], "total_sentences": 1, "sentences": [sentence],
}
write_json(root / "datasets/numbers.json", dataset)

write_json(root / "systems.json", {"systems": [{"id": "example_fr"}]})
write_json(root / "asr.json", {
    "id": "whisperx_fr", "backend": "whisperx", "model": "large-v3",
    "language": "fr", "align": False,
})
write_json(root / "experiment.json", {
    "dataset_dir": str(root / "datasets"), "preprocessed_dir": str(root / "variants"),
    "preprocessing_methods": ["raw", "fr_regex"],
    "tts_systems_config": str(root / "systems.json"), "asr_config": str(root / "asr.json"),
    "audio_dir": str(root / "audio"), "transcript_dir": str(root / "transcripts"),
})
PY
```

Test the rule and save a matching variant for each dataset file. For your own
experiment, change `root`, replace `normalize` and its tests, and use your
method name in both the output path and `preprocessing_methods`.

```bash
python3 - <<'PY'
import re
from pathlib import Path
from greekttsbench.datasets import load_json, write_json

def normalize(text: str) -> str:
    return re.sub(r"\bdans 12(?= minutes\b)", "dans douze", text)

assert normalize("Départ dans 12 minutes !") == "Départ dans douze minutes !"
for example in ("ligne 12", "dans 112 minutes", "dans 12,5 minutes", "dans douze minutes"):
    assert normalize(example) == example

root = Path("outputs/fr-demo")
for path in sorted((root / "datasets").glob("*.json")):
    data = load_json(path)
    for row in data["sentences"]:
        row["original_text"] = row["text"]
        row["normalized_text"] = normalize(row["text"])
        assert normalize(row["normalized_text"]) == row["normalized_text"]
    write_json(root / "variants/fr_regex" / path.name, data)
PY
```

Validate the source and build the two manifests.

```bash
python3 scripts/validate_datasets.py --datasets-dir outputs/fr-demo/datasets \
  --strict-word-count --word-count-tolerance 0
python3 scripts/build_synthesis_manifest.py \
  --experiment-config outputs/fr-demo/experiment.json --fail-on-missing \
  --output outputs/fr-demo/synthesis.jsonl
python3 scripts/build_transcription_manifest.py \
  --experiment-config outputs/fr-demo/experiment.json \
  --synthesis-manifest outputs/fr-demo/synthesis.jsonl \
  --output outputs/fr-demo/transcription.jsonl
```

Expect one dataset, one sentence and **two rows in each manifest**. Check
`synthesis_text` for `12` and `douze`. Each transcription row should have the
same `utterance_id` as its synthesis row, the corresponding `expected_text`
and a WhisperX command with `--language fr`. Neither builder runs a model.

## Use your own language and systems

1. Put reviewed dataset JSON files directly in `dataset_dir`. Give each file
   a unique `dataset_id`, a scenario and a `language` code your ASR accepts.
   The dataset language takes precedence over the ASR configuration. Check
   the code even if the source Wikipedia edition has a similar name.
2. Start with `"preprocessing_methods": ["raw"]`. For a custom condition, save
   each variant under `<preprocessed_dir>/<method>/<original filename>` and
   add that method name to the list. Keep the dataset and sentence IDs, set
   `original_text` and `normalized_text`, and record the rules or model used.
   The manifest builder reads these files directly. The built-in `regex` and
   `llm` dataset methods pass non-Greek text through unchanged.
3. Give each compatible voice a distinct system ID in `systems.json`. The
   builder pairs every selected sentence and method with every enabled system.
   Use separate configurations for languages with different voice rosters.
   Set the ASR model, device and compute type before building the manifests.
   Pass `--experiment-config` explicitly as above. The default path
   `configs/experiment.json` is absent from this checkout.
4. Run your TTS system on each `synthesis_text` and save a WAV at `audio_path`.
   Run the generated WhisperX commands separately or supply JSON transcripts at
   `transcript_path` with a `text` field or a list of `segments` containing text.

Once audio and transcripts exist, these commands check the WAV files and
compute baseline word and character error rates (WER/CER) for the example.

```bash
python3 scripts/check_audio.py --manifest outputs/fr-demo/synthesis.jsonl \
  --output outputs/fr-demo/audio_qc.jsonl
python3 scripts/score_transcripts.py --manifest outputs/fr-demo/transcription.jsonl \
  --output outputs/fr-demo/scores.jsonl
```

**Check the scoring policy before interpreting the numbers.** The scorer
compares each transcript with that condition's `expected_text`. An ASR that
writes `12` for spoken `douze` can therefore change the measured error rate
even when both recordings sound identical. The default policy also treats
French `côte` and `cote` alike and can count an entire unspaced sentence as
one word. Test local examples and adapt [the scoring functions](../greekttsbench/metrics.py)
or use a separate scorer. The [audio judge prompts](../greekttsbench/mos_judge.py)
explicitly assess Greek pronunciation. Adapt them and check agreement with
fluent listeners before using them for another language.

## Collect, build, validate

To find source text, choose a Wikipedia edition and article titles in the
target language. Replace the contact placeholder with your own email or
contact URL. Only the fetch step needs internet access.

```bash
python3 scripts/collect_wikipedia.py fetch \
  --language fr --title 'Terre' --title 'Lune' --max-pages 2 \
  --user-agent 'AthenaTTS-Bench/0.1 (YOUR_CONTACT_URL_OR_EMAIL)' \
  --snapshot outputs/wiki-fr/snapshot.json

python3 scripts/collect_wikipedia.py build \
  --snapshot outputs/wiki-fr/snapshot.json \
  --dataset-id wiki_fr_candidates_v1 \
  --min-chars 25 --max-chars 300 --max-sentences 100 --seed 42 \
  --output outputs/wiki-fr/datasets/candidates.json

python3 scripts/validate_datasets.py \
  --datasets-dir outputs/wiki-fr/datasets --strict-word-count
```

`candidates.json` is a usable dataset-format file containing text, IDs, rough
word counts, source revisions/links, and review status. Fewer than 100 records
is normal if the source pool or filters yield fewer candidates. The collector
refuses to overwrite existing files. Choose a new output filename for another build.
`outputs/` is ignored by Git, so collection does not accidentally become part
of the frozen paper release.

Use `--titles-file` for a larger article list or `--category` for direct members
of a category in that edition. The [full guide](WIKIPEDIA_DATASETS.md) explains
selection limits, filtering, punctuation overrides, and attribution.

## Turn candidates into a reviewed dataset

1. Read each candidate with a fluent speaker. Remove broken sentences, unwanted
   markup, duplicates, unsuitable subject matter, and wrong-language passages.
2. Check sentence boundaries. For languages with unfamiliar punctuation or
   without spaces, try `--split-mode paragraph` in the offline build and apply
   a suitable segmenter afterward. Increase `--max-chars` for long paragraphs.
3. Define your evaluation scenarios and assign sentences to them. Wikipedia
   categories group articles by topic. The collector defaults to `unreviewed`.
   The manifest builder reads `scenario` at the dataset level, so group accepted
   sentences by scenario in separate JSON files with distinct `dataset_id` values.
4. Save reviewed versions in a separate directory. Keep source IDs/provenance,
   record exclusions and edits, and update `total_sentences` and `word_count`
   when text changes. Use `greekttsbench.datasets.rough_word_count` for this
   field and store any language-specific token count separately. Preserve
   parent IDs for split or merged records and assign unique new IDs. Change
   review status after review and run the validator on that directory.
5. Add a dataset card stating language/dialect/script, sources, scenarios,
   segmentation, filters, reviewer decisions, known gaps, attribution/terms,
   code version, and hashes. Freeze that version before synthesizing audio.

Use the [language review checklist](WIKIPEDIA_DATASETS.md#3-review-and-adapt-for-the-language),
then point `dataset_dir` at the reviewed files and follow the
[experiment steps](#use-your-own-language-and-systems).
