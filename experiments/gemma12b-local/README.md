# Gemma 4 12B local experiment

The 8-bit Gemma 4 12B checkpoint completed all sixteen targeted repetition trials;
its 4-bit counterpart repeated until the output limit in six matched trials. The
8-bit model also completed the short prompt that produced malformed text at 4-bit.
Use the 8-bit build as the next local training candidate, subject to a training-memory
smoke test. These results do not establish its broader writing quality.

The experiment ran on 2026-10-26 on an M5 Pro Mac with 24 GB of unified memory.
No adapter was trained. Application defaults remain unchanged.

## Weight precision and repetition

Two prompts were selected because they failed in the original 4-bit scene comparison:
the later First Contact Hai turn and the later Commander Hines Harmony turn. Each
prompt ran with greedy decoding and temperature 0.7 at seeds 7, 42 and 123, using
both an 8-bit full-history attention cache and a native cache without quantization.
The original 4-bit greedy failures reproduced exactly, including their text.

| Decoding and attention cache | 4-bit weight loops | 8-bit weight loops |
| --- | ---: | ---: |
| Greedy, 8-bit cache | 2 / 2 | 0 / 2 |
| Greedy, native cache | 0 / 2 | 0 / 2 |
| Temperature 0.7, 8-bit cache | 2 / 6 | 0 / 6 |
| Temperature 0.7, native cache | 2 / 6 | 0 / 6 |
| All conditions | 6 / 16 | 0 / 16 |

All six output-limit failures contained repeated phrases, not merely unfinished
long answers. Failing outputs repeated a contiguous token block between 49 and
284 times. None of the sixteen 8-bit answers contained an adjacent repeated token
block in the checked widths of one to sixteen tokens, or the underscore fragments
seen in eight 4-bit answers. These deliberately selected failure cases do not
estimate the model's general failure rate.

A short mechanic-dialogue prompt was also decoded with a native cache and by
independently recomputing the full prefix for each generated token. Both methods
entered malformed `whiningededding...` repetition at 4-bit. At 8-bit, both produced
the same complete sentence and agreed on all 38 next-token choices:

> "I don't care if the life support is screaming; if I have to bypass one more thermal coupler with duct tape and a prayer, I'm walking off this ship."

The two checkpoints have identical tokenizer files, chat templates and generation
settings. Their model configurations differ only in weight-quantization settings.
Diagnostic settings differ only in the model path. All downloaded weight shards
passed their cache SHA-256 checks. The result strongly implicates the tested 4-bit
build or quantization path; it does not distinguish conversion errors from
precision sensitivity or establish that every 4-bit conversion will behave this way.
Tools, long context and incremental cache reuse were not necessary for the failure.

Peak MLX allocation on these prompts was 7.50 GB at 4-bit and 13.36 GB at 8-bit.
At 8-bit, native-cache allocation was about 40 MB above the quantized-cache peak.
The separate 8-bit playground configuration uses a native attention cache. The
existing playground worker successfully requested `courier-note`, accepted its
returned evidence and named Pell Station in the final reply. This synthetic check
verifies the native tool exchange, not retrieval quality across real encounters.

## Writing and latency evidence

The original comparison used twenty fixed prompts and saved 31B responses. Only the
4-bit 12B model has completed that full comparison and the blinded writing review.

| Measurement | 12B, 4-bit | Saved 31B, 4-bit |
| --- | ---: | ---: |
| Normal completions | 18 / 20 | 20 / 20 |
| Median total response time, all trials | 33.14 seconds | 48.94 seconds |
| Median time to first token, all trials | 14.64 seconds | Not recorded |
| Maximum recorded MLX allocation | 7.51 GB | 18.81 GB |
| Median output length, all trials | 405 tokens | 277 tokens |

The 12B model generated a median 31.56 tokens per second after prompt processing.
Inputs ranged from 812 to 8,192 tokens; prompt processing delayed the first token
by up to 25.78 seconds. The eighteen completed answers had a median total response
time of 31.72 seconds. The all-trial table retains both repetitive failures.
Historical 31B timings used an older runtime, so this is not a controlled speed
comparison. These measurements must not be attributed to the 8-bit checkpoint.

Two assistant reviewers assessed three blinded pairs each. The six preselected pairs
favored 31B three times, 12B once, and neither model twice. The reviewers preferred
31B's preservation of embassy locations and restraint in the Quarg greeting;
12B handled a postponed escort more directly. Both models spoke as the wrong
character in the first Hai encounter and made unsupported claims elsewhere.
The review identifies specific weaknesses, not a population ranking or human
preference estimate. Removing repetition does not show that 8-bit weights repair
these scene-grounding and style problems.

## Inputs and runtime

The pinned checkpoints are:

| Build | Hugging Face repository | Revision | Downloaded snapshot |
| --- | --- | --- | ---: |
| 4-bit | `mlx-community/gemma-4-12B-it-4bit` | `73bcf09092aa277861d5a191b989b666f7f32e8f` | 6.77 GB |
| 8-bit | `mlx-community/gemma-4-12B-it-8bit` | `200bb6db075e137a4deb08838865ac4ddb86292e` | 12.75 GB |

The isolated runtime uses MLX 0.32.4, MLX-LM 0.32.2 and Transformers 5.20.2.
Installation used downloaded wheels. All inference used Hugging Face and Transformers
offline modes. Peak memory measures MLX allocation, not total process or system memory.
Training memory and adapter compatibility have not been measured.

The twenty fixed prompts came from `outputs/generator-benchmark-8192-v1`: one initial
turn from each of fifteen conversation groups and five later turns chosen to improve
identity coverage. The selection contains five Republic, four Hai, nine Free Worlds
and two Quarg turns. Exact messages, targets, saved 31B responses and source hashes
are retained. The prompts predate the current retrieval-based application.

The twenty-scene run used temperature zero, thinking disabled, an 8,192-token input
ceiling, a 1,024-token output cap, 64-token prefill batches and an 8-bit full-history
attention cache. Prompts were not truncated. Trials had a 600-second ceiling and a
20 GB MLX allocation ceiling. Repetition trials kept the same inputs and output cap,
varied only the stated settings, and used a 180-second ceiling. Timing excludes model
loading. First-token latency may precede visible text.

Six writing pairs were selected before the main run finished. Candidate order was
randomized with seed 42, with model identities stored separately. Reviewers received
the full input context and authored continuation. Repeated turns are not independent
observations. The authored target is a reference, not an exact-match requirement.

## Reproduction

Run commands from the repository root. The 8-bit playground configuration uses the
isolated runtime and native attention cache:

```sh
.venv/bin/endless-voices play --config experiments/gemma12b-local/play-8bit.json
```

The original 4-bit configuration is `experiments/gemma12b-local/play.json`.
Weights and runtime wheels are already cached. For a fresh isolated runtime:

```sh
data/local/screen-env/bin/python -m venv data/local/gemma12b-env
data/local/gemma12b-env/bin/python -m pip install \
  --no-index --find-links=data/local/gemma12b-wheels 'mlx-lm==0.32.2'
```

`prepare.py` selects the twenty original comparison inputs. `smoke.py`, `run.py`
and `tools.py` record the original 4-bit checks; `review.py` exports the six blinded
pairs. `sampling.py` preserves the initial single-seed retry separately from the
main comparison. Preparation and one-off checks refuse to replace existing results.
Generation resumes missing results only when settings and input hashes match.

To reproduce the matched repetition comparison:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  data/local/gemma12b-env/bin/python experiments/gemma12b-local/repetition.py

gemma8_snapshot=data/local/hub/models--mlx-community--gemma-4-12B-it-8bit/snapshots/200bb6db075e137a4deb08838865ac4ddb86292e
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  data/local/gemma12b-env/bin/python experiments/gemma12b-local/repetition.py \
  --model "$gemma8_snapshot" --output outputs/gemma12b-local-v1/repetition-8bit

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  data/local/gemma12b-env/bin/python experiments/gemma12b-local/cache_check.py \
  --split-prefill --model "$gemma8_snapshot" \
  --output outputs/gemma12b-local-v1/repetition-8bit/cache-check-prefill.json
```

`download_8bit.py` downloads the pinned checkpoint using macOS certificate trust.
Run it with `HF_HUB_DISABLE_XET=1` when downloading on Wi-Fi. The short-prompt check
uses streaming-style prefill: all but the last prompt token are processed first.
An earlier exploratory full-prompt prefill check is retained separately and is not
the matched streaming-style comparison.

Raw inputs, responses, timings, checksums and reviews remain under
`outputs/gemma12b-local-v1/`. The `repetition/` and `repetition-8bit/` subdirectories
hold the matched trials. The latter also contains checkpoint compatibility checks,
`comparison.json`, and the worker probe with its request and response records.
Experiment scripts are disposable research records, not supported application commands.
