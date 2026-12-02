# Endless Voices

Dataset preparation, LoRA training and blinded response evaluation for authored
[Endless Sky](https://endless-sky.github.io/) dialogue.

## Setup

Use Python 3.11–3.13 and Git LFS:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
git lfs install --local
git lfs pull
```

Use `endless-voices --help` to list supported commands and
`endless-voices <command> --help` for command options. `python -m endless_voices` uses
the same CLI. Relative configuration and data paths resolve from the working directory;
the examples below run from the repository root. Dataset payloads, source inventory and upstream
licensing are stored in LFS. Raw source caches, model weights, secrets and run outputs
are ignored. Normal Git contains code, configuration, tests, code documentation,
dataset descriptions and architecture decisions.

## Prepare data

Prepare reproducible encounters from cached game sources, without loading a model
or tokenizer:

```sh
endless-voices prepare-dataset --splits train validation test \
  --output outputs/prepared-scenes
```

Preparation reports the current mission, completed count and elapsed time to stderr,
with an update every ten seconds during long missions. The final JSON result stays on
stdout. Source and configuration paths default to the repository inputs; `--output`
defaults to `data/dataset-resolved` and must not already exist. Preparation reconstructs
game histories; it does not run a model or build the vector index.

[Dataset inputs](data/README.md) explains source and mission selection. The
[published dataset](data/dataset/README.md) records release coverage and limitations;
use the pinned raw source cache alongside the prepared bundle.

The bundle saves game states, authored targets and source passage traces. It does not save
context pools or eligible-scene lists. Retrieval reconstructs those from the raw game files
and checks the original pool fingerprint. Keep the raw source cache at the manifest’s
`source_root` (relative to the bundle); source hashes are verified on load.

Validate a prepared bundle with:

```sh
endless-voices validate outputs/prepared-scenes/manifest.json
```

Add `--tokenizer /path/to/local/tokenizer --max-length 9216` to check complete sequence
lengths against a 9,216-token limit without downloading a tokenizer or model weights.
Validation checks the saved encounter and target; runtime selection checks retrieved context.

## Retrieve context

Build a passage index from a prepared dataset:

```sh
mkdir -p data/local
endless-voices index-context \
  --dataset outputs/prepared-scenes \
  --output data/local/context.sqlite
```

Progress is printed to stderr during context reconstruction, model loading, embedding and
SQLite writing, with a heartbeat every ten seconds during long steps. The generated index
at `data/local/context.sqlite` stays ignored and is rebuilt locally on each machine.
Create the output directory first. Use a new output path if an index already exists.

The default encoder is `Qwen/Qwen3-Embedding-0.6B`, which must already be cached in
`data/local/hub`. Use `--model` for another cached Qwen3 embedding model or local model
directory. Indexing does not download models. Passages and queries exceeding the encoder's
token limit fail without truncation. See `index-context --help` for device and encoding options.

Set `context.index` in the generation, training or benchmark configuration to this database.
Open the database with the same model and encoding settings used to build it.
Query encoding selects CUDA, then MPS, then CPU according to availability. Set
`context.device` to `cpu` to reserve GPU memory for dialogue generation. Device selection
does not change the encoding dtype or require an index rebuild.

The index stores authored passages with every placeholder intact, including fixed mission
values. Player names, sampled origins and other substitutions are applied only to the
eligible context returned by a retrieval session. Searches mentioning resolved names or
locations may therefore rank differently from searches using the authored wording.
Changing substitutions alone does not require new embeddings. New authored branches or
world-event descriptions need indexing if the database does not already contain them;
changed source text or encoding settings also require rebuilding the index.

Indexes built before this separation must be rebuilt once, at a new output path. Existing
prepared datasets remain usable; no dataset regeneration is required for this change.

Generation uses one retrieval loop for local and hosted models. Models call native tools
for history, semantic search and scene reads, then continue with the results in their
conversation. The same instructions and eligible evidence apply to every model. There is
no retrieval-turn cap; context budgets and hosted spending budgets still apply. Local MLX
runs use the tokenizer's tool parser; Transformers runs support Qwen's JSON-in-tool-tags
format. Unsupported formats fail explicitly.

Training and benchmark judges receive context selected beforehand: nearby prerequisite
history first, then scenes ranked by similarity. `context.depth` controls nearby history.

Planet descriptions retain their names and systems. Origin, destination and configured
planet descriptions appear in the initial prompt; planets in the reference scope or named
in visible context and history are also searchable, with interpreted description changes.
Dynamic search excludes scenes already selected, and the prompt states when no eligible
mission history exists.

All retrieval uses the same eligible scene pool. Search returns whole scenes ranked by their
strongest passage; the lower-level retrieval API also supports passage-only results. Runs
save actual prompts and retrieval traces. Prepared datasets do not save sampled prompts. Prerequisite-connected missions must share
one split. Prompts identify the current mission event and its known location without
copying the post-target state. A compact prerequisite map and chronological list of earlier
scene phases and IDs are provided upfront; `read_context` retrieves their text.

## Train and chat

Edit `configs/train.toml` with model, dataset and context-index paths, then run:

```sh
endless-voices train --config configs/train.toml
endless-voices chat --config configs/train.toml --adapter outputs/example-adapter
```

The trainer uses Transformers and PEFT LoRA with float32 base weights. It is not a quantized
31B training recipe. Adapter files are saved separately from base weights. Pin the model revision
and record dependencies with each run.

Training selects static context before loading the generator and reserves space for the
authored target within `data.max_length`. Selected messages and traces are saved in
`training_contexts.jsonl`. Training uses the tokenizer's chat template. `data.loss = "continuation"` trains the final
assistant passage; `"all"` trains all non-padding tokens. Inputs exceeding `data.max_length`
fail rather than being truncated. The model's tokenizer determines the required sequence limit.

`endless-voices generate --help` describes saved-response generation.

Explore prepared scenes in the game playground:

```sh
endless-voices play \
  --manifest outputs/prepared-scenes/manifest.json --split all \
  --config configs/play.json \
  --run outputs/benchmark/gpt-6-luna
```

Set `context.index` in the play configuration to the scene index built by `index-context`.
Existing viewer configurations also work. `view-samples --serve` opens the same playground.
The [play package](src/endless_voices/play/README.md) owns the interface, server and live
conversations independently of benchmark orchestration.

Choose an encounter, select a model, then use an authored player choice or write dialogue
or an action. Scenes without choices can begin with an empty reply. Conversations and
unfinished replies remain available when switching scenes or models within the page.
**Restart** starts a fresh conversation for the selected scene and model.

**Ship's log** shows actual archive lookups as they execute, with expandable arguments and
results. Hosted dialogue streams as text arrives. Local models show generation status and
live lookups, then reveal the parsed response when generation finishes. Thinking indicators
report model activity; private reasoning is not displayed. A failed turn keeps the last
completed conversation and the player's unsent reply.

**Compare responses** shows the authored continuation, a selected saved response and the
latest live reply. `--run` is optional and repeatable; each folder must belong to the same
dataset. **Start from → Selected saved response** continues the response selected in that
comparison. The authored target is never sent to the live model. The original sample reader
remains available through **Sample reader**; use `view-samples --output samples.html` for a
standalone export.

The playground is a scene sandbox. Dialogue can diverge, but retrieval eligibility and game
conditions remain fixed at the starting encounter. Narrated travel or mission completion
does not advance authored mission chains. Authored choices appear only at the opening;
subsequent turns use free-form replies.

The model selector discovers OpenAI and Anthropic text models using `.env`, plus downloaded
models in `local_configs`. Provider listings do not guarantee native tool support; rejected
requests appear as errors. Local MLX models use `data/local/screen-env/bin/python`, overridable
with `local_python`, and retain their configured input limits. Hosted requests use the
provider's context window. A live reply stops after sixteen retrieval rounds.

Hosted replies are billed to your API account. `--budget` caps estimated spending for models
with configured prices. Requests with unknown final costs retain their spending reservation.
Conversation and request logs go to a new `outputs/play-*` folder, or `--live-output`.
Browser conversations last until page reload or server restart; **Export log** saves the
visible conversation and activity. The server handles one generation at a time on loopback.

## Benchmark

Prepare a benchmark from a rebuilt validation dataset and indexed context:

```sh
endless-voices benchmark prepare \
  --dataset outputs/prepared-scenes --root outputs/benchmark \
  --config configs/benchmark.json
```

In the benchmark configuration, `context.tokenizer` and `context.max_input_tokens` control
selection of common judge evidence. Hosted input budgets are configured per model in
`context.hosted_max_input_tokens`, measured with that reference tokenizer rather than
provider billing token counts. Native requests include tool schemas, results and reasoning
in the budget. Local configurations set `max_input_tokens`; Gemma keeps 8,192 input tokens,
and input plus `max_output_tokens` must fit `context_ceiling`. Larger hosted budgets do not
enlarge the local prompt.

Judges receive common selected evidence, so a generator's retrieval choices
do not change the judge's reference context. Dynamic requests and returned context are
recorded separately for inspection.

The same command exposes `preflight`, `local-smoke`, `local`, `hosted`, `export`, `judge` and
`report` stages. Inspect `--help` and the configuration before running model stages. Local MLX
inference uses a separately installed MLX runtime; ordinary offline tests do not require it.
Hosted runners read provider keys from ignored `.env`, preserve requests and
results, enforce configured budgets and retain failures without silently retrying them.

[Evaluation behavior](docs/evaluation.md) describes blinding and reporting. The judge instruction
is maintained in `configs/judge-instructions.md`. Experiment outputs stay in ignored `outputs/`;
recorded investigations live in [experiments/](experiments/README.md).

## Development

```sh
pytest -q
ruff check src tests
```

Command parsing lives in `src/endless_voices/cli/`; reusable behavior lives in the rest
of the package. Ad-hoc investigation runners, inputs and findings live in `experiments/`.

The [design overview](docs/design.md) maps the system and its boundaries to the code.
Lasting decisions are recorded in [ADRs](docs/adr/README.md). See [NOTICE.md](NOTICE.md) for
source-data licensing; full upstream notices travel with the LFS datasets.
