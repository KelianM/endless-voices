# System design

Endless Voices prepares game scenes, trains models to continue those scenes and compares
continuations with the original writing. The [README](../README.md) contains usage;
[ADRs](adr/README.md) explain lasting decisions.

## Preparation

[Gameplay reconstruction](../src/endless_voices/gameplay/README.md) parses pinned game
sources, infers mission dependencies and interprets compatible histories. The gameplay
package owns symbolic state, event timing, dialogue branches, mission scheduling and
reproducible encounter sampling. The interpreter supports a bounded subset of game
behavior and does not reproduce arbitrary game saves.

[DatasetBuilder](../src/endless_voices/dataset/builder.py) consumes reconstructed encounters
and creates examples. Dataset preparation owns split eligibility, writing references,
prompts and publication. Prerequisite-connected mission chains stay in one split.
Gameplay receives excluded mission names without depending on dataset split rules.

Prepared records contain the instruction, visible encounter and target. The prompt names
the current mission event and its known location without exposing post-target state. Game states and source passage traces preserve the selected history. Retrieval reconstructs
eligible history and writing references from the hash-verified raw game source; mission
graphs and reference lists are not saved per encounter.
[SceneDataset](../src/endless_voices/dataset/storage.py) verifies artifact hashes, reconstructed pool fingerprints and ownership across every published split.
[Record validation](../src/endless_voices/contracts.py) defines the record invariants.

## Retrieval

A static SQLite database holds passage vectors and interpreted scenes.
[Retrieval sessions](../src/endless_voices/retrieval.py) enforce each example's eligibility
before searching or reading. History represents preceding events; independent references
supply writing examples from distinct authored passage branches, each with a compatible
prefix. Reference alternatives do not need to match the saved playthrough. Search ranks a scene by its strongest passage and returns the
whole scene ([ADR 11](adr/0011-rank-passages-and-return-their-parent-scenes.md)).

[Knowledge tools](../src/endless_voices/knowledge.py) expose that eligible pool to models.
The [toolbox API reference](knowledge-api.md) documents arguments, results and limitations.
`get_mission` lists a mission's available scenes and direct prerequisite/dependent neighbors;
`read_context` reads the returned IDs. Navigation lists do not count as retrieved prose. Search and navigation default to history;
independent references require an explicit `kind: "reference"` or `kind: "all"`.
`get_history` reads preceding scenes by depth. `search_context` defaults to case-insensitive
keyword matching; `method: "vector"` uses the existing passage embeddings. Both search
methods return the same source-attributed documents and omit previously retrieved scenes.
`lookup_glossary` searches available planet, ship, outfit and government descriptions,
not a separately authored glossary. Descriptions remain limited to the encounter's pool.

The initial prompt already supplies mission phase, known location, resolved variables and
the history map. The knowledge module consumes reconstructed context; gameplay remains
responsible for interpreting game state. No MCP server or new dataset is required.
Keyword search, navigation and lookup also work with `KnowledgeSession(None, pool)`;
the normal indexed workflow retains vector search and its configured embedding model.

[Context retrieval](../src/endless_voices/context_generation.py) uses the same tool loop and
instructions for local and hosted generation, retaining the conversation between calls.
Provider APIs and local chat templates supply their native call formats. Training and judge
preparation select nearby history, then semantic matches, within a token budget
([ADR 10](adr/0010-let-agents-retrieve-context-through-shared-tools.md)).

## Interactive play

The [play package](../src/endless_voices/play/README.md) owns the local game interface,
conversation sessions and HTTP event stream. Prepared scenes and optional saved runs enter
through the existing reader loader. Benchmark orchestration does not import play code.
Both callers use shared inference accounting, provider formats and retrieval tools.

Live turns retain native tool evidence between replies. Hosted text and tool execution
stream to the browser; complete replies become conversation history only after successful
generation and recording. The browser keeps separate conversations per scene and model.
Play currently changes dialogue, while the selected scene's retrieval eligibility and
mission conditions stay fixed.

## Training and evaluation

[Training](../src/endless_voices/train.py) selects static context before loading the model,
reserving space for the target. [Generation](../src/endless_voices/generate.py) supports
retrieval tools and withholds targets and private evaluation metadata from the generator.
Runs save actual messages and retrieval traces rather than relying on later reconstruction.

The benchmark supplies common static evidence to judges independent of each generator’s retrieval choices.
Blinded evaluation compares the final writing; retrieval traces show how each generator
selected its context. [Evaluation documentation](evaluation.md) describes reporting limits.

Command parsing lives in [cli/](../src/endless_voices/cli/); reusable behavior lives in the
package. [Experiments](../experiments/README.md) contain disposable investigations.
