# Knowledge toolbox API

The knowledge toolbox lets a model inspect mission relationships, search eligible game
passages and read authored descriptions. Every session is bound to one prepared encounter.
The toolbox reads that encounter's existing context pool; it does not mutate game state.

Implementation: [`KnowledgeSession`](../src/endless_voices/knowledge.py).
The interface consists of Python methods and JSON function schemas, not HTTP endpoints
or an MCP server. Hosted and local models use the same tools.

## Session interface

```python
from pathlib import Path
from endless_voices.dataset.storage import SceneDataset

dataset = SceneDataset.load(Path("data/dataset"), "validation")
session = dataset.retrieval_session(0, database=None)
schemas = session.tool_schemas
overview = session.call_tool("get_mission", {"include_neighbors": True})
```

Pass an open `SceneDatabase` with its matching encoder to enable vector search.
Without a database, keyword search, navigation, history, reading and glossary lookup
remain available. The search schema only advertises `keyword` in that case.

The initial generation prompt already includes the current mission phase, known location,
resolved mission variables, history map and visible encounter. `get_mission` exposes
navigation metadata; it does not return an additional solver-state snapshot.

## Tool arguments

All calls take a JSON object. Unknown tools and unexpected arguments are rejected.
Optional arguments should be omitted to use their defaults.

### get_mission

List the selected mission's available scenes and direct mission relationships.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `mission` | string | Current mission | Exact eligible mission name. |
| `scene_id` | string | Omitted | Resolve the containing mission from an eligible scene ID. |
| `include_neighbors` | boolean | `false` | Also list scenes from direct prerequisites and dependents. |
| `kind` | `history`, `reference` or `all` | `history` | Restrict both listed scenes and navigable missions. |

Navigation defaults to history. Set `kind: "reference"` or `kind: "all"` explicitly
to explore independent writing references. A reference scene ID is rejected under the
default history filter, even when its mission also contains history scenes.

If both `mission` and `scene_id` are supplied, they must identify the same mission.
A glossary entry without a containing mission cannot be used as `scene_id`.
Pass the parent `scene_id` from search, not a passage `id`.

The result has this shape; identifiers and names below are illustrative:

```json
{
  "overview": {
    "mission": "Current mission",
    "include_neighbors": true,
    "kind": "history",
    "variables": {"<planet>": "Earth"},
    "neighbors": {"prerequisites": ["Earlier mission"], "dependents": []},
    "scenes": [
      {
        "scene_id": "scene-…",
        "kind": "history",
        "mission": "Earlier mission",
        "heading": "Earlier mission",
        "phase": "complete"
      }
    ]
  }
}
```

`variables` contains resolved values only for the current mission; other missions return
an empty object. `phase` appears when available. Neighbor names are filtered to missions
represented in the selected evidence category, plus the current mission. Relationships describe graph
edges, not proof that every connected mission happened in this playthrough.

The scene list contains metadata, not prose. Listing a scene does not mark it as read.
Read the listed IDs with `read_context` to expand into scene text. This exposes the
eligible portions of a mission, not its entire raw script or future branches.

### get_history

Read complete eligible history scenes within a prerequisite distance.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `depth` | integer ≥ 0 | Required | Maximum shortest-path distance from the current mission. |

Depth `0` includes preceding scenes within the current mission. Depth `1` also includes
direct prerequisites. This is graph distance, not a count of scenes or chronological turns.
Only eligible history is returned; independent references are excluded.

### search_context

Search eligible passages, optionally expanding each match into its full parent scene.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `query` | nonempty string | Visible encounter text | Search terms or semantic query. |
| `method` | `keyword` or `vector` | `keyword` | Ranking method; vector requires a database and encoder. |
| `kind` | `history`, `reference` or `all` | `history` | Restrict the evidence category. |
| `limit` | integer 1–100 | `5` | Maximum returned scenes, or passages when expansion is disabled. |
| `expand_scenes` | boolean | `true` | Return complete parent scenes instead of individual passages. |

Keyword search uses case-insensitive word overlap, heading matches and an exact substring
bonus. Any matching term can produce a result. Keyword search has no Boolean operators,
stemming or alias resolution. Vector search ranks passage embeddings by similarity.
Scores are ranking values, not confidence probabilities, and cannot be compared across methods.

With expansion enabled, each parent scene appears once, ranked by its strongest passage.
Results contain `matched_passage` with the matching passage's ID, line, index and score.
With expansion disabled, the result's `id` identifies a passage and `scene_id` identifies
its parent. Use that `scene_id` to inspect the containing mission or read the full scene.

The shared tool loop excludes previously delivered scene IDs from subsequent searches.
Receiving one passage therefore excludes its whole parent scene from later search results.
Explicit `read_context`, `get_history` and glossary lookups can still return that scene.

### read_context

Read complete passages or scenes by returned identifiers.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ids` | array of strings | Required | Eligible passage IDs or parent scene IDs. |

Results follow the requested ID order. Unknown or ineligible IDs reject the whole call.
Reading a scene does not automatically read neighboring scenes or missions.

### lookup_glossary

Search existing authored descriptions among the encounter's eligible reference passages.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `query` | nonempty string | Required | Name or descriptive terms. |
| `limit` | integer 1–100 | `5` | Maximum complete description blocks. |

Lookup uses the keyword ranking above, restricted to non-conversation references.
Available source types include planets, ships, outfits and governments. Results preserve
the original descriptions and source coordinates. Lookup is not an exact-name resolver,
complete game encyclopedia or separate character-biography database. No matches returns
an empty list; no description is generated to fill a gap.

## Evidence results and budgeting

The four reading/search tools return a Python list of documents. The shared tool loop
wraps that list for the model:

```json
{
  "documents": [
    {
      "id": "scene-…",
      "scene_id": "scene-…",
      "kind": "history",
      "mission": "Earlier mission",
      "heading": "Earlier mission",
      "path": "data/example.txt",
      "lines": [12, 15],
      "source_kind": "conversation",
      "depth": 1,
      "text": "Authored scene text…"
    }
  ],
  "omitted_documents": 0
}
```

All documents have source IDs, category, mission, heading, path, lines and source kind.
`mission` can be null for glossary material. History documents include `depth`, which can
be null when no prerequisite path exists. References include a `usage` label distinguishing
reference material from playthrough history. Raw passage search returns `excerpt` instead
of `text`, plus `passage_index`. Search results also contain `score`.

`omitted_documents` counts selected documents dropped to fit the caller's input budget;
it is not the total number of search matches beyond `limit`. Documents are dropped whole,
not truncated. Mission overviews must fit as a whole; there is no overview pagination.
The caller supplies the budget check, so limits can differ between local and hosted runs.

Tool methods raise `ValueError` for invalid calls. The shared loop returns errors to the
model as `{"error": "message"}`. The loop keeps delivered evidence IDs and tool traces;
direct Python callers must maintain `selected_scene_ids` themselves if they want search
to exclude already delivered scenes.

## Scope and verification

The toolbox reuses existing split and interpreted-history eligibility. Search, navigation
and reading cannot broaden that pool. Interactive narration does not execute game actions
or unlock new evidence. The `gameplay` package remains responsible for interpretation.

`verify_tool_context` checks saved evidence text and mission overviews against the eligible
pool. That check establishes evidence provenance; it does not judge whether the generated
continuation used the evidence correctly.
