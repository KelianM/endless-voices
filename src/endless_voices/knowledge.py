"""Expose eligible game knowledge through model-callable lookup and reading tools."""

import re
from copy import deepcopy

from endless_voices.retrieval import RetrievalSession


def _tool(name, description, properties, required=()):
    parameters = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        parameters["required"] = list(required)
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}


class KnowledgeSession(RetrievalSession):
    """Provide mission navigation, search and source reading within an encounter's pool."""

    def get_mission(self, mission=None, scene_id=None, include_neighbors=False, kind="history", *,
                    record=True):
        """List eligible scenes and direct mission relationships without reading scenes."""
        if kind not in {"all", "history", "reference"}:
            raise ValueError("kind must be all, history or reference")
        if type(include_neighbors) is not bool:
            raise ValueError("include_neighbors must be a boolean")
        if mission is not None and (not isinstance(mission, str) or not mission):
            raise ValueError("mission must be a nonempty name")
        requested = mission
        if scene_id is not None:
            if (not isinstance(scene_id, str) or scene_id not in self._allowed
                    or kind not in {"all", self._allowed[scene_id][0]}):
                raise ValueError("Scene is not eligible for this encounter")
            resolved = self._allowed[scene_id][1]["mission"]
            if resolved is None:
                raise ValueError("This reference does not belong to a mission")
            if mission is not None and mission != resolved:
                raise ValueError("Scene belongs to a different mission")
            mission = resolved
        mission = mission or self.mission
        eligible = {block["mission"] for block_kind, block in self._allowed.values()
                    if kind in {"all", block_kind}} | {self.mission}
        if mission not in eligible:
            raise ValueError("Mission is not eligible for this encounter")
        graph = self._pool.graph
        neighbors = {
            "prerequisites": sorted(name for name in graph.get(mission, []) if name in eligible),
            "dependents": sorted(name for name, parents in graph.items()
                                 if mission in parents and name in eligible),
        }
        selected = {mission}
        if include_neighbors:
            selected.update(neighbors["prerequisites"] + neighbors["dependents"])
        overview = {
            "mission": mission,
            "include_neighbors": include_neighbors,
            "kind": kind,
            "variables": deepcopy(self._pool.variables) if mission == self.mission else {},
            "neighbors": neighbors,
            "scenes": [
                {"scene_id": sid, "kind": block_kind,
                 **{key: block[key] for key in ("mission", "heading", "phase") if key in block}}
                for sid, (block_kind, block) in self._allowed.items()
                if block["mission"] in selected and kind in {"all", block_kind}
            ],
        }
        if record:
            self.trace.append({"tool": "get_mission", "arguments": {
                "mission": requested, "scene_id": scene_id, "include_neighbors": include_neighbors,
                "kind": kind,
            }, "result_ids": []})
        return {"overview": overview}

    def _keyword_rank(self, query, kind, expand_scenes, *, glossary=False):
        if query is None:
            query = "\n\n".join(message["content"] for message in self._pool.encounter)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty text")
        if kind not in {"all", "history", "reference"}:
            raise ValueError("kind must be all, history or reference")
        if type(expand_scenes) is not bool:
            raise ValueError("expand_scenes must be a boolean")
        terms = set(re.findall(r"\w+", query.casefold()))
        if not terms:
            raise ValueError("query must contain a word")
        ranked = []
        for sid, (chunk, _) in self._chunks.items():
            block_kind, block = self._allowed[chunk["scene_id"]]
            if kind not in {"all", block_kind}:
                continue
            if glossary and block.get("source_kind", "conversation") == "conversation":
                continue
            words = set(re.findall(r"\w+", chunk["text"].casefold()))
            heading_words = set(re.findall(r"\w+", block["heading"].casefold()))
            matched = terms & words
            if not matched:
                continue
            score = len(matched) / len(terms) + len(terms & heading_words) / len(terms)
            score += int(query.casefold().strip() in chunk["text"].casefold())
            ranked.append((score, sid))
        documents, seen = [], set()
        for score, sid in sorted(ranked, key=lambda item: (-item[0], item[1])):
            chunk = self._chunks[sid][0]
            parent_id = chunk["scene_id"]
            if expand_scenes:
                if parent_id in seen:
                    continue
                seen.add(parent_id)
                document = self._document(parent_id, full=True, score=score)
                document["matched_passage"] = {
                    "id": sid, "line": chunk["line"], "passage_index": chunk["passage_index"],
                    "score": score,
                }
            else:
                document = self._document(sid, score=score)
            documents.append(document)
        return documents

    def search_context(self, query=None, kind="history", limit=5, expand_scenes=True,
                       method="keyword"):
        """Search eligible passages by keyword or vector similarity."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        if method == "keyword":
            ranked = self._keyword_rank(query, kind, expand_scenes)
        elif method == "vector":
            if self.database is None:
                raise ValueError("Vector search is not configured; use keyword search")
            ranked = self._rank(query, kind, expand_scenes)
        else:
            raise ValueError("method must be keyword or vector")
        documents = [doc for doc in ranked
                     if doc["scene_id"] not in self.selected_scene_ids][:limit]
        return self._record("search_context", {
            "query": query, "kind": kind, "limit": limit,
            "expand_scenes": expand_scenes, "method": method,
        }, documents)

    def lookup_glossary(self, query, limit=5):
        """Find available game descriptions among eligible reference passages."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer from 1 to 100")
        documents = self._keyword_rank(query, "reference", True, glossary=True)[:limit]
        return self._record("lookup_glossary", {"query": query, "limit": limit}, documents)

    @property
    def tool_schemas(self):
        """Return schemas for mission navigation and eligible evidence retrieval."""
        limit = {"type": "integer", "minimum": 1, "maximum": 100}
        kind = {"type": "string", "enum": ["history", "reference", "all"],
                "default": "history", "description":
                "History is current playthrough evidence. Request reference or all explicitly "
                "only for independent writing examples, not current mission facts."}
        return [
            _tool("get_mission", "List eligible scenes, mission neighbors and current variables. "
                  "Omit mission and scene_id for the current mission. "
                  "Use read_context to read scenes.", {
                      "mission": {"type": "string"}, "scene_id": {"type": "string"},
                      "include_neighbors": {"type": "boolean", "default": False},
                      "kind": kind}),
            _tool("get_history", "Read eligible mission history by prerequisite depth.", {
                "depth": {"type": "integer", "minimum": 0}}, ["depth"]),
            _tool("search_context", "Find eligible passages by keyword or semantic similarity. "
                  "Previously retrieved scenes are excluded. "
                  "Use returned scene_id with get_mission "
                  "to explore the containing mission.", {
                      "query": {"type": "string"},
                      "method": {"type": "string",
                                 "enum": ["keyword", "vector"] if self.database else ["keyword"],
                                 "default": "keyword"},
                      "kind": kind,
                      "limit": limit,
                      "expand_scenes": {"type": "boolean", "default": True}}),
            _tool("read_context", "Read complete passages by id or complete scenes by scene_id.", {
                "ids": {"type": "array", "items": {"type": "string"}}}, ["ids"]),
            _tool("lookup_glossary", "Find planet, ship, outfit and government descriptions. "
                  "The available source descriptions are not a complete glossary.", {
                      "query": {"type": "string"}, "limit": limit}, ["query"]),
        ]

    def call_tool(self, name, arguments):
        """Dispatch a model call within the encounter's existing eligibility boundaries."""
        methods = {"get_mission": self.get_mission, "get_history": self.get_history,
                   "search_context": self.search_context, "read_context": self.read_context,
                   "lookup_glossary": self.lookup_glossary}
        if name not in methods or not isinstance(arguments, dict) or "record" in arguments:
            raise ValueError("Unknown context tool or invalid arguments")
        try:
            return methods[name](**arguments)
        except TypeError as error:
            raise ValueError("Invalid context tool arguments") from error
