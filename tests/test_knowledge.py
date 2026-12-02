"""Protect eligible evidence across keyword, graph and glossary tools."""

import json

import pytest

from endless_voices.context import ContextPool
from endless_voices.context_generation import (
    dynamic_messages,
    local_tool_results,
    tool_loop,
    verify_tool_context,
)
from endless_voices.knowledge import KnowledgeSession
from endless_voices.retrieval import SceneDatabase, scene_id


def passage(mission, text, line, **fields):
    return {"mission": mission, "heading": mission, "path": "missions.txt",
            "phase": "complete", "passages": [
                {"line": line, "text": text, "role": "passage"}], **fields}


def context_pool():
    return ContextPool(
        "sample", "conversation", "current", "Current mission: current.",
        [{"role": "user", "content": "A starship arrives at Earth."}],
        [passage("parent", "A starship carried the parcel to Earth.", 1),
         passage("parent", "The courier accepted payment.", 2),
         passage("ancestor", "The parcel was entrusted to the courier.", 3)],
        {"current": ["parent", "hidden"], "parent": ["ancestor"],
         "future": ["current"]},
        {"<planet>": "Earth"},
        [passage("other", "An unrelated voice speaks about Earth.", 4, reference=True),
         passage(None, "Earth is the ancestral home of humanity.", 5,
                 heading="Earth — planet, Sol system", name="Earth", source_kind="planet",
                 reference=True)],
    )


class Encoder:
    identity = "knowledge-test-v1"

    def embed(self, texts, *, kind):
        return [[1.0, 0.0] if "starship" in text else [0.0, 1.0] for text in texts]


def test_keyword_search_reads_rendered_scenes_without_an_embedding_database():
    pool = context_pool()
    session = KnowledgeSession(None, pool)
    matches = session.call_tool("search_context", {"query": "EARTH", "kind": "history"})
    assert [doc["scene_id"] for doc in matches] == [scene_id(pool.blocks[0])]
    assert "Earth" in matches[0]["text"]
    assert matches[0]["matched_passage"]["line"] == 1
    session.selected_scene_ids = {matches[0]["scene_id"]}
    assert session.search_context("Earth", kind="history") == []
    assert session.search_context("unmentioned") == []
    with pytest.raises(ValueError, match="not eligible"):
        session.read_context([scene_id(passage("hidden", "Earth secret", 99))])
    with pytest.raises(ValueError, match="not configured"):
        session.search_context("Earth", method="vector")


def test_mission_expansion_lists_only_available_scenes_and_can_be_read_by_id():
    pool = context_pool()
    session = KnowledgeSession(None, pool)
    current = session.get_mission()["overview"]
    assert current["variables"] == {"<planet>": "Earth"}
    assert current["neighbors"] == {"prerequisites": ["parent"], "dependents": []}
    assert current["scenes"] == []
    overview = session.get_mission(scene_id=scene_id(pool.blocks[0]),
                                   include_neighbors=True)["overview"]
    assert overview["neighbors"] == {"prerequisites": ["ancestor"], "dependents": ["current"]}
    assert overview["variables"] == {}
    ids = [doc["scene_id"] for doc in overview["scenes"]]
    assert ids == [scene_id(block) for block in pool.blocks]
    assert all("text" not in doc for doc in overview["scenes"])
    assert session.selected_scene_ids == set()
    assert [doc["scene_id"] for doc in session.read_context(ids)] == ids
    with pytest.raises(ValueError, match="not eligible"):
        session.get_mission("hidden")


def test_glossary_lookup_returns_source_descriptions_instead_of_matching_dialogue():
    pool = context_pool()
    session = KnowledgeSession(None, pool)
    result = session.call_tool("lookup_glossary", {"query": "Earth"})
    assert [doc["scene_id"] for doc in result] == [scene_id(pool.references[1])]
    assert result[0]["source_kind"] == "planet"
    assert "ancestral home" in result[0]["text"]
    assert session.lookup_glossary("unmentioned") == []


def test_vector_search_preserves_ranking_without_exposing_other_indexed_scenes(tmp_path):
    pool = context_pool()
    hidden = passage("hidden", "starship secret", 99)
    with SceneDatabase.create(tmp_path / "scenes.db",
                              [*pool.blocks, *pool.references, hidden], Encoder()) as database:
        session = KnowledgeSession(database, pool)
        result = session.search_context("starship", method="vector", limit=1)
        assert result[0]["scene_id"] == scene_id(pool.blocks[0])
        assert session.search_context("Earth", kind="history")[0]["scene_id"] == result[0]["id"]
        with pytest.raises(ValueError, match="not eligible"):
            session.read_context([scene_id(hidden)])


def test_mission_navigation_does_not_count_unread_scenes_as_retrieved_evidence():
    pool = context_pool()
    session = KnowledgeSession(None, pool)
    selected_id = scene_id(pool.blocks[0])

    def ask(messages, turn):
        if turn == 0:
            call = {"name": "get_mission", "arguments": {"include_neighbors": True}}
        elif turn == 1:
            assert selected_id in messages[-1]["content"]
            assert "carried the parcel" not in messages[-1]["content"]
            call = {"name": "read_context", "arguments": {"ids": [selected_id]}}
        else:
            return {"role": "assistant", "content": "The courier nods."}, []
        return {"role": "assistant", "content": ""}, [call]

    trace = {}
    messages, _ = tool_loop(
        session, dynamic_messages(session.initial_messages(), session.history_count),
        ask, local_tool_results, lambda messages: True, trace,
    )
    assert trace["selected_scene_ids"] == [selected_id]
    verified = verify_tool_context(pool, messages, trace["selected_scene_ids"])
    assert "carried the parcel" in verified[0]["content"]
    assert "accepted payment" not in verified[0]["content"]
    overview_message = next(message for message in messages
                            if message.get("name") == "get_mission")
    overview = json.loads(overview_message["content"])
    overview["overview"]["variables"]["<planet>"] = "Invented world"
    overview_message["content"] = json.dumps(overview)
    with pytest.raises(ValueError):
        verify_tool_context(pool, messages, trace["selected_scene_ids"])


@pytest.mark.parametrize("method", ["keyword", "vector"])
def test_search_defaults_exclude_matching_reference_scenes(tmp_path, method):
    pool = context_pool()
    with SceneDatabase.create(tmp_path / "scenes.db",
                              [*pool.blocks, *pool.references], Encoder()) as database:
        session = KnowledgeSession(database, pool)
        result = session.call_tool("search_context", {"query": "Earth", "method": method})
        assert result and all(doc["kind"] == "history" for doc in result)
        references = session.search_context("Earth", method=method, kind="reference")
        assert references and all(doc["kind"] == "reference" for doc in references)
        assert {doc["kind"] for doc in session.search_context(
            "Earth", method=method, kind="all")} == {"history", "reference"}


def test_navigation_defaults_hide_reference_neighbors_and_same_mission_branches():
    pool = context_pool()
    pool.references.extend([
        passage("future", "A later destination is revealed.", 80, reference=True),
        passage("parent", "An alternative branch names another destination.", 81, reference=True),
    ])
    session = KnowledgeSession(None, pool)
    overview = session.call_tool("get_mission", {"include_neighbors": True})["overview"]
    assert overview["neighbors"] == {"prerequisites": ["parent"], "dependents": []}
    assert {doc["scene_id"] for doc in overview["scenes"]} == {
        scene_id(block) for block in pool.blocks if block["mission"] == "parent"}
    for reference in pool.references[-2:]:
        with pytest.raises(ValueError, match="not eligible"):
            session.get_mission(scene_id=scene_id(reference))
        explicit = session.get_mission(scene_id=scene_id(reference), kind="reference")
        assert explicit["overview"]["scenes"]
        assert all(doc["kind"] == "reference" for doc in explicit["overview"]["scenes"])
    with pytest.raises(ValueError, match="not eligible"):
        session.get_mission(mission="future")
    expanded = session.get_mission(include_neighbors=True, kind="all")
    assert expanded["overview"]["neighbors"]["dependents"] == ["future"]
    messages = dynamic_messages(pool.messages(), len(pool.blocks))
    messages.append({"role": "tool", "content": json.dumps(expanded)})
    verify_tool_context(pool, messages, [])
