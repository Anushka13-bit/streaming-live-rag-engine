"""Unit tests for the multi-intent decomposer's orthogonality guard and
fallback behavior (Section 3, Component 2 / Pitfall #5). The LLM call is
mocked so these run fast and don't need a live model.
"""

from unittest.mock import AsyncMock, patch

import pytest

from app.decomposer.multi_intent import _drop_near_duplicates, decompose


def test_drop_near_duplicates_removes_high_overlap():
    candidates = [
        "What is the venue capacity?",
        "What is the capacity of the venue?",  # near-duplicate of above
        "What is the cancellation policy?",
    ]
    deduped = _drop_near_duplicates(candidates)
    assert len(deduped) == 2


def test_drop_near_duplicates_keeps_orthogonal_queries():
    candidates = [
        "What is the venue capacity?",
        "What is the cancellation policy?",
        "What catering options are available?",
    ]
    assert _drop_near_duplicates(candidates) == candidates


@pytest.mark.asyncio
async def test_decompose_parses_llm_subqueries_and_assigns_ids():
    with patch(
        "app.decomposer.multi_intent.chat_json",
        new=AsyncMock(
            return_value=(
                {"sub_queries": ["What is the capacity?", "What is the cancellation policy?"]},
                42,
            )
        ),
    ):
        result = await decompose("capacity and cancellation policy?", parent_utterance_id="u1")

    assert len(result) == 2
    assert all(sq.parent_utterance_id == "u1" for sq in result)
    assert {sq.text for sq in result} == {
        "What is the capacity?",
        "What is the cancellation policy?",
    }


@pytest.mark.asyncio
async def test_decompose_falls_back_to_single_query_on_llm_failure():
    with patch(
        "app.decomposer.multi_intent.chat_json", new=AsyncMock(side_effect=RuntimeError("boom"))
    ):
        result = await decompose("what is the capacity?", parent_utterance_id="u1")

    assert len(result) == 1
    assert result[0].text == "what is the capacity?"


@pytest.mark.asyncio
async def test_decompose_merges_near_duplicate_llm_output():
    with patch(
        "app.decomposer.multi_intent.chat_json",
        new=AsyncMock(
            return_value=(
                {
                    "sub_queries": [
                        "What is the venue capacity?",
                        "What is the capacity of the venue?",
                    ]
                },
                10,
            )
        ),
    ):
        result = await decompose("what's the capacity?", parent_utterance_id="u1")

    assert len(result) == 1


async def _split(utterance: str, llm_output: list[str], name_words=frozenset()) -> list[str]:
    with patch(
        "app.decomposer.multi_intent.chat_json",
        new=AsyncMock(return_value=({"sub_queries": llm_output}, 1)),
    ):
        return [sq.text for sq in await decompose(utterance, "u1", name_words)]


async def test_invented_aspects_are_dropped():
    # Real llama3.2 output. Sharing only the venue's name is not enough.
    question = "what is the capacity of Ironworks Loft"
    result = await _split(
        question,
        [
            "What is the capacity of the event space at Ironworks Loft?",
            "What is the age restriction for Ironworks Loft?",
            "What is the check-in and check-out policy for Ironworks Loft?",
        ],
        frozenset({"ironworks", "loft"}),
    )
    assert question in result
    assert not any("age" in q or "check-in" in q for q in result)


async def test_dropped_paraphrase_is_still_searched_via_the_original_question():
    question = "How many people fit in Ironworks Loft and what about cancelling?"
    result = await _split(
        question,
        ["What is the capacity of Ironworks Loft?", "What is the cancellation policy?"],
        frozenset({"ironworks", "loft"}),
    )
    assert result == ["What is the cancellation policy?", question]


async def test_asked_aspects_are_all_kept():
    asked = [
        "What is the maximum capacity of the venue for a conference?",
        "What is the cancellation policy for booking a venue?",
        "What catering options are available for the venue?",
    ]
    assert await _split(
        "I'm looking for a venue that can hold around 400 guests for a conference "
        "and I also want to know the cancellation policy and catering options.",
        asked,
    ) == asked


async def test_single_question_keeps_the_users_words():
    question = "what is the capacity of Ironworks Loft"
    assert await _split(question, ["What is the seating capacity of Ironworks Loft?"]) == [question]
