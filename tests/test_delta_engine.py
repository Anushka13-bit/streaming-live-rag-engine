"""Unit tests for the new-topic vs. refinement classifier (Section 3,
Component 4 — the hardest/most differentiating piece per the build spec).
LLM call mocked for determinism."""

from unittest.mock import AsyncMock, patch

import pytest

from app.schemas import AnswerVersion
from app.synthesis.delta_engine import classify_turn


@pytest.mark.asyncio
async def test_no_prior_answer_is_always_new_topic():
    classification, keywords, tokens = await classify_turn(None, "what is the capacity?")
    assert classification == "new_topic"
    assert keywords == []
    assert tokens == 0


@pytest.mark.asyncio
async def test_refinement_classification_parses_llm_output():
    prior = AnswerVersion(session_id="s1", version=1, text="The capacity is 450 guests.")
    with patch(
        "app.synthesis.delta_engine.chat_json",
        new=AsyncMock(
            return_value=(
                {
                    "classification": "refinement",
                    "affected_claim_keywords": ["international"],
                    "rationale": "adds a constraint",
                },
                15,
            )
        ),
    ):
        classification, keywords, tokens = await classify_turn(
            prior, "actually the attendees are international"
        )
    assert classification == "refinement"
    assert keywords == ["international"]
    assert tokens == 15


@pytest.mark.asyncio
async def test_malformed_llm_output_falls_back_to_new_topic():
    prior = AnswerVersion(session_id="s1", version=1, text="The capacity is 450 guests.")
    with patch(
        "app.synthesis.delta_engine.chat_json",
        new=AsyncMock(return_value=({"classification": "not_a_real_value"}, 5)),
    ):
        classification, keywords, tokens = await classify_turn(prior, "something unrelated")
    assert classification == "new_topic"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, is_comparison",
    [
        ("Actually, how does that compare with Ironworks Loft?", True),
        ("Compare it to Willowbrook", True),
        ("Compare the catering at Ironworks and Willowbrook", False),
    ],
)
async def test_comparison_with_prior_answer_is_always_a_refinement(text, is_comparison):
    prior = AnswerVersion(session_id="s1", version=1, text="Rental is $6,800.")
    llm = AsyncMock(return_value=({"classification": "new_topic"}, 5))
    with patch("app.synthesis.delta_engine.chat_json", new=llm):
        classification, _, _ = await classify_turn(prior, text)
    assert classification == ("refinement" if is_comparison else "new_topic")
    assert llm.called is not is_comparison
