"""Venue scoping: a question that names a venue must not be answered from
another venue's documents. Models are mocked; the corpus index is real."""

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from app.pipeline import Pipeline
from app.retrieval.scope import allowed_docs, named_docs
from app.schemas import AnswerVersion, Citation, EvidenceChunk, SubQuery, TranscriptChunk
from app.session.session_store import session_store

TITLES = {
    "POLICY_001": "Cross-Venue Booking and Travel Policy",
    "VENUE_001": "Grand Meridian Conference Center",
    "VENUE_002": "Willowbrook Garden Pavilion",
    "VENUE_003": "Ironworks Loft",
}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("what is the capacity of ironworks loft", {"VENUE_003"}),
        ("How much is Ironworks?", {"VENUE_003"}),
        ("Compare the Grand Meridian with Willowbrook", {"VENUE_001", "VENUE_002"}),
        ("I need a garden venue for a conference and a grand opening", set()),
    ],
)
def test_named_docs(text, expected):
    assert named_docs(text, TITLES) == expected


def test_shared_policy_stays_searchable_and_no_name_means_no_limit():
    assert allowed_docs({"VENUE_003"}, TITLES) == {"VENUE_003", "POLICY_001"}
    assert allowed_docs(set(), TITLES) is None


@pytest.fixture
def pipeline():
    return Pipeline().load()


async def _ask(pipeline, session_id, text, classification="new_topic"):
    """Runs one turn and returns the evidence handed to the answer model."""
    seen = {}

    async def synthesize(*args):
        seen["evidence"] = args[-1]
        return AnswerVersion(session_id=session_id, version=1, text="x"), 0

    with (
        patch(
            "app.retrieval.dense_index.embed", new=AsyncMock(return_value=list(np.ones(768)))
        ),
        patch(
            "app.pipeline.decompose",
            new=AsyncMock(return_value=[SubQuery(id="1", text=text, parent_utterance_id="u")]),
        ),
        patch(
            "app.pipeline.delta_engine.classify_turn",
            new=AsyncMock(return_value=(classification, [], 0)),
        ),
        patch("app.pipeline.synthesizer.synthesize_new", new=synthesize),
        patch("app.pipeline.synthesizer.synthesize_refinement", new=synthesize),
    ):
        await pipeline.handle_chunk(
            TranscriptChunk(session_id=session_id, text=text, timestamp_s=0.0)
        )
    return {e.doc_id for e in seen["evidence"]}


async def test_named_venue_never_gets_another_venues_evidence(pipeline):
    docs = await _ask(pipeline, "scope1", "What is the capacity of Ironworks Loft?")
    assert "VENUE_003" in docs
    assert docs <= {"VENUE_003", "POLICY_001"}


async def test_refinement_keeps_the_venue_and_new_topic_clears_it(pipeline):
    await _ask(pipeline, "scope2", "What is the capacity of Ironworks Loft?")
    docs = await _ask(pipeline, "scope2", "Actually, what about pricing?", "refinement")
    assert docs <= {"VENUE_003", "POLICY_001"}
    docs = await _ask(pipeline, "scope2", "Which venues have outdoor capacity pricing?")
    assert len(docs - {"POLICY_001"}) > 1


async def test_refinement_keeps_evidence_the_prior_answer_cited(pipeline):
    await _ask(pipeline, "scope3", "Which venues hold 200 guests and what is the capacity?")
    session = session_store.get("scope3")
    key = next(k for k in session.evidence_pool if k[0] == "VENUE_001")
    session.latest_answer.citations = [Citation(doc_id=key[0], section=key[1])]
    docs = await _ask(pipeline, "scope3", "Actually just Willowbrook Garden.", "refinement")
    assert {"VENUE_001", "VENUE_002"} <= docs and "VENUE_003" not in docs


async def test_refinement_leaves_out_old_evidence_nobody_cited(pipeline):
    await _ask(pipeline, "scope4", "What is the capacity of the venues?")
    session_store.get("scope4").add_evidence(
        [EvidenceChunk(doc_id="OLD_001", section="Unrelated", text="...", fused_score=1.0)]
    )
    docs = await _ask(pipeline, "scope4", "Actually, what about pricing?", "refinement")
    assert docs and "OLD_001" not in docs
