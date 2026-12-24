"""The prompt must not contain example facts: small models copy them into
answers. The citation example comes from the evidence instead."""

from unittest.mock import AsyncMock, patch

from app.schemas import EvidenceChunk, SubQuery
from app.session.session_store import SessionState
from app.synthesis.synthesizer import synthesize_new


async def test_citation_example_comes_from_the_evidence():
    llm = AsyncMock(return_value=("Rental is $9,500 [VENUE_003 §Pricing].", 1))
    evidence = [EvidenceChunk(doc_id="VENUE_003", section="Pricing", text="$9,500")]
    query = SubQuery(id="1", text="price?", parent_utterance_id="u")
    with patch("app.synthesis.synthesizer.chat_text", new=llm):
        await synthesize_new(SessionState("s"), "price?", [query], evidence)
    system_prompt = llm.call_args.args[0]
    assert '"... [VENUE_003 §Pricing]."' in system_prompt
    assert "Ballroom" not in system_prompt and "<" not in system_prompt
