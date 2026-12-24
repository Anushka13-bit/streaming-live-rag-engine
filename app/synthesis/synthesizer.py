"""[4] Session-Aware Synthesis — turns fused evidence into a grounded,
cited answer; handles first answers, in-place refinements, and
presentation-only reformats without ever discarding session state.
"""

from __future__ import annotations

from app.llm.ollama_client import chat_text
from app.schemas import AnswerVersion, EvidenceChunk, SubQuery
from app.session.session_store import SessionState
from app.synthesis.grounding_verifier import verify

BASE_SYSTEM_PROMPT = """You are a grounded answering assistant. You must \
answer using ONLY the EVIDENCE block below — never use outside knowledge.

Rules:
- EVERY sentence that states a fact (a number, a policy, a price, a rule) \
MUST end with a citation marker [DOC_ID §Section], copying the doc_id and \
section EXACTLY as shown in the evidence headers. A sentence with no \
citation is treated as unverified and deleted before the user sees it, so \
omitting citations makes your answer disappear — always include them.
- If the evidence does not cover part of the question, say so explicitly \
(e.g. "The corpus does not specify...") instead of guessing.
- Quote figures exactly as written. Never calculate new ones.
- Be concise. Address every sub-question asked.
- Do not repeat the question back; just answer.
"""

_RETRY_SUFFIX = (
    "\n\nIMPORTANT: your previous answer had NO citation markers at all, so "
    "it was discarded. Rewrite the full answer and put a [DOC_ID §Section] "
    "marker at the end of every factual sentence."
)


def _format_evidence(evidence: list[EvidenceChunk]) -> str:
    if not evidence:
        return "(no evidence retrieved)"
    return "\n\n".join(
        f"[{e.doc_id} §{e.section}]\n{e.text}" for e in evidence
    )


def _uncited_notes(sentences: list[str]) -> list[str]:
    return [f"No citation supports: \"{s[:120]}\"" for s in sentences]


def _uncited_gaps(sub_queries: list[SubQuery], evidence: list[EvidenceChunk]) -> list[str]:
    if evidence:
        return []
    return [f"No corpus evidence found for: \"{sq.text}\"" for sq in sub_queries]


async def _chat_with_citation_retry(
    system_prompt: str, user_prompt: str, evidence: list[EvidenceChunk]
):
    if evidence:
        # A real marker, not a sample sentence: small models copy sample facts
        # and placeholders into the answer.
        marker = f"[{evidence[0].doc_id} §{evidence[0].section}]"
        system_prompt += f'\nA correctly cited sentence ends like this: "... {marker}."\n'
    raw_text, tokens = await chat_text(system_prompt, user_prompt)
    result = verify(raw_text, evidence)
    if evidence and not result.citations:
        retry_text, retry_tokens = await chat_text(
            system_prompt + _RETRY_SUFFIX, user_prompt, temperature=0.0
        )
        retry_result = verify(retry_text, evidence)
        if retry_result.citations:
            return retry_result, tokens + retry_tokens
    return result, tokens


async def synthesize_new(
    session: SessionState,
    question_text: str,
    sub_queries: list[SubQuery],
    evidence: list[EvidenceChunk],
) -> tuple[AnswerVersion, int]:
    user_prompt = (
        f"QUESTION:\n{question_text}\n\n"
        f"SUB-QUESTIONS:\n" + "\n".join(f"- {sq.text}" for sq in sub_queries) + "\n\n"
        f"EVIDENCE:\n{_format_evidence(evidence)}"
    )
    result, tokens = await _chat_with_citation_retry(BASE_SYSTEM_PROMPT, user_prompt, evidence)

    gaps = _uncited_gaps(sub_queries, evidence) + _uncited_notes(result.uncited_sentences)
    uncertainty = " ".join(gaps) if gaps else None

    version = AnswerVersion(
        session_id=session.session_id,
        version=len(session.answer_versions) + 1,
        text=result.cleaned_text,
        citations=result.citations,
        uncertainty=uncertainty,
    )
    return version, tokens


async def synthesize_refinement(
    session: SessionState,
    new_utterance_text: str,
    evidence: list[EvidenceChunk],
) -> tuple[AnswerVersion, int]:
    prior = session.latest_answer
    assert prior is not None

    system_prompt = BASE_SYSTEM_PROMPT + (
        "\nYou are updating a PRIOR ANSWER after a follow-up from the user. "
        "Return the full updated answer:\n"
        "- Keep prior sentences the follow-up does not affect, word for word.\n"
        "- Change or remove prior sentences the follow-up contradicts.\n"
        "- Add only what the follow-up asks for, in one to three sentences.\n"
        "- The evidence contains details nobody asked about. Leave them out.\n"
    )
    user_prompt = (
        f"PRIOR ANSWER:\n{prior.text}\n\n"
        f"FOLLOW-UP:\n{new_utterance_text}\n\n"
        f"EVIDENCE:\n{_format_evidence(evidence)}"
    )
    result, tokens = await _chat_with_citation_retry(system_prompt, user_prompt, evidence)

    uncertainty = " ".join(_uncited_notes(result.uncited_sentences)) or None

    version = AnswerVersion(
        session_id=session.session_id,
        version=len(session.answer_versions) + 1,
        text=result.cleaned_text,
        citations=result.citations,
        uncertainty=uncertainty,
        delta_from_previous=f"Refined for: {new_utterance_text}",
    )
    return version, tokens


async def reformat_presentation(
    session: SessionState, instruction_text: str
) -> tuple[AnswerVersion, int]:
    prior = session.latest_answer
    assert prior is not None

    system_prompt = (
        "You reformat an existing answer per the user's presentation "
        "request WITHOUT adding any new facts or citations beyond what is "
        "already present. Keep all [DOC_ID §Section] citation markers that "
        "remain applicable."
    )
    user_prompt = f"EXISTING ANSWER:\n{prior.text}\n\nREQUEST:\n{instruction_text}"
    raw_text, tokens = await chat_text(system_prompt, user_prompt)

    all_evidence = list(session.evidence_pool.values())
    result = verify(raw_text, all_evidence)

    version = AnswerVersion(
        session_id=session.session_id,
        version=len(session.answer_versions) + 1,
        text=result.cleaned_text,
        citations=result.citations or prior.citations,
        uncertainty=prior.uncertainty,
        delta_from_previous=f"Presentation-only reformat: {instruction_text}",
    )
    return version, tokens
