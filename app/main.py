"""FastAPI entrypoint — WebSocket streaming endpoint for the live RAG
pipeline, plus small REST helpers for session telemetry/answers.
"""

from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.llm.ollama_client import ModelError
from app.pipeline import pipeline
from app.schemas import TranscriptChunk
from app.session.session_store import session_store
from app.telemetry.logger import telemetry

# Longer than the controller's 1.2s mid-speech pause, so a breath between
# clauses doesn't cut a question in half.
END_OF_SPEECH_S = float(os.environ.get("PRISM_END_OF_SPEECH_S", "2.5"))

app = FastAPI(title="PRISM Streaming Live RAG Engine")


@app.on_event("startup")
async def _startup() -> None:
    pipeline.load()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "corpus_chunks": len(pipeline.dense.chunks)}


@app.get("/session/{session_id}/telemetry")
async def get_telemetry(session_id: str) -> list[dict]:
    return [e.model_dump(mode="json") for e in telemetry.events_for(session_id)]


@app.get("/session/{session_id}/answers")
async def get_answers(session_id: str) -> list[dict]:
    session = session_store.get(session_id)
    return [a.model_dump(mode="json") for a in session.answer_versions] if session else []


async def _answer_chunk(ws: WebSocket, chunk: TranscriptChunk) -> None:
    try:
        decision, output = await pipeline.handle_chunk(chunk)
    except ModelError as e:
        await ws.send_json({"type": "error", "detail": str(e)})
        return
    if not chunk.text.strip() and decision.decision == "wait":
        return  # silence with nothing left to answer
    await ws.send_json({"type": "decision", "decision": decision.model_dump(mode="json")})
    if output is not None:
        await ws.send_json({"type": "answer", "record": output.model_dump(mode="json")})


@app.websocket("/ws/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    # shortcut: silence is tracked for the latest session on this socket only,
    # track per session if one socket ever carries several speakers.
    last_chunk: TranscriptChunk | None = None
    receiving: asyncio.Task | None = None
    try:
        while True:
            receiving = asyncio.create_task(ws.receive_text())
            if last_chunk is not None:
                done, _ = await asyncio.wait({receiving}, timeout=END_OF_SPEECH_S)
                if not done:
                    await _answer_chunk(ws, last_chunk.model_copy(update={"text": ""}))
            raw = await receiving
            try:
                last_chunk = TranscriptChunk.model_validate_json(raw)
            except ValidationError as e:
                await ws.send_json({"type": "error", "detail": str(e)})
                continue
            await _answer_chunk(ws, last_chunk)
    except WebSocketDisconnect:
        pass
    finally:
        if receiving is not None:
            receiving.cancel()
