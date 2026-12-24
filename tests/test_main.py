"""WebSocket and session lifecycle tests. The pipeline is mocked, so no
model server is needed."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.llm import ollama_client
from app.pipeline import pipeline
from app.schemas import ControllerDecision, TranscriptChunk
from app.session.session_store import SessionStore, session_store
from app.telemetry.logger import telemetry

CHUNK = {"session_id": "ws", "text": "What is the capacity?", "timestamp_s": 0.0}


def _decision(kind: str) -> ControllerDecision:
    return ControllerDecision(session_id="ws", timestamp_s=0.0, decision=kind, reason="test")


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def test_model_failure_is_reported_and_connection_survives(client):
    handler = AsyncMock(
        side_effect=[ollama_client.ModelError("too slow"), (_decision("wait"), None)]
    )
    with patch.object(pipeline, "handle_chunk", new=handler):
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json(CHUNK)
            assert ws.receive_json() == {"type": "error", "detail": "too slow"}
            ws.send_json(CHUNK)
            assert ws.receive_json()["type"] == "decision"


def test_bad_messages_are_reported_and_connection_survives(client):
    with patch.object(
        pipeline, "handle_chunk", new=AsyncMock(return_value=(_decision("wait"), None))
    ):
        with client.websocket_connect("/ws/stream") as ws:
            for bad in ("not json", "[1, 2]", '{"text": "no session"}'):
                ws.send_text(bad)
                assert ws.receive_json()["type"] == "error"
            ws.send_json(CHUNK)
            assert ws.receive_json()["type"] == "decision"


def test_silence_sends_one_end_of_speech_signal(client):
    seen = []

    async def handle(chunk):
        seen.append(chunk.text)
        return _decision("wait" if chunk.text else "decompose_retrieve"), None

    with (
        patch.object(main, "END_OF_SPEECH_S", 0.05),
        patch.object(pipeline, "handle_chunk", new=handle),
    ):
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json(CHUNK)
            assert ws.receive_json()["decision"]["decision"] == "wait"
            assert ws.receive_json()["decision"]["decision"] == "decompose_retrieve"
            ws.send_json(CHUNK)
            assert ws.receive_json()["decision"]["decision"] == "wait"
    assert seen[:3] == [CHUNK["text"], "", CHUNK["text"]]


def test_reading_an_unknown_session_does_not_create_it(client):
    assert client.get("/session/ghost/answers").json() == []
    assert session_store.get("ghost") is None


def test_expired_session_is_forgotten_everywhere():
    pipeline.controller.decide(
        TranscriptChunk(session_id="old", text="hello", timestamp_s=0.0), has_prior_answer=False
    )
    telemetry.log("old", "controller", "wait", 0.0)
    session_store.get_or_create("old").last_active_at = 0
    session_store.get_or_create("new")
    assert session_store.get("old") is None
    assert telemetry.events_for("old") == []
    assert "old" not in pipeline.controller._sessions


def test_expiry_callback_only_fires_for_expired_sessions():
    expired = []
    store = SessionStore(ttl_s=60, on_expire=[expired.append])
    store.get_or_create("a").last_active_at = 0
    store.get_or_create("b")
    assert expired == ["a"]


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.ReadTimeout("x"), "PRISM_LLM_TIMEOUT_S"),
        (httpx.ConnectError("x"), "Cannot reach Ollama"),
        (httpx.Response(404, json={"error": "model 'm' not found"}), "ollama pull m"),
    ],
)
async def test_model_errors_say_how_to_fix_them(response, expected):
    def respond(request):
        if isinstance(response, Exception):
            raise response
        return response

    fake = httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond))
    with patch.object(ollama_client, "_client", fake):
        with pytest.raises(ollama_client.ModelError, match=expected):
            await ollama_client.chat_text("s", "u", model="m")
