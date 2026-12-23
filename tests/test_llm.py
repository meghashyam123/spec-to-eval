from types import SimpleNamespace

import httpx2
import openai
import pytest

import llm


def busy(status):
    kind = openai.RateLimitError if status == 429 else openai.InternalServerError
    return kind("busy", response=httpx2.Response(status, request=httpx2.Request("POST", "http://x")), body=None)


def client_with(monkeypatch, outcomes):
    """A free client whose service gives these outcomes in order."""
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    client = llm.FreeClient("key", lambda: None)

    def create(**request):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=outcome))]
        )

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, waits


def test_busy_service_is_tried_again_and_every_request_is_counted(monkeypatch):
    client, waits = client_with(monkeypatch, [busy(503), busy(429), "Hello"])
    assert client.ask("light", "s", "p") == "Hello"
    assert client.requests == 3 and waits == [5, 20]


def test_gives_up_with_a_clear_message(monkeypatch):
    client, _ = client_with(monkeypatch, [busy(503)] * 3)
    with pytest.raises(llm.LiveError, match="busy or has reached its limit"):
        client.ask("light", "s", "p")
    assert client.requests == 3
