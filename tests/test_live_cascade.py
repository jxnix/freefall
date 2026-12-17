"""Cascade Live backend: speech-to-text here, a self-hosted planner over chat
completions, Live's tools. Offline: a fake STT, httpx.MockTransport, synthetic
audio and frames."""

import asyncio
import json
import math
import struct

import httpx
import pytest

from freefall.audio.stt import FakeSTT
from freefall.config import Config
from freefall.live import LIVE_VENDORS, TOOLS, audio_stays_local
from freefall.live.cascade import OLD_IMAGE_NOTE, CascadeLiveBackend
from freefall.providers import _http
from freefall.providers.base import ProviderError
from freefall.safety import egress
from freefall.types import Frame

RATE = 16_000


def tone(seconds: float, amp: int = 8000) -> bytes:
    n = int(seconds * RATE)
    return b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * 220 * i / RATE))) for i in range(n))


def quiet(seconds: float) -> bytes:
    return bytes(int(seconds * RATE) * 2)


def chunks(pcm: bytes, ms: int = 20):
    step = RATE * ms // 1000 * 2
    for i in range(0, len(pcm), step):
        yield pcm[i : i + step]


def frame(seq: int) -> Frame:
    return Frame(f"jpeg{seq}".encode(), 1280, 800, float(seq), seq=seq)


def sse(*events) -> bytes:
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"


def tool_call_reply(name: str, args: dict, call_id: str = "call_a") -> bytes:
    return sse(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id, "function": {"name": name}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(args)}}]}}]},
        {"choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 30}},
    )


def text_reply(text: str) -> bytes:
    return sse({"choices": [{"delta": {"content": text}}]})


class Planner:
    """A mock chat-completions server: replies in order, records requests."""

    def __init__(self, *replies: bytes, delay: float = 0.0):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.delay = delay

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "holo"}]})
        self.requests.append(json.loads(request.content))
        if self.delay:
            await asyncio.sleep(self.delay)
        body = self.replies.pop(0) if self.replies else text_reply("ok")
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


@pytest.fixture
def planner(monkeypatch):
    holder = {}

    def install(p: Planner):
        c = httpx.AsyncClient(transport=httpx.MockTransport(p.handle))
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        holder["p"] = p
        return p

    return install


def backend(text: str = "click that button", **kw) -> CascadeLiveBackend:
    kw.setdefault("partial_s", 0.0)
    kw.setdefault("settle_s", 0.05)
    return CascadeLiveBackend("holo", base_url="http://127.0.0.1:8000/v1", stt=FakeSTT(text), **kw)


async def until(b: CascadeLiveBackend, kind: str, timeout: float = 3.0, seen=None):
    seen = seen if seen is not None else []
    while True:
        ev = await asyncio.wait_for(b.q.get(), timeout)
        seen.append(ev)
        if ev.kind == kind:
            return ev, seen


async def say(b: CascadeLiveBackend, speech: float = 1.0, frames_during=None) -> None:
    for i, c in enumerate(chunks(tone(speech))):
        if frames_during and i in frames_during:
            await b.send_frame(frames_during[i])
        await b.send_audio(c, RATE)
        await asyncio.sleep(0)
    for c in chunks(quiet(0.7)):
        await b.send_audio(c, RATE)


def test_an_utterance_becomes_a_tool_call_and_the_loop_continues_with_the_new_screen(planner):
    p = planner(Planner(tool_call_reply("act", {"lines": ['click @"Send button"']}), text_reply("Sent.")))

    async def run():
        b = backend()
        await b.connect("You are Freefall.", TOOLS)
        await b.send_frame(frame(1))
        await say(b)
        call, seen = await until(b, "tool_call")
        assert call.name == "act" and call.args == {"lines": ['click @"Send button"']}
        kinds = [e.kind for e in seen]
        assert kinds[0] == "activity" and seen[0].active
        finals = [e for e in seen if e.kind == "transcript_in" and e.final]
        assert finals and finals[-1].text == "click that button"
        # The tool ran; the screen changed; the planner continues.
        await b.send_frame(frame(2))
        await b.send_tool_result(call.call_id, "act", {"ok": True})
        await until(b, "turn_complete")
        await b.close()
        return b

    b = asyncio.run(run())
    first, second = p.requests
    assert first["model"] == "holo" and first["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in first["tools"]] == [t.name for t in TOOLS]
    assert first["messages"][0]["role"] == "system" and "transcript" in first["messages"][0]["content"]
    user = first["messages"][-1]
    assert user["content"][0] == {"type": "text", "text": "click that button"}
    assert user["content"][-1]["image_url"]["url"] == frame(1).data_url()
    # Second request: the call, its result, and only the newest screen as an image.
    roles = [m["role"] for m in second["messages"]]
    assert roles[-3:] == ["assistant", "tool", "user"]
    assert second["messages"][-3]["tool_calls"][0]["function"]["name"] == "act"
    assert json.loads(second["messages"][-2]["content"]) == {"ok": True}
    images = [
        p
        for m in second["messages"]
        if isinstance(m["content"], list)
        for p in m["content"]
        if p.get("type") == "image_url"
    ]
    assert [i["image_url"]["url"] for i in images] == [frame(2).data_url()]
    assert any(
        p == {"type": "text", "text": OLD_IMAGE_NOTE}
        for m in second["messages"]
        if isinstance(m["content"], list)
        for p in m["content"]
    )
    assert b.turns == 1


def test_this_and_that_send_the_screen_from_when_they_were_said(planner):
    p = planner(Planner(text_reply("ok")))

    async def run():
        b = backend("open that one")
        await b.connect("sys", TOOLS)
        await b.send_frame(frame(1))
        # "that" is heard while frame 1 is up; the screen changes before the end.
        await say(b, speech=1.2, frames_during={45: frame(2)})
        await until(b, "turn_complete")
        await b.close()

    asyncio.run(run())
    content = p.requests[0]["messages"][-1]["content"]
    urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
    assert urls == [frame(1).data_url(), frame(2).data_url()]
    assert any("said this/that/here" in c.get("text", "") for c in content)


def test_speech_while_the_planner_answers_interrupts_it(planner):
    planner(Planner(text_reply("a long answer"), text_reply("ok"), delay=1.0))

    async def run():
        b = backend("stop")
        await b.connect("sys", TOOLS)
        await say(b)
        await until(b, "transcript_in")
        await asyncio.sleep(0.1)  # the planner request is in flight
        for c in chunks(tone(0.3)):
            await b.send_audio(c, RATE)
        ev, seen = await until(b, "interrupted")
        await b.close()
        return seen

    seen = asyncio.run(run())
    assert any(e.kind == "activity" and e.active for e in seen)


def test_thinking_is_off_unless_a_reasoning_effort_is_set():
    assert backend().payload()["chat_template_kwargs"] == {"enable_thinking": False}
    p = backend(reasoning_effort="low").payload()
    assert p["reasoning_effort"] == "low" and "chat_template_kwargs" not in p


def test_a_call_still_running_when_the_user_speaks_again_reports_later_as_a_note(planner):
    p = planner(
        Planner(tool_call_reply("act", {"lines": ["press enter"]}, "call_x"), text_reply("ok"), text_reply("ok"))
    )

    async def run():
        b = backend("press enter")
        await b.connect("sys", TOOLS)
        await say(b)
        call, _ = await until(b, "tool_call")
        await say(b)  # the user speaks again before the result
        await until(b, "turn_complete")
        await b.send_tool_result(call.call_id, "act", {"ok": True})
        await b.close()
        return b

    b = asyncio.run(run())
    second = p.requests[1]["messages"]
    tool = next(m for m in second if m["role"] == "tool")
    assert tool["tool_call_id"] == "call_x" and "still running" in tool["content"]
    assert b.messages[-1]["role"] == "user" and "earlier act call finished" in b.messages[-1]["content"]


def test_planner_errors_reach_the_session_and_end_the_turn(planner):
    async def broken(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(500, text="CUDA out of memory")

    async def run():
        p = Planner()
        p.handle = broken
        planner(p)
        b = backend("hello")
        await b.connect("sys", TOOLS)
        await say(b)
        err, _ = await until(b, "error")
        await until(b, "turn_complete")
        await b.close()
        return err

    err = asyncio.run(run())
    assert "500" in err.text


def test_connect_fails_with_a_reason_when_the_planner_is_unreachable(monkeypatch):
    def down(request):
        raise httpx.ConnectError("refused")

    c = httpx.AsyncClient(transport=httpx.MockTransport(down))
    monkeypatch.setattr(_http, "client", lambda base_url="": c)

    async def run():
        with pytest.raises(ProviderError, match="SSH tunnel"):
            await backend().connect("sys", TOOLS)

    asyncio.run(run())


def test_cascade_is_registered_and_local_only_on_loopback():
    assert LIVE_VENDORS["cascade"] == "cascade"
    assert egress.is_local("live provider", "cascade:holo", Config())
    remote = Config(base_urls={"cascade": "https://gpu.example.net/v1"})
    assert not egress.is_local("live provider", "cascade:holo", remote)


@pytest.mark.parametrize(
    ("stt", "local"),
    [("whisper-local", True), ("parakeet:v3", True), ("openai:gpt-4o-mini-transcribe", False)],
)
def test_audio_stays_local_follows_where_speech_to_text_runs(stt, local):
    assert audio_stays_local("cascade:holo", Config(stt=stt)) is local
    assert audio_stays_local("gemini-live:gemini-4-live", Config(stt=stt)) is False
    assert audio_stays_local("fake:fixture", Config(stt=stt)) is True


def test_create_needs_speech_to_text():
    from freefall.live.cascade import create

    with pytest.raises(ProviderError, match="speech-to-text"):
        create("holo", Config(stt="off"))
    b = create("holo", Config(stt="whisper-local"), silence_ms=300)
    assert b.name == "cascade:holo" and b.hangover_ms == 500 and b.partials


def test_live_runs_with_cascade_while_voice_stays_on_the_mac(monkeypatch):
    from freefall.server.session import Session

    async def probe(self):
        return None

    monkeypatch.setattr(CascadeLiveBackend, "_probe", probe)

    class WS:
        sent = []

        async def send(self, msg):
            self.sent.append(json.loads(msg))

    async def run():
        cfg = Config(stt="whisper-local", live_provider="cascade:holo", decider="local", grounder="")
        s = Session(cfg, ws=WS())
        await s.live_start()
        assert s.live is not None and s.live.backend.name == "cascade:holo"
        await s.live_stop()
        # A realtime backend is still refused with the same setting.
        s2 = Session(Config(stt="whisper-local", live_provider="gemini-live:gemini-4-live"), ws=WS())
        with pytest.raises(ValueError, match="voice stays on this Mac"):
            await s2.live_start()

    asyncio.run(run())
    on = [e for e in WS.sent if e["type"] == "live.state" and e["data"].get("on")]
    assert on and on[0]["data"]["provider"] == "cascade:holo"
