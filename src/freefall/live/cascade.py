"""Cascade Live backend: Live mode with the voice kept on this computer.

    mic PCM -> EnergyVAD -> speech-to-text on this computer (Parakeet, Canary, Whisper)
                                   │ transcript (+ the frame from when the user said "this")
    screen frames (newest kept) ───┤
                                   v
             OpenAI-compatible chat completions with Live's tools
             (a self-hosted planner: vLLM or SGLang, usually behind an SSH tunnel)
                                   │ tool_call events
                                   v
                  LiveAgent: act / find / check / say / draw / task

Native realtime backends (Gemini Live, OpenAI Realtime) stream the microphone
to their model. This one transcribes on this computer and sends only text and
screen frames, so it runs while "voice stays on this Mac" is on
(`audio_stays_local`). Any chat-completions server with function calling and
image input works; the planner is named by the spec (`cascade:<model>`) and
reached at `base_urls.cascade` (default http://127.0.0.1:8000/v1).

What it does like a realtime model:
- turn taking: an utterance ends after `hangover_ms` of quiet (at least
  500 ms: shorter cut off words in Freefall's end-of-speech replay);
- barge-in: speech while the planner is answering cancels that answer
  (`interrupted`); tool calls already running finish and report back;
- deixis: while the user talks, partial transcripts are taken every
  `partial_s`; the first time "this", "that", "here"... appears, the newest
  frame is kept and sent with the turn next to the current screen, so "click
  that one" refers to what was on screen when it was said, not after;
- the agent loop: when every tool call of a reply has answered, the newest
  screen goes back with the results and the planner continues, at most
  `max_steps` replies per utterance.

Older screenshots are replaced by a short note before each new one, so the
context holds one or two images however long the session runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from typing import Any, AsyncIterator, Sequence

import httpx

from ..audio.vad import EnergyVAD
from ..providers import _http
from ..providers.base import ProviderError
from ..redact import redact_provider_text
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16

RATE = 16_000
MIN_HANGOVER_MS = 500  # audio/vad.py: shorter cut off words said after a short pause
DEICTIC = re.compile(r"\b(this|that|these|those|here|there)\b", re.IGNORECASE)
OLD_IMAGE_NOTE = "[an earlier screenshot, removed to save context]"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def tool_schema(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
        for t in tools
    ]


def image_part(frame: Frame) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": frame.data_url()}}


class CascadeLiveBackend:
    vendor = "cascade"
    max_fps = 2.0  # frames are kept here, not billed per image: a fresh screen for each turn
    audio_rate = RATE
    prefers_crops = False  # the planner gets whole screens

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        stt,
        api_key: str | None = None,
        silence_ms: int = 300,
        partials: bool = True,
        partial_s: float = 0.6,
        max_steps: int = 8,
        max_tokens: int = 1024,
        history: int = 40,
        settle_s: float = 0.6,
        reasoning_effort: str = "",
    ):
        if not model:
            raise ProviderError("cascade needs a model: cascade:<model served at base_urls.cascade>")
        if not base_url:
            raise ProviderError("cascade needs base_urls.cascade (the planner's OpenAI-compatible URL)")
        self.model = model
        self.name = f"cascade:{model}"
        self.base_url = base_url.rstrip("/")
        self.stt = stt
        self._key = api_key
        self.hangover_ms = max(int(silence_ms), MIN_HANGOVER_MS)
        self.partials = partials
        self.partial_s = partial_s
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.history = history
        self.settle_s = settle_s
        self.reasoning_effort = reasoning_effort
        self.frames_sent = 0
        self.reconnects = 0
        self.turns = 0
        self._reset()

    def _reset(self) -> None:
        self.q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self.vad = EnergyVAD(rate=RATE, hangover_ms=self.hangover_ms)
        self.system = ""
        self.tools: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.frame: Frame | None = None
        self._frame_event = asyncio.Event()
        self.pointed: Frame | None = None  # the screen when the user said "this"
        self._deictic_seen = 0
        self._partial_text = ""
        self._partial_task: asyncio.Task | None = None
        self._partial_at = 0.0
        self._gen: asyncio.Task | None = None
        self._turn_tasks: set[asyncio.Task] = set()
        self._pending: dict[str, str] = {}  # call id -> tool name, waiting for a result
        self._late: dict[str, str] = {}  # answered after the user spoke again
        self._steps = 0
        self._lock = asyncio.Lock()
        self._closed = False

    # ---------------------------------------------------------------- lifecycle
    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._reset()
        self.system = system + (
            "\n\nYou do not hear audio: each user turn is a transcript of what the user said, with the screen "
            "at that moment. A transcript can mishear words; ask in a few words when it matters."
        )
        self.tools = tool_schema(tools)
        await self._probe()
        warm = getattr(self.stt, "warm", None)
        if callable(warm):
            await warm()

    async def _probe(self) -> None:
        """Fail at start, with a reason, when the planner server is not there."""
        try:
            resp = await self._client().get(f"{self.base_url}/models", headers=self._headers(), timeout=5.0)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"cascade planner at {httpx.URL(self.base_url).host}:{httpx.URL(self.base_url).port} is not "
                f"reachable ({type(exc).__name__}); is the server or the SSH tunnel up?"
            ) from None
        if resp.status_code >= 400:
            raise ProviderError(f"cascade planner answered HTTP {resp.status_code} on /models")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for t in [self._gen, self._partial_task, *self._turn_tasks]:
            if t is not None and not t.done():
                t.cancel()
        await self.q.put(LiveEvent("closed"))

    def _client(self) -> httpx.AsyncClient:
        return _http.client(self.base_url)

    def _headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._key}"} if self._key else {}

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self.q.get()
            yield ev
            if ev.kind == "closed":
                return

    # ------------------------------------------------------------------- input
    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._closed:
            return
        pcm = resample_pcm16(pcm, rate, RATE)
        want_partial = self.partials and time.monotonic() - self._partial_at >= self.partial_s
        for ev in self.vad.feed(pcm, emit_speech=want_partial):
            if ev.kind == "start":
                await self._speech_started()
            elif ev.kind == "speech" and want_partial:
                self._start_partial(ev.pcm)
            elif ev.kind == "end":
                await self.q.put(LiveEvent("activity", active=False))
                self._spawn(self._utterance(ev.pcm))

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if frame.meta.get("crop"):
            return False  # whole screens only (prefers_crops is False)
        self.frame = frame
        self.frames_sent += 1
        self._frame_event.set()
        return True

    async def send_text(self, text: str) -> None:
        """A note from Freefall (a delegated task ended): the planner reads it next turn."""
        await self._turn("note", text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        content = json.dumps(result, ensure_ascii=False)[:4000]
        async with self._lock:
            if call_id in self._late:
                # The user spoke again before this finished: report it as a note.
                self._late.pop(call_id)
                self.messages.append(
                    {"role": "user", "content": f"[Freefall] the earlier {name} call finished: {content}"}
                )
                return
            if call_id not in self._pending:
                return
            self._pending.pop(call_id)
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
            if self._pending:
                return
            turn = self.turns
        # Every call of the reply has answered: show the screen after them and continue,
        # unless the user has spoken since (their turn has the newer screen already).
        await self._wait_for_frame()
        await self._turn("after_tools", "", turn=turn)

    # ------------------------------------------------------------------ speech
    async def _speech_started(self) -> None:
        await self.q.put(LiveEvent("activity", active=True))
        self.pointed, self._deictic_seen, self._partial_text = None, 0, ""
        if self._gen is not None and not self._gen.done():
            self._gen.cancel()  # barge-in: the answer being written is dropped
            await self.q.put(LiveEvent("interrupted"))
            await self.q.put(LiveEvent("turn_complete"))

    def _start_partial(self, pcm: bytes) -> None:
        if self._partial_task is not None and not self._partial_task.done():
            return
        self._partial_at = time.monotonic()
        self._partial_task = asyncio.get_running_loop().create_task(self._partial(pcm))

    async def _partial(self, pcm: bytes) -> None:
        frame = self.frame  # the screen while these words were said
        try:
            text = (await self.stt.transcribe(pcm, RATE)).strip()
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        n = len(DEICTIC.findall(text))
        if n > self._deictic_seen and self.pointed is None and frame is not None:
            self.pointed = frame
        self._deictic_seen = max(self._deictic_seen, n)
        if text.startswith(self._partial_text) and len(text) > len(self._partial_text):
            # LiveAgent appends partials: send only the new words.
            delta = text[len(self._partial_text) :]
            self._partial_text = text
            await self.q.put(LiveEvent("transcript_in", text=delta))

    async def _utterance(self, pcm: bytes) -> None:
        if self._partial_task is not None and not self._partial_task.done():
            self._partial_task.cancel()
        try:
            text = (await self.stt.transcribe(pcm, RATE)).strip()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.q.put(LiveEvent("error", text=f"speech-to-text: {type(exc).__name__}: {exc}"[:200]))
            return
        if not text:
            return
        if self.pointed is None and DEICTIC.search(text) and self.frame is not None:
            self.pointed = self.frame
        await self.q.put(LiveEvent("transcript_in", text=text, final=True))
        await self._turn("user", text)

    # ------------------------------------------------------------------- turns
    def _spawn(self, coro) -> None:
        t = asyncio.get_running_loop().create_task(coro)
        self._turn_tasks.add(t)
        t.add_done_callback(self._turn_tasks.discard)

    async def _wait_for_frame(self) -> None:
        """Give the screen a moment to show what the tools did."""
        self._frame_event.clear()
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(self.settle_s):
                await self._frame_event.wait()

    def _screens(self) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        pointed, now = self.pointed, self.frame
        if pointed is not None and now is not None and pointed.seq != now.seq:
            parts += [
                {"type": "text", "text": "The screen when the user said this/that/here:"},
                image_part(pointed),
                {"type": "text", "text": "The screen now:"},
            ]
        if now is not None:
            parts.append(image_part(now))
        return parts

    def _drop_old_images(self) -> None:
        for m in self.messages:
            content = m.get("content")
            if isinstance(content, list) and any(p.get("type") == "image_url" for p in content):
                m["content"] = [
                    p if p.get("type") != "image_url" else {"type": "text", "text": OLD_IMAGE_NOTE} for p in content
                ]

    def _trim(self) -> None:
        """Keep the newest `history` messages, starting at a user message so a
        tool result never loses the call it answers."""
        if len(self.messages) <= self.history:
            return
        cut = len(self.messages) - self.history
        while cut < len(self.messages) and self.messages[cut]["role"] != "user":
            cut += 1
        self.messages = self.messages[cut:]

    async def _turn(self, kind: str, text: str, *, turn: int | None = None) -> None:
        async with self._lock:
            if turn is not None and turn != self.turns:
                return
            if kind in ("user", "note"):
                # Calls still running answer later as notes; the chat format
                # needs a result after every call before the next user message.
                for cid, name in self._pending.items():
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": '{"ok": null, "note": "still running; the result follows later"}',
                        }
                    )
                    self._late[cid] = name
                self._pending.clear()
            if kind == "user":
                self._steps = 0
                self.turns += 1
            elif self._pending:
                return
            self._steps += 1
            if self._steps > self.max_steps:
                await self.q.put(
                    LiveEvent("error", text=f"cascade: stopped after {self.max_steps} replies in one turn")
                )
                await self.q.put(LiveEvent("turn_complete"))
                return
            self._drop_old_images()
            if kind == "user":
                content = [{"type": "text", "text": text}, *self._screens()]
                self.pointed = None
            elif kind == "note":
                content = [{"type": "text", "text": text}]
            else:
                content = [{"type": "text", "text": "[Freefall] the screen after those tool calls:"}, *self._screens()]
            self.messages.append({"role": "user", "content": content})
            self._trim()
            if self._gen is not None and not self._gen.done():
                self._gen.cancel()
            self._gen = asyncio.get_running_loop().create_task(self._generate())

    def payload(self) -> dict[str, Any]:
        p: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system}, *self.messages],
            "tools": self.tools,
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort and self.reasoning_effort != "none":
            p["reasoning_effort"] = self.reasoning_effort
        else:
            # Qwen-family chat templates (Qwen3.x, Holo4) think by default; a
            # Live reply should not wait on hidden reasoning before each click.
            p["chat_template_kwargs"] = {"enable_thinking": False}
        return p

    async def _generate(self) -> None:
        text: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        try:
            async for ev in _http.sse_json(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                payload=self.payload(),
                base_url=self.base_url,
            ):
                if "error" in ev:
                    err = ev["error"]
                    msg = err.get("message", "") if isinstance(err, dict) else str(err)
                    raise ProviderError(f"cascade planner error: {redact_provider_text(msg)[:200]}")
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        text.append(delta["content"])
                        await self.q.put(LiveEvent("transcript_out", text=delta["content"]))
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(int(tc.get("index", len(calls))), {"id": "", "name": "", "args": ""})
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"]
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
                usage = ev.get("usage")
                if usage:
                    await self.q.put(
                        LiveEvent(
                            "usage",
                            usage=Usage(
                                in_text=int(usage.get("prompt_tokens") or 0),
                                out_text=int(usage.get("completion_tokens") or 0),
                            ),
                        )
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = str(exc) if isinstance(exc, ProviderError) else f"{type(exc).__name__}: {exc}"
            await self.q.put(LiveEvent("error", text=redact_provider_text(msg)[:200]))
            await self.q.put(LiveEvent("turn_complete"))
            return
        ordered = [calls[i] for i in sorted(calls)]
        for n, c in enumerate(ordered):
            c["id"] = c["id"] or f"call_{self.turns}_{self._steps}_{n}"
        message: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
        if ordered:
            message["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                for c in ordered
            ]
        async with self._lock:
            self.messages.append(message)
            for c in ordered:
                self._pending[c["id"]] = c["name"]
        for c in ordered:
            try:
                args = json.loads(c["args"] or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": c["args"]}
            except ValueError:
                args = {"_raw": c["args"]}
            await self.q.put(LiveEvent("tool_call", call_id=c["id"], name=c["name"], args=args))
        if not ordered:
            await self.q.put(LiveEvent("turn_complete"))


def audio_stays_local(model: str, config) -> bool:
    """The microphone never leaves this computer when speech-to-text runs here."""
    from ..safety.egress import stt_is_local

    return stt_is_local(config.stt, config)


def create(model: str, config, silence_ms: int = 300, **kw) -> CascadeLiveBackend:
    from ..audio.stt import make_stt
    from ..safety.egress import stt_is_local

    vendor = config.stt.split(":", 1)[0] if config.stt else "off"
    if vendor == "off" or not config.stt:
        raise ProviderError(
            'cascade Live needs speech-to-text: pick a speech model on this computer (stt = "parakeet:v3")'
        )
    local = stt_is_local(config.stt, config)
    return CascadeLiveBackend(
        model,
        base_url=config.base_url("cascade") or DEFAULT_BASE_URL,
        api_key=config.api_key("cascade"),
        stt=make_stt(config.stt, config),
        silence_ms=silence_ms,
        partials=local,  # a hosted STT would bill every partial
        reasoning_effort=getattr(config, "reasoning_effort", "") or "",
        **kw,
    )
