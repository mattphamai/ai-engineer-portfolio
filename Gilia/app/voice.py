"""Governed voice mode ($0 stack) — STT + RAG refusal/citations + WAV TTS.

Voice is an interface over Gilia's governed RAG core, never a side channel
around it:
1. Audio input (`audio_wav_base64`) is transcribed through a pluggable STT
   adapter:
   - `groq`: Groq's free-tier Whisper API (`whisper-large-v3-turbo`) via plain
     `httpx` multipart upload — $0, no credit card, reusing `GROQ_API_KEY`.
   - `fake` (default when `GROQ_API_KEY` is absent): deterministic offline WAV
     inspector (`wave` stdlib) that validates real RIFF/WAV framing, measures
     sample rate and duration, and extracts an embedded `GILIA_TRANSCRIPT:`
     cue chunk (or uses a caller-provided transcript).
2. The transcript runs through the exact same `rag.ask` / domain-pack RAG
   pipeline — same `min_cosine` refusal gate, same `[n]` citation extraction.
3. `format_for_speech()` converts written markdown and `[1]` markers into
   clean spoken prose with natural verbal source attribution, while keeping
   both `written_answer` and structured `citations` in the JSON response.
4. Optional TTS (`synthesize_audio=True`) generates a valid 16-bit 16 kHz mono
   RIFF/WAV audio stream (`wave` stdlib) with zero external dependencies.
"""
from __future__ import annotations

import base64
import io
import math
import re
import struct
import wave
from dataclasses import dataclass
from typing import Protocol

import httpx

from app import rag
from app.audit import AuditLog, sha256_text
from app.config import Settings
from app.providers.base import ProviderError
from app.retrieval.search import HybridSearcher
from app.tracing import start_span

_GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
_TRANSCRIPT_TAG = b"GILIA_TRANSCRIPT:"


class VoiceInputError(ValueError):
    """Malformed audio bytes, invalid base64, or empty voice input."""


class SpeechToText(Protocol):
    name: str

    def transcribe(self, wav_bytes: bytes) -> tuple[str, dict]:
        ...


class TextToSpeech(Protocol):
    name: str

    def synthesize(self, text: str) -> tuple[bytes, dict]:
        ...


def encode_wav_with_cue(
    transcript_hint: str = "",
    *,
    sample_rate: int = 16000,
    duration_ms: int = 120,
    freq_hz: float = 440.0,
) -> bytes:
    """Build a valid 16-bit mono PCM WAV (with optional embedded cue trailer
    used by offline tests to round-trip audio -> STT -> RAG -> TTS)."""
    n_samples = max(1, int(sample_rate * duration_ms / 1000))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            sample = int(8000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    raw = buf.getvalue()
    if transcript_hint:
        raw += _TRANSCRIPT_TAG + transcript_hint.encode("utf-8")
    return raw


def inspect_wav(wav_bytes: bytes) -> dict:
    """Validate RIFF/WAV headers and return audio metadata."""
    if len(wav_bytes) < 44 or not wav_bytes.startswith(b"RIFF"):
        raise VoiceInputError("Audio payload is not a valid RIFF/WAV stream.")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
    except wave.Error as exc:
        raise VoiceInputError(f"Invalid WAV header: {exc}") from exc
    duration_ms = round((n_frames / max(sample_rate, 1)) * 1000)
    return {
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": sample_rate,
        "duration_ms": duration_ms,
    }


class OfflineWavSTT:
    """Deterministic $0 offline STT that validates WAV framing and reads cue text."""

    name = "offline-wav"

    def transcribe(self, wav_bytes: bytes) -> tuple[str, dict]:
        meta = inspect_wav(wav_bytes)
        idx = wav_bytes.find(_TRANSCRIPT_TAG)
        if idx == -1:
            raise VoiceInputError(
                "Offline STT received WAV audio without an embedded transcript "
                "cue; configure GROQ_API_KEY for live Whisper transcription or "
                "supply `transcript`."
            )
        text = wav_bytes[idx + len(_TRANSCRIPT_TAG):].decode(
            "utf-8", errors="replace"
        ).strip()
        if not text:
            raise VoiceInputError("Transcribed text is empty.")
        return text, meta


class GroqWhisperSTT:
    """Free-tier Groq Whisper transcription via plain httpx ($0, no SDK)."""

    name = "groq-whisper"

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def transcribe(self, wav_bytes: bytes) -> tuple[str, dict]:
        meta = inspect_wav(wav_bytes)
        if not self.api_key:
            raise ProviderError("GROQ_API_KEY is required for GroqWhisperSTT.")
        try:
            resp = httpx.post(
                _GROQ_STT_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                data={"model": self.model},
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Groq Whisper STT failed: {exc}") from exc
        text = (payload.get("text") or "").strip()
        if not text:
            raise VoiceInputError("Whisper returned an empty transcript.")
        return text, {**meta, "model": self.model}


class ToneSynthWavTTS:
    """Zero-dependency stdlib WAV synthesizer producing playable 16 kHz PCM."""

    name = "stdlib-wav"

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def synthesize(self, text: str) -> tuple[bytes, dict]:
        words = [w for w in re.findall(r"[A-Za-z0-9]+", text)]
        # Keep synthesized clip compact and fast (80ms..900ms) for API/tests
        duration_ms = min(900, max(80, len(words) * 28))
        n_samples = max(1, int(self.sample_rate * duration_ms / 1000))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            frames = bytearray()
            for i in range(n_samples):
                # Gentle word-cadence envelope so waveform reflects utterance
                word_idx = min(len(words) - 1, int(i * max(1, len(words)) / n_samples)) if words else 0
                pitch = 210.0 + ((len(words[word_idx]) % 5) * 22.0 if words else 0.0)
                env = math.sin(math.pi * min(1.0, (i % 450) / 450.0))
                val = int(5500 * env * math.sin(2.0 * math.pi * pitch * i / self.sample_rate))
                frames.extend(struct.pack("<h", val))
            wf.writeframes(bytes(frames))
        wav_out = buf.getvalue()
        return wav_out, {
            "sample_rate_hz": self.sample_rate,
            "channels": 1,
            "duration_ms": duration_ms,
            "bytes": len(wav_out),
        }


def get_stt(settings: Settings) -> SpeechToText:
    mode = getattr(settings, "voice_stt_provider", "auto").strip().lower()
    if mode == "groq" or (mode == "auto" and settings.groq_api_key):
        return GroqWhisperSTT(api_key=settings.groq_api_key)
    return OfflineWavSTT()


def _humanize_source(source: str) -> str:
    stem = re.sub(r"\.[a-z0-9]+$", "", source.strip(), flags=re.I)
    return stem.replace("-", " ").replace("_", " ").strip() or source


def format_for_speech(
    written_answer: str,
    citations: list[rag.Citation],
    *,
    refused: bool,
) -> str:
    """Strip raw `[n]` brackets and markdown into clean spoken attribution."""
    text = re.sub(r"\[\d+\]", "", written_answer)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if refused or not citations:
        return text
    seen: list[str] = []
    for c in citations:
        label = _humanize_source(c.source)
        if label not in seen:
            seen.append(label)
    cited_phrase = ", and ".join(seen[:3])
    return f"According to {cited_phrase}: {text}"


@dataclass
class VoiceTurnResult:
    transcript: str
    stt_provider: str
    written_answer: str
    spoken_answer: str
    refused: bool
    llm_provider: str | None
    latency_ms: int | None
    citations: list[rag.Citation]
    audio_wav_base64: str | None = None
    audio_meta: dict | None = None


class VoiceSession:
    """End-to-end governed voice turn: STT -> RAG -> speech format -> TTS."""

    def __init__(
        self,
        searcher: HybridSearcher,
        settings: Settings,
        *,
        audit_log: AuditLog | None = None,
        stt: SpeechToText | None = None,
        tts: TextToSpeech | None = None,
        system_prompt: str | None = None,
        min_cosine: float | None = None,
        agent_name: str = "voice",
    ) -> None:
        self.searcher = searcher
        self.settings = settings
        self.audit_log = audit_log or AuditLog.from_settings(settings)
        self.stt = stt or get_stt(settings)
        self.tts = tts or ToneSynthWavTTS()
        self.system_prompt = system_prompt
        self.min_cosine = min_cosine
        self.agent_name = agent_name

    def respond(
        self,
        *,
        transcript: str | None = None,
        audio_wav_base64: str | None = None,
        top_k: int = 5,
        synthesize_audio: bool = True,
        actor: str = "api",
    ) -> VoiceTurnResult:
        with start_span("voice.turn", {
            "has_transcript": bool(transcript and transcript.strip()),
            "has_audio": bool(audio_wav_base64),
            "synthesize_audio": synthesize_audio,
        }, settings=self.settings) as span:
            spoken_in = (transcript or "").strip()
            stt_used = "text-passthrough"
            if not spoken_in:
                if not audio_wav_base64:
                    raise VoiceInputError(
                        "Provide either `transcript` or `audio_wav_base64`."
                    )
                try:
                    wav_bytes = base64.b64decode(audio_wav_base64, validate=True)
                except Exception as exc:
                    raise VoiceInputError(
                        f"Invalid base64 audio payload: {exc}"
                    ) from exc
                with start_span("voice.stt", {
                    "provider": self.stt.name,
                    "bytes": len(wav_bytes),
                }, settings=self.settings) as stt_span:
                    spoken_in, stt_meta = self.stt.transcribe(wav_bytes)
                    stt_used = self.stt.name
                    stt_span.set_output(**stt_meta, chars=len(spoken_in))

            rag_resp = rag.ask(
                spoken_in,
                self.searcher,
                self.settings,
                top_k=top_k,
                system=self.system_prompt,
                min_cosine=self.min_cosine,
            )

            with start_span("voice.format", {"refused": rag_resp.refused},
                            settings=self.settings) as f_span:
                spoken_out = format_for_speech(
                    rag_resp.answer, rag_resp.citations, refused=rag_resp.refused
                )
                f_span.set_output(chars=len(spoken_out))

            wav_b64: str | None = None
            tts_meta: dict | None = None
            if synthesize_audio:
                with start_span("voice.tts", {"provider": self.tts.name},
                                settings=self.settings) as tts_span:
                    wav_out, tts_meta = self.tts.synthesize(spoken_out)
                    wav_b64 = base64.b64encode(wav_out).decode("ascii")
                    tts_span.set_output(**tts_meta)

            self.audit_log.record(
                agent=self.agent_name,
                event_type="agent_run",
                decision="refused" if rag_resp.refused else "answered",
                raw_input=spoken_in,
                actor=actor,
                approved=False,
                sources=sorted({c.source for c in rag_resp.citations}),
                details={
                    "stt_provider": stt_used,
                    "tts_provider": self.tts.name if synthesize_audio else None,
                    "spoken_sha256": sha256_text(spoken_out),
                },
            )
            span.set_output(
                stt_provider=stt_used,
                refused=rag_resp.refused,
                synthesized=synthesize_audio,
            )
            return VoiceTurnResult(
                transcript=spoken_in,
                stt_provider=stt_used,
                written_answer=rag_resp.answer,
                spoken_answer=spoken_out,
                refused=rag_resp.refused,
                llm_provider=rag_resp.provider,
                latency_ms=rag_resp.latency_ms,
                citations=rag_resp.citations,
                audio_wav_base64=wav_b64,
                audio_meta=tts_meta,
            )
