"""Voice mode: WAV STT + governed RAG refusal/citations + spoken citation
formatter + playable 16 kHz RIFF/WAV TTS synthesis."""
import base64

import app.voice as voice_module
from app.voice import GroqWhisperSTT, encode_wav_with_cue, inspect_wav


def test_voice_roundtrip_audio_to_cited_spoken_answer_and_wav(client):
    wav_in = encode_wav_with_cue("How do I reset my password?")
    resp = client.post("/voice/ask", json={
        "audio_wav_base64": base64.b64encode(wav_in).decode("ascii"),
        "synthesize_audio": True,
        "actor": "voice-kiosk",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "How do I reset my password?"
    assert body["stt_provider"] == "offline-wav"
    assert body["refused"] is False
    assert body["citations"][0]["source"] == "password-reset.md"
    # Spoken text names the document naturally and strips raw [1] brackets
    assert body["spoken_answer"].startswith("According to password reset:")
    assert "[1]" not in body["spoken_answer"]

    # Output audio is a real, valid 16 kHz mono RIFF/WAV stream
    wav_out = base64.b64decode(body["audio_wav_base64"])
    meta = inspect_wav(wav_out)
    assert meta["sample_rate_hz"] == 16000
    assert meta["channels"] == 1
    assert meta["duration_ms"] >= 80


def test_voice_enforces_evidence_refusal_and_supports_packs(client):
    # Unknown topic -> refuses in voice mode just like written /ask
    refused = client.post("/voice/ask", json={
        "transcript": "What is the airspeed velocity of an unladen swallow?",
        "synthesize_audio": False,
    })
    assert refused.status_code == 200
    r_body = refused.json()
    assert r_body["refused"] is True
    assert r_body["citations"] == []
    assert r_body["audio_wav_base64"] is None

    # Hospital pack over voice
    hosp = client.post("/voice/ask", json={
        "pack": "hospital",
        "transcript": "What are the general inpatient visiting hours?",
        "synthesize_audio": False,
    })
    assert hosp.status_code == 200
    h_body = hosp.json()
    assert h_body["refused"] is False
    assert "visitation-and-infection-control.md" in {
        c["source"] for c in h_body["citations"]
    }
    assert h_body["spoken_answer"].startswith(
        "According to visitation and infection control"
    )


def test_voice_rejects_malformed_audio_and_missing_input(client):
    empty = client.post("/voice/ask", json={})
    assert empty.status_code == 422

    not_wav = client.post("/voice/ask", json={
        "audio_wav_base64": base64.b64encode(b"not-a-riff-file").decode("ascii"),
    })
    assert not_wav.status_code == 422
    assert "RIFF/WAV" in not_wav.json()["detail"]


def test_groq_whisper_stt_adapter_with_mocked_http(monkeypatch):
    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"text": "How long do refunds take?"}

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured.update(url=url, headers=headers, data=data, files=files)
        return _Resp()

    monkeypatch.setattr(voice_module.httpx, "post", fake_post)
    stt = GroqWhisperSTT(api_key="gsk-free-test")
    wav_in = encode_wav_with_cue()  # pure PCM WAV with no embedded cue
    text, meta = stt.transcribe(wav_in)
    assert text == "How long do refunds take?"
    assert meta["model"] == "whisper-large-v3-turbo"
    assert captured["headers"]["Authorization"] == "Bearer gsk-free-test"
