"""Media pack + timecoded .vtt / .srt / .json ingestion."""
from app.ingestion.loaders import captions_to_text, media_manifest_to_text


def test_vtt_and_srt_loader_preserves_timecodes_and_strips_speaker_tags():
    srt = (
        "1\n"
        "00:00:05,000 --> 00:00:12,500\n"
        "<i>Host:</i> Welcome to the broadcast.\n\n"
        "2\n"
        "00:01:02,000 --> 00:01:10,000\n"
        "Clearance check complete.\n"
    )
    parsed = captions_to_text(srt)
    assert "(00:00:05-00:00:12) Host: Welcome to the broadcast." in parsed
    assert "(00:01:02-00:01:10) Clearance check complete." in parsed
    assert "<i>" not in parsed


def test_json_cue_sheet_loader_renders_segments_and_rights():
    raw = """{
      "asset_id": "CLIP-9",
      "title": "Trailer Cue Sheet",
      "rights_window": "2026-2028",
      "segments": [
        {"timecode": "00:00:15-00:00:30", "clip_id": "B-12", "status": "Cleared"}
      ]
    }"""
    title, text = media_manifest_to_text(raw, "fallback")
    assert title == "Trailer Cue Sheet"
    assert "Asset ID: CLIP-9." in text
    assert "(00:00:15-00:00:30)" in text
    assert "B-12" in text


def test_media_pack_answers_from_vtt_json_and_md_with_timecode_citations(
    client,
):
    packs = {p["name"]: p for p in client.get("/packs").json()["packs"]}
    assert "media" in packs
    assert packs["media"]["documents"] == 4

    # 1. Question answered from WebVTT timecoded transcript (.vtt)
    vtt_q = client.post("/packs/media/ask", json={
        "question": "Until what date are Episode 104 press screeners under embargo in the briefing?"
    })
    assert vtt_q.status_code == 200
    v_body = vtt_q.json()
    assert v_body["refused"] is False
    assert any(
        c["source"] == "townhall-keynote-captions.vtt"
        for c in v_body["citations"]
    )
    assert "November 15" in v_body["answer"]
    assert "(00:00:10-00:00:26)" in v_body["answer"]

    # 2. Question answered from JSON cue-sheet manifest (.json)
    json_q = client.post("/packs/media/ask", json={
        "question": "Which substitute B-roll clip is required for ARC-882 in the European Union delivery?"
    })
    assert json_q.status_code == 200
    j_body = json_q.json()
    assert j_body["refused"] is False
    assert any(
        c["source"] == "episode-104-cuesheet.json"
        for c in j_body["citations"]
    )
    assert "ALT-882B" in j_body["answer"]

    # 3. Governed media clearance workflow + cross-pack tool scoping
    ticket = client.post("/packs/media/tickets", json={
        "title": "EU master delivery check for clip ARC-882 on DOC-104-FINAL",
        "body": "Confirm EU feed restriction on Episode 104 cue sheet.",
        "approve": True,
        "actor": "standards-desk",
    })
    assert ticket.status_code == 200
    t_body = ticket.json()
    assert t_body["status"] == "acted"
    assert (t_body["action"]["action"]["type"]
            == "media.publish_clearance_memo")

    # Cross-pack write blocked in code
    denied = client.post("/packs/media/tickets", json={
        "title": "EU master delivery check for clip ARC-882",
        "approve": True,
        "requested_tool": "banking.open_dispute_case",
    })
    assert denied.status_code == 403
