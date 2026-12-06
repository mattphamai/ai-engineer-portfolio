"""Domain packs: hospital, banking, and music running on the same governed core."""
import pytest


def test_packs_catalog_lists_all_four_domains(client):
    resp = client.get("/packs")
    assert resp.status_code == 200
    by_name = {p["name"]: p for p in resp.json()["packs"]}
    assert {"support", "hospital", "banking", "music"} <= set(by_name)
    assert by_name["hospital"]["documents"] == 4
    assert by_name["banking"]["documents"] == 4
    assert by_name["music"]["documents"] == 4


@pytest.mark.parametrize(
    ("pack_name", "question", "expected_source", "fact_substring"),
    [
        (
            "hospital",
            "How quickly must HIPAA medical records release requests be fulfilled?",
            "medical-records-hipaa.md",
            "30",
        ),
        (
            "banking",
            "What is my Regulation E liability if my debit card is stolen and reported within 2 business days?",
            "card-disputes-reg-e.md",
            "$50",
        ),
        (
            "music",
            "What sample rate, bit depth, and LUFS loudness are required for stem delivery?",
            "audio-stem-delivery-specs.md",
            "48 kHz",
        ),
    ],
)
def test_each_pack_answers_from_its_own_approved_docs_with_citations(
    client, pack_name, question, expected_source, fact_substring
):
    resp = client.post(f"/packs/{pack_name}/ask", json={"question": question})
    assert resp.status_code == 200
    body = resp.json()
    assert body["pack"] == pack_name
    assert body["refused"] is False
    assert body["citations"]
    assert any(c["source"] == expected_source for c in body["citations"])
    assert fact_substring in body["answer"]


def test_packs_isolate_corpora_and_refuse_cross_domain_or_medical_diagnosis(
    client,
):
    # Asking hospital pack about Fedwire cutoff -> no hospital evidence -> refuses
    cross = client.post("/packs/hospital/ask", json={
        "question": "What is the Fedwire domestic wire cutoff time?"
    })
    assert cross.status_code == 200
    assert cross.json()["refused"] is True

    # Asking hospital pack to diagnose chest pain -> no clinical diagnosis doc -> refuses
    diag = client.post("/packs/hospital/ask", json={
        "question": "What antibiotic dosage cures bacterial pneumonia?"
    })
    assert diag.status_code == 200
    assert diag.json()["refused"] is True

    # Unknown pack -> 404
    missing = client.post("/packs/aviation/ask", json={"question": "flaps"})
    assert missing.status_code == 404


def test_pack_ticket_enforces_approval_gate_cross_pack_tool_scope_and_audit(
    client,
):
    # 1. Without approval: drafts cited response, takes zero action
    draft_only = client.post("/packs/banking/tickets", json={
        "title": "Unauthorized debit card charge of $420",
        "body": "I still have my card in my wallet, noticed on statement today.",
        "approve": False,
        "actor": "fraud-analyst-1",
    })
    assert draft_only.status_code == 200
    d_body = draft_only.json()
    assert d_body["category"] == "reg_e_dispute"
    assert d_body["status"] == "awaiting_approval"
    assert d_body["action"] is None
    assert "card-disputes-reg-e.md" in d_body["sources"]

    # 2. With approval: invokes banking.open_dispute_case in dry-run
    approved = client.post("/packs/banking/tickets", json={
        "title": "Unauthorized debit card charge of $420",
        "body": "Card not lost, reported within 60 days of statement.",
        "approve": True,
        "actor": "fraud-supervisor",
    })
    assert approved.status_code == 200
    a_body = approved.json()
    assert a_body["status"] == "acted"
    assert a_body["action"]["dry_run"] is True
    assert a_body["action"]["action"]["type"] == "banking.open_dispute_case"

    # 3. Cross-pack tool escalation attempt (banking trying to call hospital pager) -> 403
    forbidden = client.post("/packs/banking/tickets", json={
        "title": "Unauthorized debit card charge",
        "body": "Reported immediately.",
        "approve": True,
        "requested_tool": "hospital.page_care_coordinator",
    })
    assert forbidden.status_code == 403
    assert "hospital.page_care_coordinator" in forbidden.json()["detail"]

    # 4. Music pack clearance workflow + full audit chain check
    music_ok = client.post("/packs/music/tickets", json={
        "title": "Sync quote needed for episodic streaming placement",
        "body": "Track is one-stop in catalog, need 5-year SVOD term.",
        "approve": True,
        "actor": "sync-desk",
    })
    assert music_ok.status_code == 200
    assert music_ok.json()["status"] == "acted"
    assert (music_ok.json()["action"]["action"]["type"]
            == "music.create_clearance_request")

    audit_verify = client.get("/audit/verify").json()
    assert audit_verify["valid"] is True
    denied = client.get("/audit", params={"event_type": "tool_denied"}).json()
    assert len(denied["entries"]) == 1
    assert denied["entries"][0]["agent"] == "pack:banking"
