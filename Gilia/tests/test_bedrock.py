"""Piece 6: the Bedrock provider and its hand-rolled SigV4 signing.

The signature test is a known-answer test: the expected signature was
cross-verified byte-for-byte against botocore (AWS's own SDK signer)
on identical inputs, so the stdlib signer is proven against the
reference implementation without adding boto3 as a dependency.
"""
import json
from datetime import datetime, timezone

import app.providers.bedrock as bedrock_module
from app.providers.base import ProviderError
from app.providers.bedrock import BedrockProvider, sigv4_headers

FIXED_NOW = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
BODY = json.dumps(
    {"messages": [{"role": "user", "content": [{"text": "hi"}]}],
     "inferenceConfig": {"temperature": 0.2}}
).encode()
URL = ("https://bedrock-runtime.us-east-1.amazonaws.com"
       "/model/amazon.nova-lite-v1%3A0/converse")


def test_sigv4_matches_botocore_known_answer():
    headers = sigv4_headers(
        method="POST", url=URL, body=BODY,
        access_key="AKIDEXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        region="us-east-1", now=FIXED_NOW,
    )
    assert headers["Authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIDEXAMPLE/20261128/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host;x-amz-date, "
        "Signature=441757366a6961fc47d31626d087eb731b4574073d4d44da0ae083957c0f386c"
    )
    assert headers["x-amz-date"] == "20261128T120000Z"


def test_sigv4_session_token_is_signed():
    headers = sigv4_headers(
        method="POST", url=URL, body=BODY, access_key="AK",
        secret_key="SK", session_token="TOKEN", region="us-east-1",
        now=FIXED_NOW,
    )
    assert "x-amz-security-token" in headers["Authorization"]
    assert headers["x-amz-security-token"] == "TOKEN"


def test_bedrock_configured_requires_keys():
    assert BedrockProvider("AK", "SK").is_configured() is True
    assert BedrockProvider("", "SK").is_configured() is False
    assert BedrockProvider("AK", "").is_configured() is False


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_bedrock_generate_parses_converse_response(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, content=None, timeout=None):
        captured.update(url=url, headers=headers, content=content)
        return _FakeResponse({
            "output": {"message": {"role": "assistant", "content": [
                {"text": "Reset it from Settings > Security."}]}},
            "stopReason": "end_turn",
        })

    monkeypatch.setattr(bedrock_module.httpx, "post", fake_post)
    provider = BedrockProvider("AK", "SK", region="us-west-2")
    out = provider.generate("How do I reset my password?",
                            system="Answer from the docs only.")
    assert out == "Reset it from Settings > Security."
    assert "bedrock-runtime.us-west-2.amazonaws.com" in captured["url"]
    assert captured["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256")
    sent = json.loads(captured["content"])
    assert sent["messages"][0]["content"][0]["text"] == \
        "How do I reset my password?"
    assert sent["system"][0]["text"] == "Answer from the docs only."


def test_bedrock_bad_response_shape_raises_provider_error(monkeypatch):
    monkeypatch.setattr(
        bedrock_module.httpx, "post",
        lambda *a, **k: _FakeResponse({"unexpected": True}))
    provider = BedrockProvider("AK", "SK")
    try:
        provider.generate("hi")
    except ProviderError:
        return
    raise AssertionError("expected ProviderError on a bad response shape")
