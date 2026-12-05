"""AWS Bedrock via its Converse REST API (Piece 6).

Same provider contract as gemini/groq/ollama, so the factory's
fallback chain treats the cloud exactly like every other engine.
Requests are signed with AWS Signature Version 4 implemented here in
pure stdlib (hashlib/hmac) — no boto3 dependency added to the app.
Credentials are ordinary AWS keys (or temporary session credentials,
e.g. fetched from an EC2 instance role — see docs/deploy-aws.md).

Default model is Amazon Nova Lite: inexpensive, broadly available,
and covered by the Converse API's single request/response shape.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from urllib.parse import quote, urlparse

import httpx

from app.providers.base import LLMProvider, ProviderError

_SERVICE = "bedrock"


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sigv4_headers(*, method: str, url: str, body: bytes, access_key: str,
                  secret_key: str, session_token: str = "",
                  region: str, service: str = _SERVICE,
                  now: datetime | None = None) -> dict[str, str]:
    """Sign one request; return the headers to add (Authorization etc.).

    Implements the documented SigV4 algorithm: canonical request ->
    string to sign -> derived signing key -> signature.
    """
    now = now or datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    parsed = urlparse(url)

    headers: dict[str, str] = {
        "host": parsed.netloc,
        "x-amz-date": amz_date,
    }
    if session_token:
        headers["x-amz-security-token"] = session_token

    signed_names = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    payload_hash = hashlib.sha256(body).hexdigest()
    canonical_request = "\n".join([
        method.upper(),
        parsed.path or "/",
        parsed.query,
        canonical_headers,
        signed_names,
        payload_hash,
    ])

    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])
    k_date = _hmac(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, service)
    k_signing = _hmac(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"),
                         hashlib.sha256).hexdigest()

    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_names}, Signature={signature}"
    )
    return headers


class BedrockProvider(LLMProvider):
    name = "bedrock"

    def __init__(self, access_key: str, secret_key: str,
                 region: str = "us-east-1",
                 model: str = "amazon.nova-lite-v1:0",
                 session_token: str = "", timeout: float = 120.0) -> None:
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.model = model
        self.session_token = session_token
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.access_key and self.secret_key and self.region)

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.require_configured()
        url = (f"https://bedrock-runtime.{self.region}.amazonaws.com"
               f"/model/{quote(self.model, safe='')}/converse")
        payload: dict = {
            "messages": [{"role": "user",
                          "content": [{"text": prompt}]}],
            "inferenceConfig": {"temperature": 0.2},
        }
        if system:
            payload["system"] = [{"text": system}]
        body = json.dumps(payload).encode("utf-8")
        headers = sigv4_headers(
            method="POST", url=url, body=body,
            access_key=self.access_key, secret_key=self.secret_key,
            session_token=self.session_token, region=self.region,
        )
        headers["Content-Type"] = "application/json"
        try:
            resp = httpx.post(url, headers=headers, content=body,
                              timeout=self.timeout)
            resp.raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            raise ProviderError(f"Bedrock request failed: {exc}") from exc
        data = resp.json()
        try:
            parts = data["output"]["message"]["content"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, TypeError) as exc:
            raise ProviderError(
                f"Unexpected Bedrock response shape: {data!r}") from exc
        usage = data.get("usage") or {}
        self.last_usage = {
            "prompt_tokens": usage.get("inputTokens"),
            "completion_tokens": usage.get("outputTokens"),
            "estimated": False,
        }
        return text
