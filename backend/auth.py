"""
auth.py
-------
Lightweight HMAC-SHA256 JWT-compatible token authentication for Admin endpoints.
Uses Python standard library only (zero external crypto failures).
"""

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Dict, Optional

from fastapi import Depends, HTTPException, Header

_SECRET_KEY = os.environ.get("DCM_JWT_SECRET", "deepcareermatch-aditya-2027-secret").encode("utf-8")
ADMIN_USERNAME = os.environ.get("DCM_ADMIN_USER", "admin")
ADMIN_PASSWORD = os.environ.get("DCM_ADMIN_PASS", "aditya@2027")
TOKEN_TTL_SECONDS = 60 * 60 * 8  # 8 hours


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + pad).encode("ascii"))


def create_access_token(subject: str, role: str = "admin") -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload_dict = {
        "sub": subject,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload = _b64url_encode(json.dumps(payload_dict).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_SECRET_KEY, signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> Dict:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid token format")
    header, payload, sig_b64 = parts
    signing_input = f"{header}.{payload}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(_SECRET_KEY, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise ValueError("Invalid token signature")
    data = json.loads(_b64url_decode(payload).decode("utf-8"))
    if int(data.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return data


def require_admin(authorization: Optional[str] = Header(default=None)) -> Dict:
    """FastAPI dependency validating Bearer JWT for admin endpoints."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer admin token")
    token = authorization.split(" ", 1)[1].strip()
    try:
        claims = verify_access_token(token)
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Unauthorized: {exc}")
    if claims.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return claims
