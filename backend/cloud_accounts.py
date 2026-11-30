"""Supabase account validation and report access through the caller's RLS policy."""
from contextvars import ContextVar
import base64
import json
import os
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import HTTPException
import requests

SESSION = ContextVar("supabase_session", default=None)


def on_vercel():
    return os.getenv("VERCEL") == "1"


def settings():
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
    if not url and not key and os.getenv("VERITAS_REQUIRE_SUPABASE") != "1":
        return None
    role = ""
    if key.count(".") == 2:
        try:
            encoded = key.split(".")[1]
            role = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))).get("role")
        except (ValueError, AttributeError):
            pass
    parsed = urlsplit(url)
    if (not key or not parsed.hostname or parsed.username or parsed.password
            or parsed.path or parsed.query or parsed.fragment
            or (parsed.scheme != "https" and not
                (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"}))
            or not (key.startswith("sb_publishable_") or role == "anon")):
        raise HTTPException(503, "Supabase requires a project URL and a publishable key.")
    return url, key


def request(method, path, token, *, params=None, payload=None, prefer=None):
    url, key = settings()
    headers = {"apikey": key, "Authorization": f"Bearer {token}"}
    if prefer:
        headers["Prefer"] = prefer
    try:
        response = requests.request(method, url + path, headers=headers, params=params,
                                    json=payload, timeout=(4, 12), allow_redirects=False)
        if response.status_code == 401 or (path == "/auth/v1/user" and response.status_code == 403):
            raise HTTPException(401, "Your session expired. Sign in again.")
        if not response.ok or response.is_redirect:
            raise HTTPException(503, "Account storage is unavailable. Try again shortly.")
        return response.json() if response.content else None
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(503, "Could not reach account storage. Try again shortly.") from exc


def authenticate(authorization):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Sign in to run or open an analysis.")
    user = request("GET", "/auth/v1/user", token)
    try:
        user_id = str(UUID(user["id"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(401, "Sign in again to continue.") from exc
    return user_id, token


def reports(method, *, params=None, payload=None, prefer=None):
    _, token = SESSION.get()
    return request(method, "/rest/v1/veritas_reports", token, params=params,
                   payload=payload, prefer=prefer)

def read_upload(object_name, limit):
    import re
    session = SESSION.get()
    if not session:
        raise HTTPException(401, "Sign in to read a private upload.")
    owner, token = session
    if not re.fullmatch(re.escape(owner) + r"/[a-f0-9-]{36}\.[a-z0-9]{1,5}", object_name):
        raise HTTPException(400, "Invalid private upload path.")
    url, key = settings()
    headers = {"Authorization": "Bearer " + token, "apikey": key}
    try:
        with requests.get(url + "/storage/v1/object/authenticated/claimven-inputs/" + object_name,
                          headers=headers, stream=True, allow_redirects=False, timeout=(5, 30)) as response:
            if response.status_code != 200:
                raise HTTPException(400, "Private upload could not be opened.")
            data = bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > limit:
                    raise HTTPException(413, "Upload exceeds 20 MB.")
            return bytes(data)
    except requests.RequestException as exc:
        raise HTTPException(503, "Upload storage is temporarily unavailable.") from exc
