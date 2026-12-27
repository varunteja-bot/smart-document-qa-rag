"""Browser-refresh persistent authentication using signed token cookies.

Stores ONLY the HMAC-SHA256 signed, time-limited `itsdangerous` token in a
browser cookie (`docu_ai_token`). Raw passwords and user objects are never
written to cookies.
"""

from __future__ import annotations

import json

import streamlit as st
import streamlit.components.v1 as components

AUTH_COOKIE_NAME = "docu_ai_token"


def read_persisted_token() -> str | None:
    """Read the signed auth token from incoming browser cookies if present."""
    try:
        cookies = getattr(st, "context", None)
        if cookies is None:
            return None
        cookie_map = getattr(cookies, "cookies", None) or {}
        raw = cookie_map.get(AUTH_COOKIE_NAME)
        if raw and str(raw).strip():
            return str(raw).strip()
    except Exception:
        return None
    return None


def render_cookie_sync(op: tuple[str, str] | None, max_age_seconds: int) -> None:
    """Execute a pending cookie set/clear operation in the parent browser window."""
    if not op:
        return
    action, token = op
    safe_name = json.dumps(AUTH_COOKIE_NAME)
    if action == "set" and token:
        safe_val = json.dumps(token)
        js = f"""
        <script>
        (function() {{
            try {{
                var doc = window.parent ? window.parent.document : document;
                var proto = (window.parent ? window.parent.location.protocol : window.location.protocol);
                var sec = proto === 'https:' ? '; Secure' : '';
                doc.cookie = {safe_name} + '=' + encodeURIComponent({safe_val})
                    + '; path=/; max-age={int(max_age_seconds)}; SameSite=Lax' + sec;
            }} catch (e) {{}}
        }})();
        </script>
        """
        components.html(js, height=0, width=0)
    elif action == "clear":
        js = f"""
        <script>
        (function() {{
            try {{
                var doc = window.parent ? window.parent.document : document;
                var proto = (window.parent ? window.parent.location.protocol : window.location.protocol);
                var sec = proto === 'https:' ? '; Secure' : '';
                doc.cookie = {safe_name} + '=; path=/; max-age=0; SameSite=Lax' + sec;
            }} catch (e) {{}}
        }})();
        </script>
        """
        components.html(js, height=0, width=0)
