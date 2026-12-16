"""Supabase storage + email/password auth for Vela.

All functions raise on failure; app.py catches and shows a friendly message.
Needs [supabase] url, anon_key, service_key in .streamlit/secrets.toml.
The service key stays on the server (Streamlit never sends it to the browser).
Every query below filters by the signed-in user's email.
"""
from datetime import datetime, timezone

import streamlit as st


def _cfg():
    try:
        s = st.secrets["supabase"]
        return s["url"], s["anon_key"], s["service_key"]
    except Exception:
        return None


def configured():
    return _cfg() is not None


@st.cache_resource(show_spinner=False)
def _db():
    from supabase import create_client
    url, _, service_key = _cfg()
    return create_client(url, service_key)  # used ONLY for table queries, never for sign-in


def _auth_client():
    from supabase import create_client  # fresh client per call: a sign-in must not change _db()'s credentials
    url, anon_key, _ = _cfg()
    return create_client(url, anon_key)


def _friendly(exc):
    msg = str(getattr(exc, "message", "") or exc).lower()
    if "invalid login" in msg:
        return "Wrong email or password."
    if "not confirmed" in msg:
        return "Please confirm your email first. Check your inbox (and spam folder)."
    if "rate limit" in msg or "too many" in msg or "security purposes" in msg:
        return "Too many attempts. Please wait a minute and try again."
    if "password" in msg and ("weak" in msg or "least" in msg or "short" in msg):
        return "Choose a stronger password (at least 8 characters)."
    return "Something went wrong. Please try again."


# ---- auth ------------------------------------------------------------------
def sign_up(email, password):
    """Returns (status, message). Never signs the user in: they must confirm their email first."""
    try:
        _auth_client().auth.sign_up({"email": email, "password": password})
    except Exception as exc:
        return "error", _friendly(exc)
    # Same message whether or not the email already exists, so accounts cannot be probed.
    return "ok", "Almost done. If this email is new, we sent a confirmation link. Confirm it, then sign in."


def sign_in(email, password):
    """Returns (status, message). Refuses accounts whose email is not confirmed."""
    try:
        res = _auth_client().auth.sign_in_with_password({"email": email, "password": password})
    except Exception as exc:
        return "error", _friendly(exc)
    user = getattr(res, "user", None)
    if user is None or not getattr(user, "email_confirmed_at", None):
        return "error", "Please confirm your email first. Check your inbox (and spam folder)."
    return "ok", ""


# ---- data ------------------------------------------------------------------
def load_user(email):
    """Returns (profile dict or None, history list newest first)."""
    c = _db()
    rows = c.table("profiles").select("*").eq("email", email).limit(1).execute().data
    profile = None
    if rows:
        r = rows[0]
        profile = {"name": r.get("name") or "", "age": int(r["age"]) if r.get("age") is not None else None,
                   "city": r.get("city") or "",
                   "height": float(r["height"]) if r.get("height") is not None else None,
                   "weight": float(r["weight"]) if r.get("weight") is not None else None}
    res = (c.table("assessments").select("*").eq("email", email)
           .order("created_at", desc=True).limit(50).execute().data)
    history = [{"id": r["id"], "prediction": r["prediction"], "scores": r["scores"], "answers": r["answers"],
                "person": r.get("person") or {"name": "", "height": None, "weight": None},
                "date": r.get("date_label") or ""} for r in res]
    return profile, history


def save_profile(email, p):
    _db().table("profiles").upsert({"email": email, "name": p.get("name") or "", "age": p.get("age"),
                                    "city": p.get("city") or "", "height": p.get("height"),
                                    "weight": p.get("weight"), "updated_at": datetime.now(timezone.utc).isoformat()}).execute()


def save_result(email, r):
    row = {"email": email, "prediction": r["prediction"], "scores": r["scores"], "answers": r["answers"],
           "person": r["person"], "date_label": r["date"]}
    return _db().table("assessments").insert(row).execute().data[0]["id"]


def delete_result(email, result_id):
    _db().table("assessments").delete().eq("email", email).eq("id", result_id).execute()


def delete_all_results(email):
    _db().table("assessments").delete().eq("email", email).execute()