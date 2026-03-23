"""
Fyers OAuth authentication handler.

Flow:
  1. Call generate_login_url() → open URL in browser
  2. After login, Fyers redirects to your redirect_uri with ?auth_code=...
  3. Call login(auth_code) to exchange the code for an access token
  4. Token is saved to .env and in-memory for subsequent API calls

On subsequent runs, the saved token is reused (valid for the trading day).
"""

from __future__ import annotations

import os
import re
import webbrowser
from pathlib import Path

from config.logging_config import get_logger
from config.settings import (
    FYERS_CLIENT_ID,
    FYERS_SECRET_KEY,
    FYERS_REDIRECT_URI,
    FYERS_ACCESS_TOKEN,
    BASE_DIR,
)

logger = get_logger(__name__)

_ENV_FILE = BASE_DIR / ".env"
_cached_fyers = None   # module-level singleton


def _require_credentials() -> None:
    if not FYERS_CLIENT_ID or FYERS_CLIENT_ID == "your_client_id_here":
        raise ValueError(
            "FYERS_CLIENT_ID not set in .env. "
            "Get your credentials from https://myapi.fyers.in/dashboard/"
        )
    if not FYERS_SECRET_KEY or FYERS_SECRET_KEY == "your_secret_key_here":
        raise ValueError("FYERS_SECRET_KEY not set in .env.")


def _get_session():
    """Return a fresh SessionModel for generating auth URL / token."""
    try:
        from fyers_apiv3 import fyersModel
    except ImportError:
        raise ImportError("fyers-apiv3 not installed. Run: pip install fyers-apiv3")

    _require_credentials()
    return fyersModel.SessionModel(
        client_id=FYERS_CLIENT_ID,
        secret_key=FYERS_SECRET_KEY,
        redirect_uri=FYERS_REDIRECT_URI,
        response_type="code",
        grant_type="authorization_code",
    )


def generate_login_url(open_browser: bool = True) -> str:
    """
    Generate and return the Fyers OAuth login URL.
    Optionally opens it in the default browser.
    """
    session = _get_session()
    url = session.generate_authcode()
    logger.info("Fyers login URL generated")
    if open_browser:
        webbrowser.open(url)
        logger.info("Opened login URL in browser")
    return url


def login(auth_code: str) -> str:
    """
    Exchange an auth_code for an access token.
    Saves the token to .env for persistence across runs.

    Returns the access token string.
    """
    session = _get_session()
    session.set_token(auth_code)
    response = session.generate_token()

    if response.get("s") != "ok" or "access_token" not in response:
        raise RuntimeError(f"Token generation failed: {response}")

    access_token = response["access_token"]
    _save_token_to_env(access_token)
    logger.info("Fyers access token obtained and saved")
    return access_token


def _save_token_to_env(token: str) -> None:
    """Persist the access token in the .env file."""
    env_text = _ENV_FILE.read_text(encoding="utf-8") if _ENV_FILE.exists() else ""

    if "FYERS_ACCESS_TOKEN=" in env_text:
        env_text = re.sub(r"FYERS_ACCESS_TOKEN=.*", f"FYERS_ACCESS_TOKEN={token}", env_text)
    else:
        env_text += f"\nFYERS_ACCESS_TOKEN={token}\n"

    _ENV_FILE.write_text(env_text, encoding="utf-8")

    # Also update the in-process environment so subsequent calls work immediately
    os.environ["FYERS_ACCESS_TOKEN"] = token


def get_fyers_client(force_new: bool = False):
    """
    Return an initialised FyersModel client.

    Uses the cached token from .env if available.
    Raises RuntimeError if not authenticated yet.

    Args:
        force_new: bypass module-level cache and create a fresh client
    """
    global _cached_fyers

    if _cached_fyers is not None and not force_new:
        return _cached_fyers

    try:
        from fyers_apiv3 import fyersModel
    except ImportError:
        raise ImportError("fyers-apiv3 not installed. Run: pip install fyers-apiv3")

    _require_credentials()

    # Re-read token from env in case it was just saved
    from dotenv import load_dotenv
    load_dotenv(override=True)
    token = os.getenv("FYERS_ACCESS_TOKEN", "")

    if not token:
        raise RuntimeError(
            "Not authenticated with Fyers.\n"
            "Run: python -m cli.main fyers login\n"
            "to start the OAuth flow."
        )

    fyers = fyersModel.FyersModel(
        client_id=FYERS_CLIENT_ID,
        token=token,
        is_async=False,
        log_path="",
    )

    _cached_fyers = fyers
    logger.info("Fyers client initialised for %s", FYERS_CLIENT_ID)
    return fyers


def clear_cache() -> None:
    """Force the next get_fyers_client() call to create a fresh connection."""
    global _cached_fyers
    _cached_fyers = None
