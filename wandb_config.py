"""Resolve W&B mode from environment or existing local credentials (never hardcoded)."""
from __future__ import annotations

import netrc
import os
from urllib.parse import urlparse


def get_wandb_mode() -> str:
    """Return 'online' when credentials exist, otherwise 'offline'.

    Explicit WANDB_MODE always wins. Credentials can come from WANDB_API_KEY,
    a WANDB_IDENTITY_TOKEN_FILE, or a local ~/.netrc entry for the configured
    W&B base URL.
    """
    explicit = os.getenv("WANDB_MODE")
    if explicit:
        return explicit
    if os.getenv("WANDB_API_KEY") or os.getenv("WANDB_IDENTITY_TOKEN_FILE"):
        return "online"
    try:
        import wandb

        base = wandb.setup().settings.base_url or "https://api.wandb.ai"
        host = urlparse(base).hostname
        auth = netrc.netrc()
        entry = auth.hosts.get(host)
        if entry and (entry[0] or entry[2]):
            return "online"
    except Exception:
        pass
    return "offline"
