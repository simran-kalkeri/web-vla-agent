"""
Network helpers.

Certificate checks stay ON by default. Some campus and corporate networks
intercept HTTPS with their own certificate, which breaks Hugging Face
downloads; on those networks you can opt in to skipping verification with
``--insecure-ssl`` (training / evaluation) or ``VLA_INSECURE_SSL=1``.
Only do this on a network you trust.
"""
from __future__ import annotations

import os


def insecure_ssl_requested(flag: bool = False) -> bool:
    """True if the CLI flag or the VLA_INSECURE_SSL env var asks for it."""
    return flag or os.environ.get("VLA_INSECURE_SSL", "").strip().lower() in {"1", "true", "yes"}


def disable_ssl_verification() -> None:
    """Turn off HTTPS certificate verification for this process."""
    import ssl
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFICATION", "1")
    os.environ.setdefault("CURL_CA_BUNDLE", "")
    os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
    ssl._create_default_https_context = ssl._create_unverified_context
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except ImportError:
        pass
    warnings.warn(
        "HTTPS certificate verification is disabled (--insecure-ssl / VLA_INSECURE_SSL).",
        stacklevel=2,
    )
