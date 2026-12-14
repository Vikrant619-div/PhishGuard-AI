from ipaddress import ip_address
from urllib.parse import urlsplit

import pandas as pd
import tldextract

URL_INDICATOR_COLUMNS = (
    "url_length",
    "uses_https",
    "has_ip_address",
    "has_subdomain",
)
URL_MODEL_COLUMNS = ("url", *URL_INDICATOR_COLUMNS)

_DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


def build_url_features(url: str) -> pd.DataFrame:
    """Build the exact raw-text and indicator columns expected by train.py."""
    parsed = urlsplit(url if "://" in url else f"//{url}")
    host = (parsed.hostname or "").lower().rstrip(".")

    try:
        ip_address(host)
        has_ip_address = 1
    except ValueError:
        has_ip_address = 0

    extracted = _DOMAIN_EXTRACTOR(host) if host and not has_ip_address else None
    features = {
        "url": url,
        "url_length": len(url),
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_ip_address": has_ip_address,
        "has_subdomain": int(bool(extracted and extracted.subdomain)),
    }
    return pd.DataFrame([features], columns=URL_MODEL_COLUMNS)
