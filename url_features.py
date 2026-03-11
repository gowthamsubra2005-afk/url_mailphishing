"""
url_features.py
===============
Intelligent Phishing Detection and Alert System
-----------------------------------------------
Extracts 20+ interpretable threat indicators from URLs and text messages.
Used for:
  1. Human-readable breakdown in the UI
  2. ML feature vector (extract_feature_vector) for the FeatureUnion pipeline
"""

import re
import math
import numpy as np
from urllib.parse import urlparse

# ── Risk reference data ───────────────────────────────────────────────────────

SUSPICIOUS_TLDS = {
    '.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top',
    '.click', '.work', '.loan', '.win', '.stream', '.download',
    '.racing', '.review', '.trade', '.party', '.science',
}

SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'secure', 'account', 'update', 'confirm',
    'banking', 'signin', 'password', 'credential', 'suspended',
    'urgent', 'winner', 'prize', 'free', 'click', 'act now',
    'limited time', 'expire', 'validate', 'billing', 'recover',
    'unusual activity', 'reactivate', 'blocked', 'alert',
]

LEGITIMATE_DOMAINS = [
    'google.com', 'microsoft.com', 'amazon.com', 'apple.com',
    'paypal.com', 'facebook.com', 'twitter.com', 'linkedin.com',
    'github.com', 'netflix.com', 'spotify.com', 'outlook.com',
    'chase.com', 'bankofamerica.com', 'wellsfargo.com',
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_url(text: str) -> bool:
    """Return True if the input looks like a URL."""
    return bool(re.match(r'^(https?://|www\.)', text.strip(), re.IGNORECASE))


def calculate_entropy(text: str) -> float:
    """
    Shannon entropy of a string.
    High entropy in a domain (> 4.0) often indicates randomly generated hostnames
    used in phishing infrastructure.
    """
    if not text:
        return 0.0
    freq: dict = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    entropy = 0.0
    n = len(text)
    for count in freq.values():
        p = count / n
        entropy -= p * math.log2(p)
    return round(entropy, 2)


# ── Main extractor ────────────────────────────────────────────────────────────

def extract_features(text: str) -> dict:
    """
    Extract 20+ interpretable threat-indicator features from a URL or message.

    Returns
    -------
    dict with keys:
        is_url          : bool
        url_length      : int
        has_https       : bool
        has_http_only   : bool
        has_ip_address  : bool
        has_port        : bool
        dot_count       : int
        hyphen_count    : int
        at_symbol       : bool
        suspicious_tld  : bool
        tld_found       : str  (the suspicious TLD, or "")
        subdomain_count : int
        path_depth      : int
        special_chars   : int
        digit_ratio     : float
        entropy         : float
        keyword_count   : int
        keywords_found  : list[str]
        brand_impersonation : bool
        impersonated_brand  : str
        double_slash_trick  : bool
        hex_encoded     : bool
        query_length    : int
        risk_score_manual : int   (0–100, rule-based, for display only)
        risk_flags      : list[str]  (human-readable warning messages)
    """
    text = text.strip()
    t   = text.lower()
    out = {}

    # ── Is URL? ───────────────────────────────────────────────────────────────
    url_input = is_url(text)
    out["is_url"] = url_input

    # ── Parse URL structure ───────────────────────────────────────────────────
    try:
        parsed      = urlparse(text) if url_input else urlparse("")
        domain_full = parsed.netloc.lower()
        path        = parsed.path
        query       = parsed.query
    except Exception:
        domain_full, path, query = "", "", ""

    # ── Basic string features ─────────────────────────────────────────────────
    out["url_length"]     = len(text)
    out["has_https"]      = t.startswith("https://")
    out["has_http_only"]  = t.startswith("http://") and not t.startswith("https://")
    out["dot_count"]      = text.count(".")
    out["hyphen_count"]   = text.count("-")
    out["at_symbol"]      = "@" in text
    out["special_chars"]  = len(re.findall(r'[?=&%#@!;]', text))
    out["digit_ratio"]    = round(
        len(re.findall(r'\d', text)) / max(len(text), 1), 3
    )
    out["entropy"]        = calculate_entropy(domain_full if domain_full else text)

    # ── IP address in URL ─────────────────────────────────────────────────────
    ip_pattern = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
    out["has_ip_address"] = bool(re.search(ip_pattern, text))

    # ── Non-standard port ─────────────────────────────────────────────────────
    out["has_port"] = bool(
        re.search(r':\d{2,5}(?:/|$)', text)
        and not text.startswith("https://") and not text.startswith("http://")
        or re.search(r'\.(?:com|net|org|io):\d{2,5}', t)
    )

    # ── Double-slash trick (e.g. paypal.com//evil.tk) ────────────────────────
    scheme_end = text.find("//") + 2
    out["double_slash_trick"] = "//" in text[scheme_end:] if scheme_end > 1 else False

    # ── Hex / percent encoding obfuscation ───────────────────────────────────
    out["hex_encoded"] = bool(re.search(r'%[0-9a-fA-F]{2}', text))

    # ── Suspicious TLD ────────────────────────────────────────────────────────
    tld_found = ""
    for tld in SUSPICIOUS_TLDS:
        pattern = re.escape(tld) + r'(?:/|$|\?)'
        if re.search(pattern, t):
            tld_found = tld
            break
    out["suspicious_tld"] = bool(tld_found)
    out["tld_found"]      = tld_found

    # ── Subdomain depth ───────────────────────────────────────────────────────
    if domain_full:
        parts = [p for p in domain_full.split(".") if p]
        out["subdomain_count"] = max(0, len(parts) - 2)
    else:
        out["subdomain_count"] = 0

    # ── URL path depth ────────────────────────────────────────────────────────
    out["path_depth"]   = len([p for p in path.split("/") if p]) if path else 0
    out["query_length"] = len(query)

    # ── Suspicious keywords ───────────────────────────────────────────────────
    found_kw = [kw for kw in SUSPICIOUS_KEYWORDS if kw in t]
    out["keyword_count"]  = len(found_kw)
    out["keywords_found"] = found_kw

    # ── Brand impersonation ───────────────────────────────────────────────────
    imp_brand = ""
    for legit in LEGITIMATE_DOMAINS:
        brand = legit.split(".")[0]          # e.g. "paypal"
        if brand in t and not t.endswith(legit) and legit not in t.split("/")[0].split("@")[-1]:
            imp_brand = brand
            break
    out["brand_impersonation"] = bool(imp_brand)
    out["impersonated_brand"]  = imp_brand

    # ── Rule-based risk score (0–100) for display ─────────────────────────────
    rule_score = 0
    flags: list = []

    if out["has_ip_address"]:
        rule_score += 25
        flags.append("IP address used instead of domain name")
    if out["suspicious_tld"]:
        rule_score += 20
        flags.append(f"Suspicious free TLD detected: '{tld_found}'")
    if out["brand_impersonation"]:
        rule_score += 20
        flags.append(f"Brand impersonation: '{imp_brand}' in a non-official URL")
    if out["at_symbol"]:
        rule_score += 15
        flags.append("@ symbol in URL (browser ignores everything before @)")
    if out["keyword_count"] >= 2:
        rule_score += 15
        flags.append(f"Multiple urgency/phishing keywords: {found_kw[:3]}")
    elif out["keyword_count"] == 1:
        rule_score += 8
        flags.append(f"Phishing keyword detected: {found_kw[0]}")
    if out["hex_encoded"]:
        rule_score += 10
        flags.append("Hex/percent-encoded characters (obfuscation technique)")
    if out["double_slash_trick"]:
        rule_score += 10
        flags.append("Double-slash redirect trick detected")
    if out["has_port"]:
        rule_score += 8
        flags.append("Non-standard port number in URL")
    if out["hyphen_count"] > 3:
        rule_score += 5
        flags.append(f"Excessive hyphens in URL ({out['hyphen_count']})")
    if out["entropy"] > 4.5:
        rule_score += 5
        flags.append(f"High domain entropy ({out['entropy']}) — likely auto-generated")
    if out["url_length"] > 100:
        rule_score += 5
        flags.append(f"Unusually long URL ({out['url_length']} characters)")
    if out["subdomain_count"] > 2:
        rule_score += 5
        flags.append(f"Deep subdomain nesting ({out['subdomain_count']} levels)")
    if out["has_http_only"]:
        rule_score += 3
        flags.append("No HTTPS — connection is unencrypted")

    out["risk_score_manual"] = min(rule_score, 100)
    out["risk_flags"]        = flags

    return out


# ── ML Feature Vector (for FeatureUnion pipeline) ────────────────────────────

def extract_feature_vector(text: str) -> np.ndarray:
    """
    Convert extracted features into a normalized numeric vector for sklearn.
    Returns shape (17,) float64 array.
    Used by URLFeatureExtractor transformer in dataset_creator.py pipeline.
    """
    f = extract_features(text)
    return np.array([
        min(f["url_length"], 300) / 300.0,        # normalized URL length
        float(f["has_https"]),                     # HTTPS present
        float(f["has_http_only"]),                 # HTTP only (no TLS)
        float(f["has_ip_address"]),                # IP address in URL
        float(f["has_port"]),                      # non-standard port
        float(f["at_symbol"]),                     # @ in URL
        float(f["suspicious_tld"]),                # free/suspicious TLD
        float(f["brand_impersonation"]),           # brand name in wrong domain
        float(f["hex_encoded"]),                   # %XX obfuscation
        float(f["double_slash_trick"]),            # // redirect trick
        min(f["subdomain_count"], 5) / 5.0,        # subdomain depth
        min(f["dot_count"], 10) / 10.0,            # dot count
        min(f["hyphen_count"], 10) / 10.0,         # hyphen count
        f["digit_ratio"],                          # ratio of digits
        min(f["entropy"], 6.0) / 6.0,             # domain entropy
        min(f["keyword_count"], 5) / 5.0,          # phishing keyword count
        f["risk_score_manual"] / 100.0,            # rule-based risk (0-1)
    ], dtype=np.float64)
