"""
dataset_creator.py  (v2 — Improved)
====================================
Intelligent Phishing Detection and Alert System
------------------------------------------------
Generates a diverse 10 000-sample synthetic dataset and trains a
hybrid ML pipeline:

  TF-IDF char n-grams  ┐
                        ├─► FeatureUnion ─► RandomForestClassifier
  URL Feature Vector   ┘

Changes from v1:
  • 10 000 samples (was 6 000)
  • Diverse phishing patterns: IP-based, typosquatting, URL shorteners,
    hex-obfuscated, redirect chains, lookalike chars, malformed URLs
  • Diverse legitimate patterns: major brands, deep paths, query params
  • FeatureUnion merges TF-IDF text features with 17 explicit URL features
  • GradientBoostingClassifier replaces RandomForest for better generalisation
  • Train/test split with stratification and cross-validation reporting
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline          import Pipeline
from sklearn.pipeline          import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble          import GradientBoostingClassifier
from sklearn.base              import BaseEstimator, TransformerMixin
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.metrics           import classification_report, accuracy_score

from url_features import extract_feature_vector

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Output paths ──────────────────────────────────────────────────────────────
MODEL_PATH   = "phishing_model.joblib"
DATASET_PATH = "synthetic_dataset.csv"


# =============================================================================
# SKLEARN CUSTOM TRANSFORMER — wraps extract_feature_vector for FeatureUnion
# =============================================================================

class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that converts a list of text strings into
    a 2-D numpy array of 17 URL/content features using url_features.py.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.vstack([extract_feature_vector(str(text)) for text in X])


# =============================================================================
# HELPERS
# =============================================================================

def _rand_ip():
    return ".".join(str(random.randint(1, 254)) for _ in range(4))

def _rand_token(length=16):
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(random.choices(chars, k=length))

def _rand_subdomain():
    prefixes = ["secure", "account", "login", "verify", "alert",
                "update", "support", "billing", "auth", "user"]
    return random.choice(prefixes) + str(random.randint(10, 99))

def _rand_path(depth=2):
    segs = ["account", "login", "verify", "confirm", "update",
            "secure", "auth", "session", "token", "step"]
    return "/" + "/".join(random.choices(segs, k=depth))

def _hex_encode(s: str) -> str:
    """Percent-encode each character of s."""
    return "".join(f"%{ord(c):02x}" for c in s)


# =============================================================================
# LEGIT SAMPLE GENERATORS
# =============================================================================

LEGIT_DOMAINS = [
    "google.com", "microsoft.com", "amazon.com", "apple.com",
    "paypal.com", "linkedin.com", "github.com", "stackoverflow.com",
    "wikipedia.org", "reddit.com", "twitter.com", "facebook.com",
    "netflix.com", "spotify.com", "adobe.com", "salesforce.com",
    "dropbox.com", "slack.com", "zoom.us", "shopify.com",
    "stripe.com", "twilio.com", "heroku.com", "cloudflare.com",
    "medium.com", "notion.so", "figma.com", "vercel.com",
]

LEGIT_URL_TEMPLATES = [
    "https://www.{domain}/",
    "https://{domain}/login",
    "https://{domain}/account/settings",
    "https://mail.{domain}/inbox",
    "https://shop.{domain}/products",
    "https://{domain}/blog/{slug}",
    "https://support.{domain}/help",
    "https://docs.{domain}/api/v2",
    "https://{domain}/about-us",
    "https://news.{domain}/latest",
    "https://api.{domain}/v1/users?page=2",
    "https://{domain}/search?q=python+tutorial",
    "https://cdn.{domain}/assets/main.js",
    "https://app.{domain}/dashboard",
    "https://{domain}/pricing?plan=pro",
    "https://status.{domain}/",
    "https://help.{domain}/articles/12345",
    "https://{domain}/oauth/authorize?client_id=abc",
]

LEGIT_SLUGS = [
    "deep-learning-guide", "best-practices-2024", "product-review",
    "how-to-start", "enterprise-solutions", "security-update",
    "getting-started", "troubleshooting-guide", "release-notes",
]

LEGIT_MSG_TEMPLATES = [
    "Hi {name}, your order #{order} has been shipped and will arrive by {date}.",
    "Dear {name}, please find attached the invoice for this month's subscription.",
    "Your password was successfully changed on {date}. If this wasn't you, contact support.",
    "Meeting reminder: Sprint retrospective scheduled for {date} at 10 AM.",
    "Thanks for contacting us. A support agent will reply within 24 hours.",
    "Your account statement for {month} is now available. Log in to view.",
    "The document '{doc}' has been shared with you by {name}.",
    "Your subscription renews on {date}. No action needed.",
    "Hi, just following up on the proposal we sent last week.",
    "Your two-factor authentication code is {otp}. Valid for 5 minutes.",
    "We have processed your refund of ${amount}. It will appear in 3-5 days.",
    "Team update: The deployment to production was successful.",
    "Your trial has been activated. Enjoy 30 days of free access.",
    "Welcome to the team, {name}! Here is your onboarding checklist.",
    "Reminder: your annual review is scheduled for {date}.",
]

NAMES    = ["John", "Sarah", "Michael", "Emma", "David", "Lisa", "Priya", "Omar"]
DATES    = ["March 5", "March 10", "April 1", "Feb 28", "Jan 15", "April 20"]
MONTHS   = ["February", "March", "January", "April"]
DOCS     = ["Q1_Report.pdf", "Budget_2024.xlsx", "Design_Spec.docx", "Contract.pdf"]
AMOUNTS  = [19.99, 49.99, 99.00, 250.00, 14.99]
OTPS     = [str(random.randint(100000, 999999)) for _ in range(20)]

def generate_legit_url():
    t = random.choice(LEGIT_URL_TEMPLATES)
    return t.format(
        domain=random.choice(LEGIT_DOMAINS),
        slug=random.choice(LEGIT_SLUGS),
    )

def generate_legit_message():
    t = random.choice(LEGIT_MSG_TEMPLATES)
    return t.format(
        name=random.choice(NAMES),
        order=random.randint(10000, 99999),
        date=random.choice(DATES),
        month=random.choice(MONTHS),
        doc=random.choice(DOCS),
        amount=random.choice(AMOUNTS),
        otp=random.choice(OTPS),
    )


# =============================================================================
# PHISHING SAMPLE GENERATORS  (much more diverse than v1)
# =============================================================================

PHISHING_BRANDS = [
    "paypal", "amazon", "apple", "microsoft", "netflix",
    "google", "facebook", "bankofamerica", "chase", "wellsfargo",
    "instagram", "twitter", "linkedin", "ebay", "dhl",
    "fedex", "ups", "irs", "amex", "citibank",
]

PHISHING_FAKE_DOMS = [
    "secure-services", "account-verify", "login-portal",
    "user-auth", "safe-check", "webmail-secure", "auth-center",
    "account-manager", "billing-update", "id-verify",
    "security-check", "credential-reset",
]

PHISHING_TLDS = [
    "tk", "ml", "ga", "cf", "gq", "xyz", "top",
    "click", "work", "loan", "win", "stream",
]

PHISHING_MSG_TEMPLATES = [
    "URGENT: Your {brand} account has been suspended! Click here immediately: {url}",
    "Dear customer, suspicious activity detected. Confirm identity NOW: {url}",
    "Congratulations! You've won a ${prize} gift card. Claim here: {url}",
    "Your {brand} password expires in 24 hours. Update now: {url}",
    "ALERT: Unauthorized login on your {brand} account. Secure it: {url}",
    "IRS Tax Refund Notice: You are eligible for ${prize}. Collect here: {url}",
    "Your PayPal account is limited. Verify your information: {url}",
    "FINAL NOTICE: Your {brand} account closes unless you act now: {url}",
    "Pending package delivery. Confirm your address: {url}",
    "Security breach! Your {brand} credentials may be compromised. Reset: {url}",
    "Click to claim your free iPhone 15: {url}",
    "Your bank account has been frozen. Log in to restore access: {url}",
    "Update your billing information to avoid service interruption: {url}",
    "You've been selected for our exclusive reward! Register: {url}",
    "WARNING: Your computer has a virus. Download removal tool: {url}",
    "Dear {brand} user, your account will be deleted in 48 hours. Verify: {url}",
    "We noticed you haven't confirmed your email. Click to keep access: {url}",
    "Your {brand} order has a problem. Click to resolve: {url}",
]

PRIZES = [500, 1000, 2500, 5000, 250, 100]


def generate_phishing_url_ip():
    """IP-address based phishing URL."""
    port = random.choice(["", ":8080", ":8443", ":9000", ":4444"])
    path = _rand_path(random.randint(1, 3))
    brand = random.choice(PHISHING_BRANDS)
    return f"http://{_rand_ip()}{port}{path}/{brand}/login.html?token={_rand_token()}"


def generate_phishing_url_fake_domain():
    """Fake domain with suspicious TLD."""
    brand = random.choice(PHISHING_BRANDS)
    fake  = random.choice(PHISHING_FAKE_DOMS)
    tld   = random.choice(PHISHING_TLDS)
    sub   = _rand_subdomain()
    return f"http://{sub}.{brand}-{fake}.{tld}{_rand_path()}?id={_rand_token(8)}"


def generate_phishing_url_typosquat():
    """Typosquatted domain (e.g. paypa1.com, arnazon.com)."""
    brand = random.choice(PHISHING_BRANDS)
    tld   = random.choice(PHISHING_TLDS)
    # Common typo tricks
    trick = random.choice([
        brand[:-1] + "1",              # paypa1
        brand + brand[-1],             # paypalll
        brand.replace("a", "@"),       # p@ypal (rare but real)
        brand + "-secure",             # paypal-secure
        "www-" + brand,                # www-paypal
        brand[:3] + "x" + brand[3:],   # payxpal
    ])
    return f"https://{trick}.{tld}{_rand_path()}?session={_rand_token()}"


def generate_phishing_url_hex():
    """Hex-encoded obfuscated URL."""
    brand = random.choice(PHISHING_BRANDS)
    encoded_brand = _hex_encode(brand)
    tld = random.choice(PHISHING_TLDS)
    return f"http://login-{encoded_brand}.{tld}/verify?t={_rand_token(8)}"


def generate_phishing_url_redirect():
    """Redirect-chain URL (legit site used to mask destination)."""
    legitimate = random.choice(["google.com", "bit.ly", "t.co", "tinyurl.com"])
    fake_dest  = f"http://{_rand_subdomain()}.{random.choice(PHISHING_FAKE_DOMS)}.{random.choice(PHISHING_TLDS)}"
    return f"https://{legitimate}/url?q={fake_dest}&sa=D"


def generate_phishing_url_at():
    """@ symbol trick."""
    brand  = random.choice(PHISHING_BRANDS)
    evil   = f"{_rand_subdomain()}.{random.choice(PHISHING_TLDS)}"
    return f"http://{brand}.com@{evil}{_rand_path()}"


def generate_phishing_url_port():
    """Non-standard port phishing."""
    brand = random.choice(PHISHING_BRANDS)
    port  = random.choice([8080, 8443, 9001, 4444, 1337])
    return f"http://{_rand_ip()}:{port}/{brand}/account/verify"


def generate_phishing_url_shortener():
    """Disguised with URL shortener patterns."""
    code = _rand_token(6)
    shorteners = ["bit.ly", "tinyurl.com", "ow.ly", "t.co", "goo.gl",
                  "cutt.ly", "rb.gy", "short.io"]
    return f"https://{random.choice(shorteners)}/{code}"


def generate_phishing_url():
    """Pick a random phishing URL generator."""
    generators = [
        generate_phishing_url_ip,
        generate_phishing_url_fake_domain,
        generate_phishing_url_typosquat,
        generate_phishing_url_hex,
        generate_phishing_url_redirect,
        generate_phishing_url_at,
        generate_phishing_url_port,
        generate_phishing_url_shortener,
        generate_phishing_url_fake_domain,  # weight this more
        generate_phishing_url_ip,           # weight IP more
    ]
    return random.choice(generators)()


def generate_phishing_message():
    t = random.choice(PHISHING_MSG_TEMPLATES)
    return t.format(
        brand=random.choice(PHISHING_BRANDS).capitalize(),
        url=generate_phishing_url(),
        prize=random.choice(PRIZES),
    )


# =============================================================================
# BUILD DATASET
# =============================================================================

def build_dataset(n_samples: int = 10_000) -> pd.DataFrame:
    half     = n_samples // 2
    records  = []

    print(f"[*] Generating {n_samples} samples ...")

    # Legitimate — 50% URLs, 50% messages
    for _ in range(half // 2):
        records.append({"content": generate_legit_url(),     "label": 0})
    for _ in range(half - half // 2):
        records.append({"content": generate_legit_message(), "label": 0})

    # Phishing — 60% URLs (diverse types), 40% messages
    url_count = int(half * 0.6)
    msg_count = half - url_count
    for _ in range(url_count):
        records.append({"content": generate_phishing_url(),     "label": 1})
    for _ in range(msg_count):
        records.append({"content": generate_phishing_message(), "label": 1})

    df = (
        pd.DataFrame(records)
        .sample(frac=1, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    df.to_csv(DATASET_PATH, index=False)
    print(f"[+] Dataset saved -> {DATASET_PATH}  ({len(df)} rows)")
    return df


# =============================================================================
# TRAIN MODEL  (FeatureUnion: TF-IDF chars + URL feature vector)
# =============================================================================

def train_model(df: pd.DataFrame) -> Pipeline:
    X = df["content"].astype(str)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # ── FeatureUnion: combine TF-IDF with explicit URL features ──────────────
    feature_union = FeatureUnion([
        ("tfidf", TfidfVectorizer(
            analyzer    = "char_wb",     # char n-grams generalise better across URLs
            ngram_range = (2, 5),
            max_features= 40_000,
            sublinear_tf= True,
            min_df      = 2,
        )),
        ("url_feats", URLFeatureExtractor()),   # 17-dim explicit feature vector
    ])

    pipeline = Pipeline([
        ("features", feature_union),
        ("clf", GradientBoostingClassifier(
            n_estimators     = 300,
            learning_rate    = 0.08,
            max_depth        = 5,
            min_samples_split= 10,
            subsample        = 0.85,
            random_state     = RANDOM_SEED,
        )),
    ])

    print("[*] Training hybrid pipeline (TF-IDF + URL Features + GBM) ...")
    pipeline.fit(X_train, y_train)

    # ── Evaluation ───────────────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n[+] Test Accuracy  : {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["Safe (0)", "Phishing (1)"]))

    print("[*] Running 5-fold cross-validation ...")
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="f1", n_jobs=-1)
    print(f"[+] Cross-val F1   : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n")

    return pipeline


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  PhishGuard AI — Model Training Script v2")
    print("=" * 60)

    df    = build_dataset(n_samples=10_000)
    model = train_model(df)

    joblib.dump(model, MODEL_PATH)
    print(f"[+] Model saved -> {MODEL_PATH}")
    print("\n[OK] Done! Launch the app with:")
    print("    streamlit run app.py\n")
