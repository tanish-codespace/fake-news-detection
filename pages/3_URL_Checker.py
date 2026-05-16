import streamlit as st
import pickle
import requests
from scipy.sparse import hstack
from bs4 import BeautifulSoup
import re


st.title("🔗 Fake News Detection — URL Checker")


# ── Model loading ────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    with open("fake_news_model.pkl", "rb") as f:
        return pickle.load(f)

bundle  = load_model()
model      = bundle["ensemble"]
word_tfidf = bundle["word_tfidf"]
char_tfidf = bundle["char_tfidf"]


# ── Helpers ──────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}

# Known reliable / known fake domains (extend as needed)
RELIABLE_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "npr.org", "theguardian.com", "nytimes.com", "washingtonpost.com",
    "bloomberg.com", "economist.com", "ft.com", "wsj.com",
    "thehindu.com", "ndtv.com", "hindustantimes.com", "pib.gov.in",
}

FAKE_DOMAINS = {
    "infowars.com", "naturalnews.com", "beforeitsnews.com",
    "yournewswire.com", "newspunch.com", "theonion.com",
    "babylonbee.com", "worldnewsdailyreport.com",
}


def extract_domain(url: str) -> str:
    """Return bare domain (e.g. 'reuters.com') from any URL."""
    url = re.sub(r"^https?://", "", url, flags=re.I)
    url = re.sub(r"^www\.", "", url, flags=re.I)
    return url.split("/")[0].lower()


def domain_verdict(domain: str):
    """
    Returns (label, note) if the domain is on a known list, else (None, None).
    label is 'real' or 'fake'.
    """
    if domain in RELIABLE_DOMAINS:
        return "real", f"**{domain}** is a well-known, reliable news source."
    if domain in FAKE_DOMAINS:
        return "fake", f"**{domain}** is a known misinformation / satire site."
    return None, None


def fetch_article_text(url: str) -> str:
    """
    Download the page and extract readable article text.
    Raises ValueError with a user-friendly message on failure.
    """
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.exceptions.MissingSchema:
        raise ValueError("Invalid URL — make sure it starts with http:// or https://")
    except requests.exceptions.ConnectionError:
        raise ValueError("Could not connect to the website. Check the URL and your internet connection.")
    except requests.exceptions.Timeout:
        raise ValueError("The website took too long to respond (timeout).")
    except requests.exceptions.HTTPError as e:
        raise ValueError(f"HTTP error {e.response.status_code} while fetching the URL.")

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise elements
    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "noscript", "figure"]):
        tag.decompose()

    # Try common article containers first
    article_text = ""
    for selector in ["article", '[role="main"]', ".article-body",
                     ".post-content", ".entry-content", ".story-body", "main"]:
        container = soup.select_one(selector)
        if container:
            article_text = container.get_text(separator=" ", strip=True)
            break

    # Fallback: all paragraph tags
    if not article_text:
        paragraphs = soup.find_all("p")
        article_text = " ".join(p.get_text(strip=True) for p in paragraphs)

    article_text = re.sub(r"\s+", " ", article_text).strip()

    if len(article_text) < 100:
        raise ValueError(
            "Could not extract enough text from this page. "
            "The site may block scrapers or require JavaScript."
        )

    return article_text


def predict_news(text: str):
    word     = word_tfidf.transform([text])
    char     = char_tfidf.transform([text])
    combined = hstack([word, char])
    pred     = model.predict(combined)[0]
    prob     = model.predict_proba(combined).max()
    return pred, prob


# ── UI ───────────────────────────────────────────────────────────────────────

url_input = st.text_input(
    "Enter article URL:",
    placeholder="https://example.com/some-news-article",
)

if st.button("Check URL"):
    url = url_input.strip()

    if not url:
        st.warning("Please enter a URL.")
    else:
        domain = extract_domain(url)
        st.caption(f"🌐 Domain: `{domain}`")

        # ── Step 1: domain allow/block list ──────────────────────────────
        d_label, d_note = domain_verdict(domain)
        if d_label:
            if d_label == "real":
                st.info(f"ℹ️ {d_note}")
            else:
                st.error(f"⚠️ {d_note}")

        # ── Step 2: scrape + ML prediction ───────────────────────────────
        with st.spinner("Fetching and analysing article…"):
            try:
                article_text = fetch_article_text(url)
            except ValueError as e:
                st.error(str(e))
                st.stop()

        pred, prob = predict_news(article_text)

        st.divider()
        if pred == "real":
            st.markdown(
                "<div style='padding:16px;border-radius:8px;"
                "background:#d4edda;color:#155724;font-size:1.3rem;font-weight:bold;'>"
                "✅ REAL NEWS</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='padding:16px;border-radius:8px;"
                "background:#f8d7da;color:#721c24;font-size:1.3rem;font-weight:bold;'>"
                "🚨 FAKE NEWS</div>",
                unsafe_allow_html=True,
            )

        st.write(f"**Model confidence:** {prob * 100:.2f}%")

        with st.expander("📄 Extracted article text (preview)"):
            st.write(article_text[:2000] + ("…" if len(article_text) > 2000 else ""))