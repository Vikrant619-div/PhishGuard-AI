import csv
import io
import ipaddress
import re
from datetime import datetime
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from predict import predict_email, predict_url


st.set_page_config(
    page_title="PhishGuard AI",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HISTORY_COLUMNS = [
    "Type",
    "Input",
    "Verdict",
    "Model score",
    "Scanned at",
    "Location preference (not applied)",
    "User-agent preference (not applied)",
    "Timeout preference (not applied)",
]
COMMON_SECOND_LEVEL_SUFFIXES = {
    "ac.uk",
    "co.in",
    "co.jp",
    "co.nz",
    "co.uk",
    "com.au",
    "com.br",
    "com.cn",
    "com.mx",
    "com.sg",
    "net.au",
    "org.uk",
}
KEYBOARD_NEIGHBORS = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "erfcxs",
    "e": "wrsd",
    "f": "rtgvcd",
    "g": "tyhbvf",
    "h": "yugjbn",
    "i": "uojk",
    "j": "uikhmn",
    "k": "ijolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "ipkl",
    "p": "ol",
    "q": "wa",
    "r": "etdf",
    "s": "wedxza",
    "t": "ryfg",
    "u": "yihj",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tugh",
    "z": "asx",
}
HOMOGLYPH_REPLACEMENTS = {
    "a": ["4"],
    "e": ["3"],
    "i": ["1", "l"],
    "l": ["1", "i"],
    "o": ["0"],
    "s": ["5"],
}

PAGE_CSS = """
<style>
  :root { scroll-behavior: smooth; }
  .pg-site-header {
    display:flex; align-items:center; justify-content:space-between; gap:1.5rem;
    padding:1.1rem 1.4rem; margin:0 0 1.5rem;
    background:#fff; border:1px solid #e8edf5; border-radius:18px;
    box-shadow:0 12px 35px rgba(27,47,91,.06);
  }
  .pg-brand { color:#1b2f5b; text-decoration:none; font-weight:800; font-size:1.25rem; white-space:nowrap; }
  .pg-brand-mark {
    display:inline-grid; place-items:center; width:2rem; height:2rem; margin-right:.45rem;
    border-radius:10px; background:#3979e8; color:white; font-size:1rem;
  }
  .pg-nav { display:flex; flex-wrap:wrap; justify-content:flex-end; gap:.35rem 1.15rem; }
  .pg-nav a { color:#52637d; font-weight:650; font-size:.94rem; text-decoration:none; }
  .pg-nav a:hover, .pg-link { color:#3979e8; }
  .pg-hero {
    padding:clamp(2.4rem,7vw,6.6rem) clamp(1.2rem,6vw,5.5rem);
    border-radius:28px; overflow:hidden; background:linear-gradient(130deg,#f3f8ff 0%,#eaf3ff 58%,#f8fbff 100%);
    color:#1b2f5b; position:relative;
  }
  .pg-eyebrow { color:#3979e8; font-weight:750; letter-spacing:.08em; text-transform:uppercase; font-size:.83rem; }
  .pg-hero h1 { color:#1b2f5b; font-size:clamp(2.2rem,5vw,4.35rem); line-height:1.08; letter-spacing:-.04em; max-width:860px; margin:.8rem 0 1rem; }
  .pg-hero p { color:#52637d; font-size:clamp(1.05rem,1.8vw,1.3rem); max-width:780px; line-height:1.7; }
  .pg-hero-actions { display:flex; flex-wrap:wrap; gap:.8rem; margin-top:1.7rem; }
  .pg-cta {
    display:inline-block; padding:.82rem 1.2rem; border-radius:10px; background:#3979e8;
    color:#fff !important; text-decoration:none; font-weight:750;
  }
  .pg-cta-secondary { background:#fff; color:#3979e8 !important; border:1px solid #cadaf6; }
  .pg-orbit {
    position:absolute; width:220px; height:220px; right:6%; top:20%; border:1px solid #b9d1fb;
    border-radius:50%; opacity:.7; box-shadow:0 0 0 24px rgba(57,121,232,.04),0 0 0 48px rgba(57,121,232,.035);
  }
  .pg-orbit:after { content:""; position:absolute; width:22px; height:22px; border-radius:50%; background:#4d85f5; top:19%; right:16%; }
  .pg-section { margin:clamp(2.8rem,6vw,5rem) 0; scroll-margin-top:1.2rem; }
  .pg-section-heading { max-width:850px; margin-bottom:1.4rem; }
  .pg-section-heading h2 { color:#1b2f5b; font-size:clamp(1.75rem,3.2vw,2.7rem); letter-spacing:-.025em; margin:.35rem 0 .65rem; }
  .pg-section-heading p { color:#53647d; font-size:1.08rem; line-height:1.7; }
  .pg-feature-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1rem; }
  .pg-feature-card {
    min-height:178px; padding:1.35rem; border:1px solid #e4eaf3; border-radius:18px;
    background:#f6f9ff; box-shadow:0 12px 32px rgba(27,47,91,.06);
  }
  .pg-feature-icon { display:grid; place-items:center; width:2.5rem; height:2.5rem; border-radius:12px; background:#e2edff; color:#3979e8; font-size:1.2rem; font-weight:800; }
  .pg-feature-card h3 { color:#1b2f5b; margin:.9rem 0 .45rem; font-size:1.15rem; }
  .pg-feature-card p { color:#58677e; line-height:1.6; margin:0; }
  .pg-light-band { padding:clamp(1.5rem,4vw,3rem); background:#f4f8ff; border:1px solid #e8effb; border-radius:24px; }
  .pg-process-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:1rem; margin-top:1.5rem; }
  .pg-process-step { padding:1rem; background:#fff; border:1px solid #e6edf7; border-radius:15px; }
  .pg-process-step strong { display:block; color:#3979e8; font-size:.85rem; margin-bottom:.45rem; }
  .pg-process-step span { color:#1b2f5b; font-weight:700; }
  .pg-footer {
    margin-top:4rem; padding:2.2rem clamp(1.2rem,4vw,3rem); background:#202a3d;
    color:#edf3ff; border-radius:22px 22px 0 0;
  }
  .pg-footer-grid { display:grid; grid-template-columns:2fr 1fr 1fr; gap:2rem; }
  .pg-footer h3 { color:#fff; font-size:1.02rem; }
  .pg-footer p, .pg-footer a { color:#c2cee2; line-height:1.7; text-decoration:none; }
  .pg-footer-links { display:grid; gap:.4rem; }
  .pg-footnote { border-top:1px solid #3a465d; margin-top:1.5rem; padding-top:1rem; color:#aab8cf; font-size:.85rem; }
  .st-key-email_scan_panel, .st-key-url_scan_panel {
    background:#171b22; color:#edf2fa; border:1px solid #343b46; border-radius:18px;
    padding:clamp(1rem,3vw,2rem); margin:1rem 0 1.5rem; color-scheme:dark;
  }
  .st-key-email_scan_panel p, .st-key-email_scan_panel label, .st-key-email_scan_panel h2,
  .st-key-email_scan_panel h3, .st-key-email_scan_panel span, .st-key-email_scan_panel div,
  .st-key-url_scan_panel p, .st-key-url_scan_panel label, .st-key-url_scan_panel h2,
  .st-key-url_scan_panel h3, .st-key-url_scan_panel span, .st-key-url_scan_panel div {
    color:inherit;
  }
  .st-key-email_scan_panel input, .st-key-email_scan_panel textarea,
  .st-key-email_scan_panel select, .st-key-email_scan_panel [role="combobox"],
  .st-key-url_scan_panel input, .st-key-url_scan_panel textarea,
  .st-key-url_scan_panel select, .st-key-url_scan_panel [role="combobox"] {
    background-color:#202630; color:#edf2fa; border-color:#46505f;
  }
  .st-key-email_scan_panel input::placeholder, .st-key-email_scan_panel textarea::placeholder,
  .st-key-url_scan_panel input::placeholder, .st-key-url_scan_panel textarea::placeholder {
    color:#aab7ca !important; opacity:1;
  }
  .st-key-email_scan_panel button, .st-key-url_scan_panel button {
    border-radius:9px; font-weight:700;
  }
  .st-key-email_reset_action button, .st-key-url_rescan_action button,
  .st-key-url_reset_action button {
    background:#202630 !important; color:#edf2fa !important; border:1px solid #46505f !important;
  }
  @media (max-width:900px) {
    .pg-feature-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
    .pg-orbit { opacity:.22; right:-8%; }
  }
  @media (max-width:640px) {
    .pg-site-header { align-items:flex-start; flex-direction:column; padding:1rem; }
    .pg-nav { justify-content:flex-start; gap:.6rem 1rem; }
    .pg-feature-grid, .pg-process-grid, .pg-footer-grid { grid-template-columns:1fr; }
    .pg-hero { padding:2.3rem 1.25rem; }
    .pg-orbit { display:none; }
  }
</style>
"""

LANDING_HTML = """
<header class="pg-site-header">
  <a class="pg-brand" href="#top"><span class="pg-brand-mark">P</span>PhishGuard AI</a>
  <nav class="pg-nav" aria-label="Main navigation">
    <a href="#capabilities">Capabilities</a>
    <a href="#email-scanner">Email scanner</a>
    <a href="#url-scanner">URL scanner</a>
    <a href="#domain-monitoring">Domain variants</a>
  </nav>
</header>
<div id="top"></div>
<section class="pg-hero">
  <div class="pg-orbit" aria-hidden="true"></div>
  <div class="pg-eyebrow">Practical phishing review tools</div>
  <h1>Pause, inspect, and make a more informed choice.</h1>
  <p>PhishGuard AI uses local text models to assess email and URL patterns, with a simple local generator for potential domain lookalikes. No submitted link is opened.</p>
  <div class="pg-hero-actions">
    <a class="pg-cta" href="#url-scanner">Check a URL&nbsp; →</a>
    <a class="pg-cta pg-cta-secondary" href="#email-scanner">Review an email</a>
  </div>
</section>
<section class="pg-section" id="capabilities">
  <div class="pg-section-heading">
    <div class="pg-eyebrow">PhishGuard AI</div>
    <h2>One place to review suspicious messages and links</h2>
    <p>Use the project’s trained models for text assessments, or create a local list of typo-style domain variants. These tools do not claim live reputation, registration, or brand-monitoring coverage.</p>
  </div>
  <div class="pg-feature-grid">
    <article class="pg-feature-card"><span class="pg-feature-icon">✉</span><h3>Email text assessment</h3><p>Review subject and body with the included email classifier. Submitted email text is not retained in scan history.</p></article>
    <article class="pg-feature-card"><span class="pg-feature-icon">◎</span><h3>URL pattern assessment</h3><p>Pass the original URL text to the trained character-pattern model without visiting the address.</p></article>
    <article class="pg-feature-card"><span class="pg-feature-icon">⌕</span><h3>Lookalike generation</h3><p>Generate common typo patterns locally. The list is not checked against DNS or reputation services.</p></article>
    <article class="pg-feature-card"><span class="pg-feature-icon">✓</span><h3>Session-only history</h3><p>Review and export the current session’s verdicts. Clear the session history whenever you choose.</p></article>
  </div>
</section>
<section class="pg-section pg-light-band">
  <div class="pg-section-heading">
    <div class="pg-eyebrow">How it works</div>
    <h2>Local signals, clearly explained</h2>
    <p>Each assessment is a starting point for human review, not a guarantee. Data that requires a live service stays explicitly unavailable in this local project.</p>
  </div>
  <div class="pg-process-grid">
    <div class="pg-process-step"><strong>01 · Submit</strong><span>Provide only the text you want assessed.</span></div>
    <div class="pg-process-step"><strong>02 · Assess locally</strong><span>Run the matching model or local variant generator.</span></div>
    <div class="pg-process-step"><strong>03 · Review carefully</strong><span>Use the output as one signal and verify through trusted channels.</span></div>
  </div>
</section>
"""

FOOTER_HTML = """
<footer class="pg-footer">
  <div class="pg-footer-grid">
    <div><a class="pg-brand" href="#top"><span class="pg-brand-mark">P</span>PhishGuard AI</a>
      <p>Local email and URL text assessments, plus generated typo-style domain variants. No external reputation service is configured.</p></div>
    <div><h3>Scanners</h3><div class="pg-footer-links"><a href="#email-scanner">Email scanner</a><a href="#url-scanner">URL scanner</a></div></div>
    <div><h3>Review</h3><div class="pg-footer-links"><a href="#domain-monitoring">Domain variants</a><a href="#scan-history">Session history</a><a href="#top">Back to top ↑</a></div></div>
  </div>
  <div class="pg-footnote">PhishGuard AI results are automated assessments, not a guarantee of safety or maliciousness.</div>
</footer>
"""


def timestamp_now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def format_verdict(prediction: object) -> str:
    normalized = str(prediction).strip().lower()
    return {
        "phishing": "Phishing-like",
        "legitimate": "Legitimate-like",
    }.get(normalized, str(prediction))


def parse_urls(text: str) -> tuple[list[str], list[str]]:
    urls: list[str] = []
    rejected: list[str] = []
    seen: set[str] = set()

    for line in text.splitlines():
        candidate = line.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            parts = urlsplit(candidate)
            valid = (
                parts.scheme.lower() in {"http", "https"}
                and bool(parts.hostname)
                and not any(character.isspace() for character in candidate)
            )
            parts.port
        except ValueError:
            valid = False
        if valid:
            urls.append(candidate)
        else:
            rejected.append(candidate)

    return urls, rejected


def url_indicators(url: str) -> dict[str, str]:
    parts = urlsplit(url)
    hostname = parts.hostname or ""
    try:
        ipaddress.ip_address(hostname)
        host_type = "IP address literal"
        ip_address = hostname
        subdomains = "Not applicable"
    except ValueError:
        host_type = "Domain name" if hostname else "Unavailable"
        ip_address = "Unavailable — no DNS lookup performed"
        labels = hostname.rstrip(".").split(".") if hostname else []
        subdomains = str(max(0, len(labels) - 2)) if len(labels) >= 2 else "Unavailable"

    return {
        "Scheme": parts.scheme.upper() or "Unavailable",
        "Host type": host_type,
        "IP address": ip_address,
        "Subdomain labels": subdomains,
        "HTTPS": "Yes" if parts.scheme.lower() == "https" else "No",
        "URL length": f"{len(url)} characters",
    }


def make_url_results(urls: list[str]) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    scan_time = timestamp_now()
    first_seen = st.session_state["url_first_seen"]
    context = {
        "Location preference (not applied)": st.session_state["location_preference"],
        "User-agent preference (not applied)": st.session_state["user_agent_preference"],
        "Timeout preference (not applied)": (
            "Auto" if st.session_state["timeout_preference"] == 0
            else f'{st.session_state["timeout_preference"]} seconds'
        ),
    }

    for url in urls:
        prediction, confidence = predict_url(url)
        first_seen.setdefault(url, scan_time)
        results.append(
            {
                "URL": url,
                "Verdict": format_verdict(prediction),
                "Model score (predicted-class confidence)": float(confidence),
                "Scanned at": scan_time,
                "First seen (this session)": first_seen[url],
                "Indicators": url_indicators(url),
                "Hosting provider": "Unavailable — no hosting lookup configured",
                "Category": "Not checked — no category service configured",
                "Brand": "Not checked — no brand-matching service configured",
                "Scan location": "Unavailable — local model only",
                "Timeout": "Not applicable — no page was fetched",
                "Last seen": scan_time,
                "Logo status": "Not checked — URL was not fetched",
                "Run context": context.copy(),
            }
        )

    return results


def add_history(
    record_type: str,
    item: str,
    verdict: str,
    score: float,
    context: dict[str, str] | None = None,
) -> None:
    record_context = context or {
        "Location preference (not applied)": "Not applicable",
        "User-agent preference (not applied)": "Not applicable",
        "Timeout preference (not applied)": "Not applicable",
    }
    st.session_state["scan_history"].insert(
        0,
        {
            "Type": record_type,
            "Input": item,
            "Verdict": verdict,
            "Model score": float(score),
            "Scanned at": timestamp_now(),
            **record_context,
        },
    )


def reset_url_form() -> None:
    st.session_state["urls_input"] = ""
    st.session_state["location_preference"] = "Not set"
    st.session_state["user_agent_preference"] = "Not set"
    st.session_state["timeout_preference"] = 0
    st.session_state["last_scan_urls"] = []
    st.session_state["current_url_results"] = []
    st.session_state["url_notice"] = "URL form and latest results reset. Session history is unchanged."


def reset_email_form() -> None:
    st.session_state["email_subject"] = ""
    st.session_state["email_body"] = ""
    st.session_state["current_email_result"] = None
    st.session_state["email_notice"] = ""


def clear_history() -> None:
    st.session_state["scan_history"] = []
    st.session_state["url_first_seen"] = {}
    st.session_state["current_url_results"] = []
    st.session_state["current_email_result"] = None
    st.session_state["history_notice"] = "Session scan history cleared."


def scan_urls(urls: list[str]) -> None:
    results = make_url_results(urls)
    st.session_state["last_scan_urls"] = urls
    st.session_state["current_url_results"] = results
    for result in results:
        add_history(
            "URL",
            str(result["URL"]),
            str(result["Verdict"]),
            float(result["Model score (predicted-class confidence)"]),
            result["Run context"],
        )


def render_email_scanner() -> None:
    st.html('<div id="email-scanner"></div>')
    st.header("Email scanner", icon=":material/mark_email_read:")
    st.caption("Assess email text locally. Email subject and body are not saved to scan history.")

    with st.container(border=True, key="email_scan_panel"):
        with st.form("email_scan_form", clear_on_submit=False):
            st.text_input("Subject", key="email_subject", placeholder="Enter the email subject")
            st.text_area("Email body", key="email_body", height=190, placeholder="Paste the email text here")
            columns = st.columns([1.2, 1, 4])
            with columns[0]:
                submitted = st.form_submit_button("Scan email", type="primary", width="stretch")
            with columns[1]:
                st.form_submit_button(
                    "Reset email",
                    on_click=reset_email_form,
                    key="email_reset_action",
                    width="stretch",
                )

    if submitted:
        subject = st.session_state["email_subject"].strip()
        body = st.session_state["email_body"].strip()
        if not subject and not body:
            st.session_state["email_notice"] = "Enter an email subject or body to scan."
            st.session_state["current_email_result"] = None
        else:
            email_text = "\n".join(part for part in (subject, body) if part)
            prediction, confidence = predict_email(email_text)
            result = {
                "Verdict": format_verdict(prediction),
                "Model score (predicted-class confidence)": float(confidence),
                "Scanned at": timestamp_now(),
            }
            st.session_state["current_email_result"] = result
            st.session_state["email_notice"] = "Assessment completed locally. Submitted email text is not retained in history."
            add_history(
                "Email",
                "Email text not saved",
                str(result["Verdict"]),
                float(result["Model score (predicted-class confidence)"]),
            )

    if st.session_state["email_notice"]:
        st.info(st.session_state["email_notice"])
    result = st.session_state["current_email_result"]
    if result:
        st.warning(
            "Treat this model output as a review signal, not a guarantee. Verify suspicious requests "
            "through a trusted channel."
        )
        columns = st.columns(3)
        columns[0].metric("Verdict", str(result["Verdict"]))
        columns[1].metric(
            "Predicted-class confidence",
            f'{float(result["Model score (predicted-class confidence)"]):.1%}',
        )
        columns[2].metric("Scanned at", str(result["Scanned at"]))


def render_url_scanner() -> None:
    st.html('<div id="url-scanner"></div>')
    st.header("URL scanner", icon=":material/travel_explore:")
    st.caption(
        "Paste one or more HTTP(S) URLs, one per line. The trained model receives each original URL "
        "as text; the app never opens it."
    )

    with st.container(border=True, key="url_scan_panel"):
        with st.form("url_scan_form", clear_on_submit=False):
            st.subheader("New scan")
            setting_columns = st.columns(3)
            with setting_columns[0]:
                st.selectbox(
                    "Location preference (context only)",
                    ["Not set", "India", "United States", "United Kingdom", "Other"],
                    key="location_preference",
                    help="Saved with this scan as context only; the app cannot determine or apply a scan location.",
                )
            with setting_columns[1]:
                st.selectbox(
                    "User-agent preference (context only)",
                    ["Not set", "Desktop preference", "Mobile preference"],
                    key="user_agent_preference",
                    help="Saved as context only. No browser, user agent, or page fetch is used.",
                )
            with setting_columns[2]:
                st.slider(
                    "Page timeout preference (context only)",
                    min_value=0,
                    max_value=60,
                    step=5,
                    key="timeout_preference",
                    help="Context only. The local text model does not fetch a page or apply a timeout.",
                )
            st.caption(
                "These preferences do not change predictions. No page requests, DNS lookups, "
                "reputation checks, or external data transfers are made."
            )
            st.text_area(
                "URL list",
                key="urls_input",
                height=145,
                placeholder="https://example.com/\nhttps://another-example.org/login",
                help="One URL per line. URLs are treated as text and are not rendered as links.",
            )
            columns = st.columns([1.25, 1, 0.8, 3])
            with columns[0]:
                start_scan = st.form_submit_button("Start scan", type="primary", width="stretch")
            with columns[1]:
                rescan = st.form_submit_button("Rescan", key="url_rescan_action", width="stretch")
            with columns[2]:
                reset = st.form_submit_button(
                    "Reset",
                    on_click=reset_url_form,
                    key="url_reset_action",
                    width="stretch",
                )

    if start_scan:
        urls, rejected = parse_urls(st.session_state["urls_input"])
        if not st.session_state["urls_input"].strip():
            st.session_state["url_notice"] = "Enter at least one URL to start a scan."
        elif not urls:
            st.session_state["url_notice"] = "No valid HTTP or HTTPS URLs were found."
        else:
            scan_urls(urls)
            st.session_state["url_notice"] = f"Assessed {len(urls)} URL(s) locally."
            if rejected:
                st.session_state["url_notice"] += f" Skipped {len(rejected)} invalid line(s)."
    elif rescan:
        urls = st.session_state["last_scan_urls"]
        if urls:
            scan_urls(urls)
            st.session_state["url_notice"] = f"Rescanned {len(urls)} URL(s) locally."
        else:
            st.session_state["url_notice"] = "There are no URLs from an earlier scan in this session."
    elif reset:
        pass

    if st.session_state["url_notice"]:
        st.info(st.session_state["url_notice"])

    results = st.session_state["current_url_results"]
    if results:
        st.warning(
            "A local model prediction is not a guarantee of safety or maliciousness. The score is "
            "confidence in the predicted class, not a calibrated phishing probability."
        )
        st.subheader("Scan results")
        for index, result in enumerate(results, start=1):
            with st.container(border=True, key=f"url_result_{index}"):
                st.markdown(f"**URL {index} · {result['Verdict']}**")
                st.code(str(result["URL"]), language=None)
                summary_columns = st.columns(3)
                summary_columns[0].metric(
                    "Predicted-class confidence",
                    f'{float(result["Model score (predicted-class confidence)"]):.1%}',
                )
                summary_columns[1].metric("Scanned at", str(result["Scanned at"]))
                summary_columns[2].metric("First seen in this session", str(result["First seen (this session)"]))

                with st.expander("URL indicators and scan details", expanded=True):
                    left, middle, right = st.columns(3)
                    for column, keys in (
                        (left, ("Scheme", "Host type", "IP address")),
                        (middle, ("Subdomain labels", "HTTPS", "URL length")),
                        (right, ("Hosting provider", "Category", "Brand")),
                    ):
                        for label in keys:
                            value = result["Indicators"].get(label, result.get(label, "Not checked"))
                            column.markdown(f"**{label}**")
                            column.write(value)
                    extra_columns = st.columns(3)
                    for column, label in zip(
                        extra_columns,
                        ("Scan location", "Timeout", "Last seen"),
                    ):
                        column.markdown(f"**{label}**")
                        column.write(result[label])
                    context = result["Run context"]
                    st.caption(
                        "Saved preferences (context only; not applied): "
                        + " · ".join(f"{key}: {value}" for key, value in context.items())
                    )
                    st.markdown("**Logo status**")
                    st.write(result["Logo status"])


def registrable_domain(domain_input: str) -> str:
    candidate = domain_input.strip()
    if not candidate:
        raise ValueError("Enter a domain to generate variants.")

    parse_target = candidate if "://" in candidate else f"//{candidate}"
    try:
        host = urlsplit(parse_target).hostname
    except ValueError as error:
        raise ValueError("Enter a valid domain name.") from error
    if not host:
        raise ValueError("Enter a valid domain name.")
    if host.lower().startswith("www."):
        host = host[4:]
    try:
        ascii_host = host.rstrip(".").encode("idna").decode("ascii").lower()
        ipaddress.ip_address(ascii_host)
    except UnicodeError as error:
        raise ValueError("The domain could not be normalized to an internationalized domain name.") from error
    except ValueError:
        pass
    else:
        raise ValueError("Enter a domain name rather than an IP address.")

    labels = ascii_host.split(".")
    if len(labels) < 2:
        raise ValueError("Enter a domain with at least two labels, such as example.com.")
    if any(
        not label
        or len(label) > 63
        or label.startswith("-")
        or label.endswith("-")
        or not re.fullmatch(r"[a-z0-9-]+", label)
        for label in labels
    ):
        raise ValueError("The domain contains an invalid label.")

    suffix = ".".join(labels[-2:])
    root_label_count = 3 if suffix in COMMON_SECOND_LEVEL_SUFFIXES and len(labels) >= 3 else 2
    root_index = len(labels) - root_label_count
    root_label = labels[root_index]
    if len(root_label) < 2:
        raise ValueError("The registrable part of the domain must be at least two characters.")
    return ".".join(labels[root_index:])


def generate_domain_variants(domain: str, limit: int = 100) -> list[dict[str, str]]:
    labels = domain.split(".")
    base_label = labels[0]
    suffix = ".".join(labels[1:])
    variants: dict[str, str] = {}

    def add_variant(label: str, change: str) -> None:
        if label == base_label or not re.fullmatch(r"[a-z0-9-]+", label):
            return
        if label.startswith("-") or label.endswith("-") or len(label) > 63:
            return
        candidate = f"{label}.{suffix}"
        if candidate != domain:
            variants.setdefault(candidate, change)

    for index in range(len(base_label)):
        if len(base_label) > 2:
            add_variant(base_label[:index] + base_label[index + 1 :], "Character omission")
        add_variant(base_label[:index] + base_label[index] + base_label[index:], "Character duplication")
        if index + 1 < len(base_label):
            swapped = list(base_label)
            swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
            add_variant("".join(swapped), "Adjacent transposition")
        for neighbor in KEYBOARD_NEIGHBORS.get(base_label[index], ""):
            add_variant(base_label[:index] + neighbor + base_label[index + 1 :], "Keyboard-neighbor substitution")
        for replacement in HOMOGLYPH_REPLACEMENTS.get(base_label[index], []):
            add_variant(base_label[:index] + replacement + base_label[index + 1 :], "Lookalike character substitution")
        if index > 0:
            add_variant(base_label[:index] + "-" + base_label[index:], "Hyphen insertion")

    for tld in ("com", "net", "org", "co", "io", "app"):
        variant = f"{base_label}.{tld}"
        if variant != domain:
            variants.setdefault(variant, "Top-level domain variation")

    return [
        {
            "Generated domain": candidate,
            "Change pattern": change,
            "Risk indicator": "Potential lookalike — generated, not verified",
        }
        for candidate, change in sorted(variants.items(), key=lambda item: (item[1], item[0]))[:limit]
    ]


def render_domain_monitor() -> None:
    st.html('<div id="domain-monitoring"></div>')
    st.header("Domain lookalike generator", icon=":material/language:")
    st.caption(
        "Generate common typo-style variants locally. This is not a real-time domain monitor: "
        "generated domains are not checked for registration, DNS, reputation, or malicious content. "
        "Base-domain selection uses a limited list of common multi-label suffixes."
    )

    with st.container(border=True, key="domain_monitor_panel"):
        with st.form("domain_variant_form", clear_on_submit=False):
            st.text_input(
                "Domain to use as a pattern",
                key="domain_input",
                placeholder="example.com",
                help="Enter a domain name. A URL may also be entered; only its hostname is used.",
            )
            generate = st.form_submit_button("Generate local variants", type="primary")

    if generate:
        try:
            domain = registrable_domain(st.session_state["domain_input"])
        except ValueError as error:
            st.session_state["domain_error"] = str(error)
            st.session_state["domain_variants"] = []
            st.session_state["domain_normalized"] = ""
        else:
            st.session_state["domain_error"] = ""
            st.session_state["domain_normalized"] = domain
            st.session_state["domain_variants"] = generate_domain_variants(domain)

    if st.session_state["domain_error"]:
        st.error(st.session_state["domain_error"])
    variants = st.session_state["domain_variants"]
    if variants:
        st.info(
            f"Generated {len(variants)} possible text variants for "
            f"`{st.session_state['domain_normalized']}`. None have been looked up or verified."
        )
        controls = st.columns([2, 1])
        with controls[0]:
            search = st.text_input("Search generated list", key="variant_search")
        with controls[1]:
            sort_by = st.selectbox(
                "Sort variants",
                ["Domain A–Z", "Change pattern", "Risk indicator"],
                key="variant_sort",
            )
        filtered = [
            row
            for row in variants
            if search.strip().lower()
            in " ".join(str(value) for value in row.values()).lower()
        ]
        sort_column = {
            "Domain A–Z": "Generated domain",
            "Change pattern": "Change pattern",
            "Risk indicator": "Risk indicator",
        }[sort_by]
        frame = pd.DataFrame(filtered).sort_values(sort_column, kind="stable")
        csv_buffer = io.StringIO()
        frame.to_csv(csv_buffer, index=False)
        st.download_button(
            "Export variants CSV",
            data=csv_buffer.getvalue(),
            file_name=f"{st.session_state['domain_normalized']}-local-variants.csv",
            mime="text/csv",
        )
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={
                "Generated domain": st.column_config.TextColumn("Generated domain"),
                "Change pattern": st.column_config.TextColumn("Change pattern"),
                "Risk indicator": st.column_config.TextColumn("Risk indicator"),
            },
        )
    elif st.session_state["domain_normalized"]:
        st.caption("No typo-style variants were generated for this input.")


def render_history() -> None:
    st.html('<div id="scan-history"></div>')
    st.header("Scan history", icon=":material/history:")
    st.caption(
        "History exists only in this browser session. Email subject and body are deliberately omitted; "
        "email entries contain only a placeholder, verdict, score, and timestamp."
    )
    if st.session_state["history_notice"]:
        st.info(st.session_state["history_notice"])
        st.session_state["history_notice"] = ""

    controls = st.columns([1, 1, 5])
    with controls[0]:
        st.button(
            "Clear history",
            on_click=clear_history,
            disabled=not st.session_state["scan_history"],
            width="stretch",
        )
    with controls[1]:
        if st.session_state["scan_history"]:
            history = pd.DataFrame(st.session_state["scan_history"], columns=HISTORY_COLUMNS)
            buffer = io.StringIO()
            history.to_csv(buffer, index=False)
            st.download_button(
                "Export history CSV",
                data=buffer.getvalue(),
                file_name="phishguard-session-history.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.button("Export history CSV", disabled=True, width="stretch")

    if st.session_state["scan_history"]:
        st.dataframe(
            pd.DataFrame(st.session_state["scan_history"], columns=HISTORY_COLUMNS),
            hide_index=True,
            width="stretch",
            column_config={
                "Model score": st.column_config.NumberColumn(
                    "Predicted-class confidence",
                    format="percent",
                ),
                "Input": st.column_config.TextColumn(
                    "Input",
                    help="For email scans, the message content is not saved.",
                ),
            },
        )
    else:
        st.caption("No scans have been recorded in this session.")


for state_key, initial_value in {
    "urls_input": "",
    "location_preference": "Not set",
    "user_agent_preference": "Not set",
    "timeout_preference": 0,
    "last_scan_urls": [],
    "current_url_results": [],
    "url_first_seen": {},
    "url_notice": "",
    "email_subject": "",
    "email_body": "",
    "current_email_result": None,
    "email_notice": "",
    "domain_input": "",
    "domain_variants": [],
    "domain_normalized": "",
    "domain_error": "",
    "variant_search": "",
    "variant_sort": "Domain A–Z",
    "scan_history": [],
    "history_notice": "",
}.items():
    st.session_state.setdefault(state_key, initial_value)

st.html(PAGE_CSS + LANDING_HTML)
render_email_scanner()
render_url_scanner()
render_domain_monitor()

st.html(
    """
    <section class="pg-section pg-light-band" id="review-principles">
      <div class="pg-section-heading">
        <div class="pg-eyebrow">Use with care</div>
        <h2>Signals are useful. Verification still matters.</h2>
        <p>PhishGuard AI has no configured reputation feed, DNS enrichment, remote page inspection, logo recognition, brand database, or takedown workflow. Its model scores reflect the predicted class and are not guarantees.</p>
      </div>
      <div class="pg-feature-grid">
        <article class="pg-feature-card"><span class="pg-feature-icon">1</span><h3>Check the context</h3><p>Confirm unexpected requests using a known, trusted contact method.</p></article>
        <article class="pg-feature-card"><span class="pg-feature-icon">2</span><h3>Inspect the address</h3><p>Read the hostname carefully; text-model output can be wrong.</p></article>
        <article class="pg-feature-card"><span class="pg-feature-icon">3</span><h3>Protect private data</h3><p>Avoid entering sensitive email content unless necessary for your local assessment.</p></article>
        <article class="pg-feature-card"><span class="pg-feature-icon">4</span><h3>Understand the limits</h3><p>Generated lookalikes are hypotheses, not observed live domains.</p></article>
      </div>
    </section>
    """
)
render_history()
st.html(FOOTER_HTML)
