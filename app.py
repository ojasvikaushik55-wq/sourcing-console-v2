from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from sourcing_engine import (
    DEFAULT_GEMINI_MODEL,
    candidates_to_rows,
    enrich_candidates_with_apollo,
    extract_pdf_text,
    generate_search_strategy,
    score_candidates,
    search_linkedin_profile_pool,
)


load_dotenv()

st.set_page_config(
    page_title="Sourcing Console",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


def inject_theme() -> None:
    st.markdown(
        """
<style>
    :root {
        --ink: #171717;
        --muted: #68615a;
        --paper: #f7f4ee;
        --panel: #fffdf8;
        --line: #ded7cb;
        --green: #0f766e;
        --blue: #1d4ed8;
        --amber: #b45309;
        --rose: #be123c;
    }

    .stApp {
        background:
            linear-gradient(180deg, rgba(247,244,238,0.98), rgba(247,244,238,0.98)),
            repeating-linear-gradient(90deg, rgba(23,23,23,0.03) 0, rgba(23,23,23,0.03) 1px, transparent 1px, transparent 72px);
        color: var(--ink);
    }

    section[data-testid="stSidebar"] {
        background: #18181b;
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #f9fafb;
    }

    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea,
    section[data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #111827 !important;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }

    h1, h2, h3 {
        letter-spacing: 0;
    }

    .hero {
        border-bottom: 1px solid var(--line);
        padding-bottom: 1.15rem;
        margin-bottom: 1.4rem;
    }

    .hero h1 {
        font-size: clamp(2rem, 4vw, 4.2rem);
        line-height: 0.92;
        margin-bottom: 0.7rem;
        font-weight: 850;
    }

    .hero p {
        color: var(--muted);
        max-width: 760px;
        font-size: 1.04rem;
        margin: 0;
    }

    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.8rem 0.9rem;
    }

    div[data-testid="stMetric"] label {
        color: var(--muted) !important;
    }

    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 8px;
        border: 1px solid #0f766e;
        background: #0f766e;
        color: white;
        font-weight: 700;
    }

    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        border-color: #115e59;
        background: #115e59;
        color: white;
    }

    div[data-testid="stFileUploader"] section {
        background: var(--panel);
        border: 1px dashed #9f9588;
        border-radius: 8px;
    }

    .query-box {
        background: #171717;
        color: #f5f5f4;
        border-radius: 8px;
        padding: 1rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        overflow-wrap: anywhere;
    }

    .notice {
        border-left: 4px solid var(--amber);
        background: #fff7ed;
        color: #431407;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin: 1rem 0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
<div class="hero">
  <h1>Sourcing Console</h1>
  <p>Upload a JD PDF, add a target location, and run an API-based sourcing workflow that builds a location-aware search strategy, finds likely LinkedIn profiles through SerpApi, extracts public contacts from result text, and enriches matches through Apollo.</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict[str, object]:
    st.sidebar.header("Provider Keys")
    st.sidebar.caption("Use environment variables, Streamlit secrets, or paste keys for this session.")

    gemini_api_key = st.sidebar.text_input(
        "Gemini API key",
        value=get_secret("GEMINI_API_KEY"),
        type="password",
        help="Used to analyze the JD and create the location-aware X-Ray query.",
    )
    serpapi_key = st.sidebar.text_input(
        "SerpApi key",
        value=get_secret("SERPAPI_KEY"),
        type="password",
        help="Used for Google search results. Required to discover profiles.",
    )
    apollo_api_key = st.sidebar.text_input(
        "Apollo API key",
        value=get_secret("APOLLO_API_KEY"),
        type="password",
        help="Used for People Enrichment. Optional, but recommended.",
    )

    st.sidebar.divider()
    st.sidebar.header("Run Settings")
    model = st.sidebar.text_input("Gemini model", value=get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    radius_km = st.sidebar.slider("Location radius", min_value=10, max_value=75, value=30, step=5)
    target_count = st.sidebar.slider("Target profiles", min_value=20, max_value=100, value=60, step=10)
    max_queries = st.sidebar.slider("Query variants", min_value=4, max_value=20, value=12)
    pages = st.sidebar.slider("Pages per query", min_value=1, max_value=3, value=1)
    results_per_page = st.sidebar.slider("Results per page", min_value=10, max_value=100, value=50, step=10)
    max_enrich = st.sidebar.slider("Apollo enrich limit", min_value=0, max_value=200, value=60, step=10)
    st.sidebar.caption("More query variants produce more profiles but use more SerpApi searches.")

    st.sidebar.divider()
    st.sidebar.header("Contact Options")
    reveal_personal_emails = st.sidebar.checkbox("Request personal emails from Apollo", value=False)
    reveal_phone_number = st.sidebar.checkbox("Request phone reveal from Apollo", value=False)
    webhook_url = st.sidebar.text_input(
        "Apollo phone webhook URL",
        value=get_secret("APOLLO_WEBHOOK_URL"),
        help="Required by Apollo when phone reveal is enabled. Must be public HTTPS.",
    )

    if reveal_phone_number and not webhook_url:
        st.sidebar.warning("Apollo requires a public HTTPS webhook URL before phone reveal can run.")

    return {
        "gemini_api_key": gemini_api_key,
        "serpapi_key": serpapi_key,
        "apollo_api_key": apollo_api_key,
        "model": model,
        "radius_km": radius_km,
        "target_count": target_count,
        "max_queries": max_queries,
        "pages": pages,
        "results_per_page": results_per_page,
        "max_enrich": max_enrich,
        "reveal_personal_emails": reveal_personal_emails,
        "reveal_phone_number": reveal_phone_number,
        "webhook_url": webhook_url,
    }


def run_pipeline(file_bytes: bytes, location: str, settings: dict[str, object]) -> tuple[pd.DataFrame, object, str]:
    progress = st.progress(0, text="Reading PDF")
    log = st.empty()

    jd_text = extract_pdf_text(file_bytes)
    progress.progress(15, text="Analyzing JD and location")
    log.info(f"Extracted {len(jd_text):,} characters from the JD PDF.")

    strategy = generate_search_strategy(
        jd_text=jd_text,
        location=location,
        gemini_api_key=str(settings["gemini_api_key"]).strip(),
        model=str(settings["model"]).strip() or DEFAULT_GEMINI_MODEL,
        radius_km=int(settings["radius_km"]),
    )

    progress.progress(35, text="Searching multiple Google X-Ray variants")
    log.info("Search strategy generated. Building a larger deduped candidate pool.")

    target_count = int(settings["target_count"])
    candidates = search_linkedin_profile_pool(
        strategy=strategy,
        serpapi_key=str(settings["serpapi_key"]).strip(),
        target_count=target_count,
        max_queries=int(settings["max_queries"]),
        pages_per_query=int(settings["pages"]),
        results_per_page=int(settings["results_per_page"]),
    )
    candidates = score_candidates(candidates, strategy)
    candidates = candidates[: max(target_count, int(target_count * 1.2))]

    progress.progress(65, text="Enriching with Apollo")
    log.info(f"Found {len(candidates)} unique LinkedIn profile result(s).")

    candidates = enrich_candidates_with_apollo(
        candidates,
        apollo_api_key=str(settings["apollo_api_key"]).strip(),
        reveal_personal_emails=bool(settings["reveal_personal_emails"]),
        reveal_phone_number=bool(settings["reveal_phone_number"]),
        webhook_url=str(settings["webhook_url"]).strip() or None,
        max_enrich=int(settings["max_enrich"]),
    )
    candidates = score_candidates(candidates, strategy)
    candidates = candidates[:target_count]

    progress.progress(100, text="Complete")
    log.success("Pipeline finished.")

    rows = candidates_to_rows(candidates)
    df = pd.DataFrame(rows)
    return df, strategy, jd_text


def render_results(df: pd.DataFrame, strategy: object, jd_text: str) -> None:
    st.subheader("Run Output")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Candidates", len(df))
    col2.metric("Public emails", int(df["public_email"].astype(bool).sum()) if not df.empty else 0)
    col3.metric("Apollo emails", int(df["apollo_email"].astype(bool).sum()) if not df.empty else 0)
    col4.metric("Apollo phones", int(df["apollo_phone"].astype(bool).sum()) if not df.empty else 0)

    st.markdown("**Generated X-Ray Query**")
    st.markdown(f'<div class="query-box">{strategy.xray_query}</div>', unsafe_allow_html=True)

    with st.expander("Search strategy details", expanded=False):
        st.write(
            {
                "job_titles": strategy.job_titles,
                "must_have_skills": strategy.must_have_skills,
                "location_terms": strategy.location_terms,
                "negative_terms": strategy.negative_terms,
                "reasoning": strategy.reasoning,
                "query_variants_used": getattr(strategy, "search_queries", []),
                "jd_characters": len(jd_text),
            }
        )

    if df.empty:
        st.warning("No profile results were found. Try broadening the title, location, or search page settings.")
        return

    preferred_columns = [
        "match_score",
        "match_reason",
        "name",
        "linkedin_url",
        "headline",
        "public_email",
        "public_phone",
        "apollo_email",
        "apollo_phone",
        "apollo_title",
        "apollo_organization",
        "apollo_city",
        "apollo_country",
        "apollo_status",
        "source_query",
    ]
    display_df = df[[column for column in preferred_columns if column in df.columns]]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"sourcing_results_{timestamp}.csv",
        mime="text/csv",
    )


def main() -> None:
    inject_theme()
    render_header()
    settings = render_sidebar()

    st.markdown(
        """
<div class="notice">
Use this with consent-based recruiting workflows and follow LinkedIn, SerpApi, Apollo, and local privacy rules. Apollo phone reveal is asynchronous and requires a webhook.
</div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        uploaded_file = st.file_uploader("Upload JD PDF", type=["pdf"], accept_multiple_files=False)
    with right:
        location = st.text_input("Target location", placeholder="Example: Gurgaon, Haryana")
        st.caption("The app asks Gemini for nearby commercial hubs inside the selected radius.")

    can_run = uploaded_file is not None and bool(location.strip()) and bool(str(settings["serpapi_key"]).strip())
    if not str(settings["serpapi_key"]).strip():
        st.warning("SerpApi key is required for profile discovery.")

    run_clicked = st.button("Run Sourcing Engine", disabled=not can_run, use_container_width=True)

    if run_clicked and uploaded_file:
        try:
            df, strategy, jd_text = run_pipeline(uploaded_file.getvalue(), location.strip(), settings)
            st.session_state["last_results"] = df
            st.session_state["last_strategy"] = strategy
            st.session_state["last_jd_text"] = jd_text
        except Exception as exc:
            st.error(f"Run failed: {exc}")

    if "last_results" in st.session_state:
        render_results(
            st.session_state["last_results"],
            st.session_state["last_strategy"],
            st.session_state["last_jd_text"],
        )


if __name__ == "__main__":
    main()
