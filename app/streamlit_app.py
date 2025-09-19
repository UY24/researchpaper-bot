import os
import json
import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Two-Page Research Paper Bot", page_icon="📄", layout="wide")

with st.sidebar:
    st.header("Settings")
    api_base = st.text_input("API base URL", API_BASE)
    st.caption("Your FastAPI server (default http://127.0.0.1:8000)")
    st.divider()
    max_papers = st.slider("Max papers to use", 3, 10, 5)
    k_per_section = st.slider("Sentences per section (retrieval)", 3, 12, 6)
    show_debug = st.checkbox("Show debug response", value=False)
    st.markdown("---")
    try:
        h = requests.get(f"{api_base.rstrip('/')}/health", timeout=5)
        if h.ok:
            st.success("API reachable")
        else:
            st.warning(f"Health: {h.status_code}")
    except Exception:
        st.error("API not reachable")

st.title("Two-Page Research Paper Bot")

topic = st.text_input(
    "Enter your topic",
    placeholder="e.g., NVIDIA stock rise in the last 2 years",
)

go = st.button("Generate Paper", type="primary")

def call_generate(_topic: str):
    url = f"{api_base.rstrip('/')}/generate"
    payload = {
        "topic": _topic.strip(),
        "max_papers": int(max_papers),
        "k_per_section": int(k_per_section),
    }
    try:
        r = requests.post(url, json=payload, timeout=1200)
    except requests.RequestException as e:
        return None, f"Request error: {e}"
    if r.status_code != 200:
        try:
            data = r.json()
            detail = data.get("detail") or data.get("error") or data
            return None, f"Server error {r.status_code}: {detail}"
        except Exception:
            return None, f"Server error {r.status_code}: {r.text[:400]}"
    try:
        return r.json(), None
    except Exception as e:
        return None, f"JSON parse error: {e}; raw={r.text[:400]}"

if go:
    if not topic or not topic.strip():
        st.error("Please enter a topic.")
    else:
        with st.spinner("Discovering papers → downloading PDFs → parsing → building index → composing…"):
            data, err = call_generate(topic)
        if err:
            st.error(err or "Unknown error")
        elif not data:
            st.error("Unknown error: empty response")
        else:
            if show_debug:
                with st.expander("Raw API response"):
                    st.code(json.dumps(data, indent=2))

            paper = data.get("paper") or ""
            used = data.get("papers_used") or []
            stats = data.get("stats") or {}
            report = data.get("download_report") or {}

            if not paper.strip():
                st.warning("The API returned no paper text.")
            else:
                st.markdown(paper, unsafe_allow_html=True)

                st.divider()
                st.subheader("Export")
                st.download_button(
                    "Download Markdown",
                    data=paper.encode("utf-8"),
                    file_name="research_paper.md",
                    mime="text/markdown",
                )
                st.download_button(
                    "Download JSON",
                    data=json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name="research_paper.json",
                    mime="application/json",
                )

                st.divider()
                st.subheader("Papers used")
                if used:
                    for i, t in enumerate(used, 1):
                        st.markdown(f"{i}. {t}")
                else:
                    st.caption("No sources were listed.")

                # NEW: show download report (success/skipped/failed)
                st.divider()
                st.subheader("Download report")
                cols = st.columns(3)
                with cols[0]:
                    st.markdown("**Success**")
                    for it in report.get("success", []):
                        st.write(f"- {it.get('title','Untitled')}")
                        st.caption(it.get("url",""))
                with cols[1]:
                    st.markdown("**Skipped**")
                    for it in report.get("skipped", []):
                        st.write(f"- {it.get('title','Untitled')}")
                        st.caption(f"{it.get('url','')}  \n_reason: {it.get('reason','')}_")
                with cols[2]:
                    st.markdown("**Failed**")
                    for it in report.get("failed", []):
                        st.write(f"- {it.get('title','Untitled')}")
                        st.caption(f"{it.get('url','')}  \n_reason: {it.get('reason','')}_")

                if stats:
                    st.caption(f"Sections with quotes: {stats.get('sections_with_quotes')}")
