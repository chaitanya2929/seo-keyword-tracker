# app.py
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px

st.set_page_config(page_title="SEO Keyword Tracker", page_icon="📈", layout="wide")
BACKEND_URL = "http://127.0.0.1:8001"

st.markdown("<h1 style='text-align: center; color: #E74C3C;'>📈 SEO Keyword Tracker</h1>", unsafe_allow_html=True)
st.markdown("---")

with st.expander("❓ **Quick Start Guide**", expanded=False):
    st.write(
        "Upload a CSV with **keyword, previous_rank, current_rank, (optional) search_volume**. "
        f"The app calls `{BACKEND_URL}/analyze` for analysis. New AI tools live under the **AI Tools** tab."
    )

tabs = st.tabs(["Rank Analysis", "AI Tools"])

# ---------------- Rank Analysis ----------------
with tabs[0]:
    st.sidebar.header("⚙️ Controls")
    drop_th = st.sidebar.slider("Drop alert threshold", 1, 10, 3)
    improve_th = st.sidebar.slider("Improvement threshold", 1, 10, 2)
    brand_terms = st.sidebar.text_input("Brand terms (comma-separated)", value="bakery, brand")
    use_focus = st.sidebar.checkbox("Use Focus Score", value=True)

    st.subheader("📤 Upload Keyword Data")
    file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    if st.button("Analyze", type="primary"):
        if not file:
            st.warning("Please upload a CSV first.")
            st.stop()
        try:
            files = {"file": (file.name, file.getvalue(), "text/csv")}
            data = {
                "drop_threshold": drop_th,
                "improve_threshold": improve_th,
                "brand_terms": brand_terms,
                "use_focus_score": str(use_focus),
            }
            with st.spinner("Analyzing on backend..."):
                res = requests.post(f"{BACKEND_URL}/analyze", files=files, data=data, timeout=60)
            if res.status_code != 200:
                st.error(f"Backend error: {res.status_code} — {res.text}")
                st.stop()
            payload = res.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

        # KPIs
        k = payload["kpis"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Keywords", k["total"], delta_color="off")
        c2.metric("Alerts (Drops)", k["alerts"], delta=f"🔻 {drop_th}+ Rank Drop", delta_color="inverse")
        c3.metric("Improved", k["improved"], delta=f"✅ {improve_th}+ Rank Gain", delta_color="normal")
        c4.metric("Unchanged", k["unchanged"], delta_color="off")
        st.markdown("---")

        # Table
        st.subheader("⭐ Results Table")
        df = pd.DataFrame(payload["rows"])
        if df.empty:
            st.info("No rows to display.")
            st.stop()
        df = df.reset_index(drop=True)
        df.insert(0, "#", np.arange(1, len(df) + 1))
        show_cols = ["#", "keyword", "previous_rank", "current_rank",
                     "search_volume", "change", "status", "severity", "brand",
                     "suggestion", "focus_score"]
        st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

        # Movers
        left, right = st.columns(2)
        with left:
            with st.expander("🔻 Biggest Drops (Top 10) - Urgent Review", expanded=False):
                drops = pd.DataFrame(payload["top_drops"]).reset_index(drop=True)
                drops.insert(0, "#", np.arange(1, len(drops) + 1))
                st.dataframe(drops[["#", "keyword", "previous_rank", "current_rank",
                                     "change", "severity", "brand", "suggestion"]],
                             use_container_width=True, hide_index=True)
        with right:
            with st.expander("🔼 Biggest Improvements (Top 10) - Replicate Success", expanded=False):
                gains = pd.DataFrame(payload["top_gains"]).reset_index(drop=True)
                gains.insert(0, "#", np.arange(1, len(gains) + 1))
                st.dataframe(gains[["#", "keyword", "previous_rank", "current_rank",
                                     "change", "severity", "brand", "suggestion"]],
                             use_container_width=True, hide_index=True)
        st.markdown("---")

        # Charts
        with st.expander("📊 **Visual Performance Charts** (Interactive)", expanded=True):
            col_viz_left, col_viz_right = st.columns(2)
            with col_viz_left:
                fig1 = px.histogram(df, x="change", nbins=12, title="Distribution of Rank Changes")
                fig1.update_traces(marker_color='red', marker_line_width=1, marker_line_color='darkred')
                fig1.update_layout(bargap=0.1, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor='#0E1117', paper_bgcolor='#0E1117')
                st.plotly_chart(fig1, use_container_width=True)

                severity_color_map = {"High": "red", "Medium": "orange", "Positive": "green", "Neutral": "lightgray"}
                fig3 = px.scatter(
                    df, x="search_volume", y="change", color="severity",
                    hover_data=["keyword", "previous_rank", "current_rank", "brand"],
                    title="Search Volume vs Rank Change (Focus Score Driver)",
                    color_discrete_map=severity_color_map
                )
                fig3.update_traces(marker=dict(size=10, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))
                fig3.update_layout(margin=dict(l=0, r=0, t=30, b=0), xaxis_title="Search Volume", yaxis_title="Change",
                                   plot_bgcolor='#0E1117', paper_bgcolor='#0E1117')
                st.plotly_chart(fig3, use_container_width=True)

            with col_viz_right:
                avg_df = pd.DataFrame({
                    "metric": ["Previous (avg)", "Current (avg)"],
                    "value": [df["previous_rank"].mean(), df["current_rank"].mean()],
                })
                fig2 = px.bar(avg_df, x="metric", y="value", title="Average Rank (Lower is Better)",
                              color_discrete_sequence=['red'])
                fig2.update_layout(bargap=0.4, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="Average Rank",
                                   plot_bgcolor='#0E1117', paper_bgcolor='#0E1117')
                st.plotly_chart(fig2, use_container_width=True)

                top5 = df.sort_values("change", ascending=False).head(5)
                fig4 = px.bar(top5, y="keyword", x="change", orientation="h", title="Top 5 Drops (Highest Rank Loss)")
                fig4.update_traces(marker_color='red')
                fig4.update_layout(bargap=0.2, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="", xaxis_title="Change",
                                   plot_bgcolor='#0E1117', paper_bgcolor='#0E1117')
                st.plotly_chart(fig4, use_container_width=True)

        st.markdown("---")
        st.subheader("📥 Export Your Data")
        st.info("The enriched CSV contains all computed metrics, status, severity, and suggestions.")
        st.download_button(
            "💾 Download Enriched SEO Report",
            payload["csv"], file_name="seo_rank_enriched_report.csv", mime="text/csv"
        )

        st.subheader("💡 Executive Summary & Next Steps")
        st.markdown("---")
        st.write(f"**Key Findings:** {payload['summary']}")
        st.markdown("---")
        st.markdown(
            """
            * **Focus on High Severity:** Prioritize keywords with a **High** severity and high volume.
            * **Quick Wins:** Study **Positive** movers; replicate what worked.
            * **Next Action:** Download the full report for keyword-level suggestions.
            """
        )
    else:
        st.info("Upload a CSV and click **Analyze**.")

# ---------------- AI Tools ----------------
with tabs[1]:
    st.subheader("🤖 AI Tools (Gemini)")

    ai_tabs = st.tabs(["Meta Titles", "Content Gaps", "FAQ Generator", "Rewrite Description"])

    # Meta Titles
    with ai_tabs[0]:
        st.write("Generate SEO-optimized meta title variations.")
        keyword = st.text_input("Primary keyword", value="custom cakes near me")
        current_title = st.text_input("Current title (optional)", value="")
        brand = st.text_input("Brand (optional)", value="SweetCrust Bakery")
        col = st.columns(2)
        with col[0]:
            count = st.number_input("How many?", 1, 8, 5)
        with col[1]:
            max_len = st.number_input("Max length (chars)", 30, 70, 60)

        if st.button("Generate Titles"):
            try:
                res = requests.post(f"{BACKEND_URL}/ai/meta_titles", json={
                    "keyword": keyword, "current_title": current_title,
                    "brand": brand, "count": int(count), "max_len": int(max_len)
                }, timeout=60)
                res.raise_for_status()
                titles = res.json().get("titles", [])
                for i, t in enumerate(titles, 1):
                    st.write(f"**{i}.** {t}")
            except Exception as e:
                st.error(f"Request failed: {e}")

    # Content Gaps
    with ai_tabs[1]:
        st.write("Compare your page vs top competitors to find missing sections.")
        keyword_cg = st.text_input("Keyword / Topic", value="birthday cupcakes")
        our_page = st.text_area("Our page text", height=180)
        top_pages = st.text_area("Top pages text (paste multiple excerpts; separate with ---)", height=180)
        bullets = st.slider("Number of gap bullets", 3, 20, 8)

        if st.button("Find Gaps"):
            try:
                top_list = [t.strip() for t in top_pages.split("---") if t.strip()]
                res = requests.post(f"{BACKEND_URL}/ai/content_gaps", json={
                    "keyword": keyword_cg, "our_page_text": our_page,
                    "top_pages_text": top_list, "bullets": int(bullets)
                }, timeout=90)
                res.raise_for_status()
                gaps = res.json().get("gaps", [])
                for g in gaps:
                    st.markdown(f"- {g}")
            except Exception as e:
                st.error(f"Request failed: {e}")

    # FAQ Generator
    with ai_tabs[2]:
        st.write("Create FAQ questions aligned to search intent.")
        keyword_faq = st.text_input("Keyword / Product", value="cupcake delivery")
        intent = st.text_input("Intent hint (optional)", value="local, ready-to-eat, pricing")
        count_faq = st.slider("How many questions?", 3, 15, 6)

        if st.button("Generate FAQs"):
            try:
                res = requests.post(f"{BACKEND_URL}/ai/faq", json={
                    "keyword": keyword_faq, "intent_hint": intent, "count": int(count_faq)
                }, timeout=60)
                res.raise_for_status()
                faqs = res.json().get("faqs", [])
                for i, q in enumerate(faqs, 1):
                    st.write(f"**Q{i}.** {q}")
            except Exception as e:
                st.error(f"Request failed: {e}")

    # Rewrite Description
    with ai_tabs[3]:
        st.write("Rewrite product/service copy for a target audience and tone.")
        txt = st.text_area("Your current description", height=180)
        col1, col2, col3 = st.columns(3)
        with col1:
            audience = st.text_input("Audience", value="busy parents")
        with col2:
            tone = st.text_input("Tone", value="friendly and benefit-driven")
        with col3:
            length = st.selectbox("Length", ["short", "medium", "long"], index=0)

        if st.button("Rewrite"):
            try:
                res = requests.post(f"{BACKEND_URL}/ai/rewrite_description", json={
                    "text": txt, "audience": audience, "tone": tone, "length": length
                }, timeout=60)
                res.raise_for_status()
                out = res.json().get("rewrite", "")
                st.markdown("#### ✍️ Rewritten")
                st.write(out)
            except Exception as e:
                st.error(f"Request failed: {e}")
