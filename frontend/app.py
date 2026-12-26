
import streamlit as st

from frontend.api_client import check_health


st.set_page_config(
    page_title="OpsIQ",
    page_icon="📊",
    layout="wide"
)

st.title("📊 OpsIQ")

st.subheader(
    "Agentic AI Business Intelligence "
    "& Decision Support Platform"
)

st.caption(
    "Developed by Vandana Sharma"
)

if check_health():

    st.success("Backend connected")

else:

    st.error("Backend unavailable")

st.info(
    "Historical demonstration using the "
    "Brazilian Olist e-commerce dataset "
    "(2016–2018)."
)

st.divider()

st.header("Explore OpsIQ")

c1, c2 = st.columns(2)

with c1:

    st.subheader("📊 Business Dashboard")

    st.write(
        "Explore business KPIs, monthly "
        "trends and category performance."
    )

    st.page_link(
        "pages/1_Dashboard.py",
        label="Open Dashboard"
    )

    st.subheader("📈 Demand Forecasting")

    st.write(
        "Generate historical demand forecasts "
        "using machine learning."
    )

    st.page_link(
        "pages/3_Forecasting.py",
        label="Open Forecasting"
    )

    st.subheader("📚 Knowledge Base")

    st.write(
        "Retrieve grounded answers from "
        "business knowledge documents."
    )

    st.page_link(
        "pages/5_Knowledge_Base.py",
        label="Open Knowledge Base"
    )

with c2:

    st.subheader("🤖 AI Assistant")

    st.write(
        "Ask natural-language business questions "
        "using the LangGraph workflow."
    )

    st.page_link(
        "pages/2_AI_Assistant.py",
        label="Open AI Assistant"
    )

    st.subheader("🔍 Root Cause Analysis")

    st.write(
        "Investigate business changes and "
        "identify contributing factors."
    )

    st.page_link(
        "pages/4_Root_Cause_Analysis.py",
        label="Open RCA"
    )

st.divider()

st.header("Technology Stack")

st.markdown("""
**Data:** DuckDB, SQL, Pandas

**Machine Learning:** XGBoost, Scikit-learn

**Generative AI:** Qwen 2.5, Ollama

**Orchestration:** LangGraph

**Retrieval:** FastEmbed, FAISS

**Backend:** FastAPI

**Frontend:** Streamlit, Plotly
""")
