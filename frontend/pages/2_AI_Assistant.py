
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


API_URL = os.getenv(
    "OPSIQ_API_URL",
    "http://127.0.0.1:8000"
)


st.set_page_config(
    page_title="OpsIQ",
    page_icon="📊",
    layout="wide"
)


st.title("📊 OpsIQ")

st.caption(
    "Agentic AI Business Intelligence "
    "& Decision Support Platform"
)

st.info(
    "Historical demonstration using the "
    "Brazilian Olist e-commerce dataset "
    "(2016–2018). Not live business data."
)


# ---------------------------
# API functions
# ---------------------------

@st.cache_data(ttl=300)
def load_kpis():

    response = httpx.get(
        f"{API_URL}/api/kpis",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def ask_agent(question, target_date, horizon):

    response = httpx.post(
        f"{API_URL}/api/chat",

        json={
            "question": question,
            "target_date": (
                str(target_date)
                if target_date
                else None
            ),
            "horizon_days": horizon
        },

        timeout=300
    )

    response.raise_for_status()

    return response.json()


# ---------------------------
# Sidebar
# ---------------------------

with st.sidebar:

    st.header("Settings")

    horizon = st.slider(
        "Forecast horizon (days)",
        min_value=1,
        max_value=30,
        value=7
    )

    target_date = st.date_input(
        "RCA analysis date",
        value=None
    )

    st.caption(
        "For RCA questions, provide a "
        "historical date or include an "
        "ISO date in your question."
    )

    st.divider()

    st.subheader("Example questions")

    st.markdown("""
    - What is the total GMV?
    - Which five product categories have
      the highest GMV?
    - Forecast demand
    - Why did GMV decline on 2018-07-12?
    - How is cancellation rate defined?
    """)

    if st.button("Clear conversation"):

        st.session_state.messages = []

        st.rerun()


# ---------------------------
# KPI dashboard
# ---------------------------

st.subheader("Business overview")

try:

    kpis = load_kpis()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total orders",
        f"{kpis['total_orders']:,}"
    )

    c2.metric(
        "Total GMV",
        f"R$ {kpis['total_gmv']:,.2f}"
    )

    c3.metric(
        "Average order value",
        f"R$ {kpis['average_order_value']:,.2f}"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Delivered orders",
        f"{kpis['delivered_orders']:,}"
    )

    c5.metric(
        "Cancellation rate",
        f"{kpis['cancellation_rate']:.2f}%"
    )

    c6.metric(
        "Average delivery time",
        f"{kpis['average_delivery_days']:.2f} days"
    )

except Exception:

    st.warning(
        "Dashboard unavailable. "
        "Make sure FastAPI is running."
    )


# ---------------------------
# Render agent responses
# ---------------------------

def render_response(response):

    route = response.get("route", "UNKNOWN")

    status = response.get("status", "unknown")

    st.caption(
        f"Tool: {route} | Status: {status} | "
        f"Latency: "
        f"{response.get('execution_time_ms', 0):.0f} ms"
    )

    st.markdown(
        response.get(
            "answer",
            "No answer available."
        )
    )

    result = response.get("result") or {}

    if route == "SQL" and status == "success":

        data = result.get("result", {})

        if data.get("columns"):

            df = pd.DataFrame(
                data["rows"],
                columns=data["columns"]
            )

            st.dataframe(
                df,
                use_container_width=True
            )

        if result.get("sql"):

            with st.expander("Generated SQL"):

                st.code(
                    result["sql"],
                    language="sql"
                )

        st.caption(
            "Generation method: "
            + str(
                result.get(
                    "generation_method",
                    "Not recorded"
                )
            )
        )

    elif route == "FORECAST":

        forecast = result.get("daily_forecast")

        if forecast:

            df = pd.DataFrame(forecast)

            st.dataframe(
                df,
                use_container_width=True
            )

            date_col = next(
                (
                    c for c in [
                        "date",
                        "forecast_date",
                        "demand_date"
                    ]
                    if c in df.columns
                ),
                None
            )

            value_col = next(
                (
                    c for c in [
                        "predicted_orders",
                        "forecast",
                        "prediction",
                        "predicted_demand"
                    ]
                    if c in df.columns
                ),
                None
            )

            if date_col and value_col:

                fig = px.line(
                    df,
                    x=date_col,
                    y=value_col,
                    markers=True,
                    title="Historical demand forecast"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        if result.get("warning"):

            st.warning(result["warning"])

    elif route == "RAG":

        citations = result.get("citations", [])

        if citations:

            with st.expander("Retrieved evidence"):

                for source in citations:

                    st.markdown(
                        f"**{source['document_title']}**"
                    )

                    st.caption(
                        source["source_path"]
                    )

                    st.write(source["content"])

                    st.divider()

    elif route == "RCA":

        evidence = result.get(
            "selected_evidence", []
        )

        if evidence:

            with st.expander("Business evidence"):

                st.json(evidence)

    if result:

        with st.expander("Technical response"):

            st.json(result)


# ---------------------------
# Chat interface
# ---------------------------

st.divider()

st.subheader("AI Business Assistant")

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            render_response(message["content"])


question = st.chat_input(
    "Ask a business question..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Analyzing your question..."):

            try:

                response = ask_agent(
                    question,
                    target_date,
                    horizon
                )

            except Exception:

                response = {
                    "status": "error",
                    "route": "UNKNOWN",
                    "answer": (
                        "Unable to complete the request. "
                        "Check FastAPI and Ollama."
                    )
                }

        render_response(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
