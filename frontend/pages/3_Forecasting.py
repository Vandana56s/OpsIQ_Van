
import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import API_URL


st.set_page_config(
    page_title="Demand Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Demand Forecasting")

st.info(
    "Forecasts are generated from historical "
    "data ending in August 2018. "
    "These are not current demand predictions."
)

horizon = st.slider(
    "Forecast horizon (days)",
    min_value=1,
    max_value=30,
    value=7
)

if st.button(
    "Generate Forecast",
    type="primary"
):

    with st.spinner("Generating forecast..."):

        try:

            response = httpx.get(
                f"{API_URL}/api/forecast",
                params={"horizon": horizon},
                timeout=120
            )

            response.raise_for_status()

            st.session_state.forecast_result = (
                response.json()
            )

        except Exception as exc:

            st.error(str(exc))


result = st.session_state.get(
    "forecast_result"
)

if result:

    c1, c2 = st.columns(2)

    c1.metric(
        "Predicted total orders",
        f"{result['total_predicted_orders']:,.0f}"
    )

    c2.metric(
        "Average daily orders",
        f"{result['average_daily_orders']:,.1f}"
    )

    st.caption(
        f"Forecast period: "
        f"{result['forecast_start']} to "
        f"{result['forecast_end']}"
    )

    df = pd.DataFrame(
        result["daily_forecast"]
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
                "prediction",
                "forecast",
                "predicted_demand"
            ]
            if c in df.columns
        ),
        None
    )

    if date_col and value_col:

        df[value_col] = pd.to_numeric(
            df[value_col]
        )

        fig = px.line(
            df,
            x=date_col,
            y=value_col,
            markers=True,
            title="Predicted Daily Demand"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Daily Forecast")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.download_button(
        "Download Forecast CSV",
        data=df.to_csv(index=False),
        file_name="demand_forecast.csv",
        mime="text/csv"
    )

    if result.get("warning"):

        st.warning(result["warning"])

    with st.expander("Model Details"):

        st.json(result.get("metadata", {}))
