
import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import (
    API_URL,
    get_kpis
)


st.set_page_config(
    page_title="Business Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Business Dashboard")

st.caption(
    "Historical Olist business performance | BRL"
)


@st.cache_data(ttl=300)
def load_dashboard():

    response = httpx.get(
        f"{API_URL}/api/dashboard",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


try:

    kpis = get_kpis()

    data = load_dashboard()

except Exception as exc:

    st.error(str(exc))

    st.stop()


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

st.divider()

monthly = pd.DataFrame(data["monthly"])

monthly["month"] = pd.to_datetime(
    monthly["month"]
)

monthly["gmv"] = pd.to_numeric(
    monthly["gmv"]
)

fig = px.line(
    monthly,
    x="month",
    y="gmv",
    markers=True,
    title="Monthly GMV Trend"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

fig = px.bar(
    monthly,
    x="month",
    y="total_orders",
    title="Monthly Order Volume"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

c1, c2 = st.columns(2)

with c1:

    categories = pd.DataFrame(
        data["categories"]
    )

    categories["gmv"] = pd.to_numeric(
        categories["gmv"]
    )

    fig = px.bar(
        categories,
        x="gmv",
        y="category",
        orientation="h",
        title="Top Product Categories"
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with c2:

    regions = pd.DataFrame(
        data["regions"]
    )

    regions["gmv"] = pd.to_numeric(
        regions["gmv"]
    )

    fig = px.bar(
        regions,
        x="customer_state",
        y="gmv",
        title="Top Customer Regions"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with st.expander("Monthly Business Data"):

    st.dataframe(
        monthly,
        use_container_width=True
    )
