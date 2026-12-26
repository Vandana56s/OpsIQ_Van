
from datetime import date

import streamlit as st

from frontend.api_client import ask_agent


st.set_page_config(
    page_title="Root Cause Analysis",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Root Cause Analysis")

st.caption(
    "Investigate historical business changes."
)

target_date = st.date_input(
    "Analysis date",
    value=date(2018, 7, 12),
    min_value=date(2017, 2, 1),
    max_value=date(2018, 8, 21)
)

metric = st.selectbox(
    "Business metric",
    [
        "GMV",
        "Order volume",
        "Cancellation rate",
        "Average order value"
    ]
)

question = (
    f"Explain the changes in {metric} "
    f"on {target_date}."
)

if st.button(
    "Analyze Business Performance",
    type="primary"
):

    with st.spinner("Investigating drivers..."):

        try:

            result = ask_agent(
                question,
                target_date=target_date
            )

            if result.get("route") != "RCA":

                st.warning(
                    "The question was not routed to RCA."
                )

            st.markdown(
                result.get("answer", "")
            )

            data = result.get("result", {})

            evidence = data.get(
                "selected_evidence", []
            )

            if evidence:

                st.subheader("Supporting Evidence")

                for item in evidence:

                    st.write(
                        item.get("statement", item)
                    )

            with st.expander("Technical Details"):

                st.json(result)

        except Exception as exc:

            st.error(str(exc))
