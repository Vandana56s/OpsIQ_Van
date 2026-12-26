
import streamlit as st

from frontend.api_client import ask_agent


st.set_page_config(
    page_title="Knowledge Base",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Business Knowledge Base")

st.caption(
    "Semantic retrieval and grounded answers "
    "using FastEmbed and FAISS."
)

example = st.selectbox(
    "Example questions",
    [
        "How is cancellation rate defined?",
        "How is GMV calculated?",
        "What is the forecasting methodology?",
        "What is the cancellation escalation policy?",
        "How does OpsIQ prevent hallucinations?"
    ]
)

question = st.text_area(
    "Ask a knowledge question",
    value=example
)

if st.button(
    "Search Knowledge Base",
    type="primary"
):

    with st.spinner("Retrieving evidence..."):

        try:

            response = ask_agent(question)

            if response.get("route") != "RAG":

                st.warning(
                    "The question was not routed to RAG."
                )

            st.markdown(
                response.get("answer", "")
            )

            result = response.get("result", {})

            citations = result.get(
                "citations", []
            )

            st.subheader("Supporting Sources")

            for source in citations:

                with st.expander(
                    source["document_title"]
                    + " — "
                    + source["section_title"]
                ):

                    st.caption(
                        source["source_path"]
                    )

                    st.write(
                        source["content"]
                    )

                    st.caption(
                        "Similarity: "
                        f"{source['similarity_score']:.3f}"
                    )

            with st.expander("Technical Details"):

                st.json(response)

        except Exception as exc:

            st.error(str(exc))
