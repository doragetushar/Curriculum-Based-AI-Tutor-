# ============================================================
# STREAMLIT AI TUTOR
# NCERT CLASS 8 SCIENCE
# ============================================================

import streamlit as st

from ai_tutor import rag_answer


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NCERT Class 8 AI Tutor",
    page_icon="📚",
    layout="centered"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 36px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #666666;
        margin-bottom: 25px;
    }

    .source-box {
        background-color: #f5f5f5;
        padding: 10px;
        border-radius: 8px;
        margin-top: 10px;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">📚 NCERT Class 8 Science AI Tutor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions from the NCERT Class 8 Science textbook'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📖 AI Tutor")

    st.write(
        """
        This AI Tutor uses:

        • NCERT Class 8 Science  
        • Sentence Transformers  
        • FAISS semantic search  
        • Google Gemini  
        • Retrieval-Augmented Generation (RAG)
        """
    )

    st.divider()

    st.subheader("Example Questions")

    st.write(
        "• What is friction?"
    )

    st.write(
        "• What is adolescence?"
    )

    st.write(
        "• How is sound produced?"
    )

    st.write(
        "• What is an earthquake?"
    )

    st.divider()

    if st.button(
        "🗑️ Clear Chat"
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        # Show sources for assistant messages
        if (
            message["role"] == "assistant"
            and "sources" in message
        ):

            sources = message["sources"]

            if sources:

                st.markdown(
                    "**📖 Textbook Sources**"
                )

                for source in sources:

                    st.markdown(
                        f"""
                        <div class="source-box">
                        <b>Chapter:</b>
                        {source['chapter']}
                        <br>
                        <b>PDF Page:</b>
                        {source['page']}
                        <br>
                        <b>Retrieval Score:</b>
                        {source['score']:.3f}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask a Class 8 Science question..."
)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if question:

    # ----------------------------------------
    # Add user message
    # ----------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )


    # Display user question

    with st.chat_message(
        "user"
    ):

        st.markdown(
            question
        )


    # ----------------------------------------
    # Generate AI answer
    # ----------------------------------------

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Searching the NCERT textbook..."
        ):

            try:

                result = rag_answer(
                    question
                )

                answer = result[
                    "answer"
                ]

                sources = result[
                    "citations"
                ]


                # ----------------------------
                # Display answer
                # ----------------------------

                st.markdown(
                    answer
                )


                # ----------------------------
                # Display sources
                # ----------------------------

                if sources:

                    st.markdown(
                        "**📖 Textbook Sources**"
                    )

                    for source in sources:

                        st.markdown(
                            f"""
                            <div class="source-box">
                            <b>Chapter:</b>
                            {source['chapter']}
                            <br>
                            <b>PDF Page:</b>
                            {source['page']}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )


                # ----------------------------
                # Save assistant message
                # ----------------------------

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    }
                )


            except Exception as e:

                error_message = (
                    "Sorry, something went wrong.\n\n"
                    f"Error: {str(e)}"
                )

                st.error(
                    error_message
                )
