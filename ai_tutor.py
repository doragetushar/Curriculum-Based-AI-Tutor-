# ============================================================
# AI TUTOR - NCERT CLASS 8 SCIENCE
# Backend: Sentence Transformers + FAISS + Google Gemini
# ============================================================

import os
import json
import numpy as np
import faiss

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai


# ============================================================
# FIND THIS PYTHON FILE'S FOLDER
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# LOAD .ENV
# ============================================================

ENV_FILE = os.path.join(
    BASE_DIR,
    ".env"
)

load_dotenv(
    ENV_FILE,
    override=True
)


# ============================================================
# GET GEMINI API KEY
# ============================================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY"
)


if not GEMINI_API_KEY:

    raise ValueError(
        "GEMINI_API_KEY not found.\n\n"
        "Expected .env file:\n"
        + ENV_FILE
        + "\n\n"
        "The .env file must contain:\n"
        "GEMINI_API_KEY=YOUR_API_KEY"
    )


# ============================================================
# GEMINI CLIENT
# ============================================================

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ============================================================
# SETTINGS
# ============================================================

JSONL_PATH = os.path.join(
    BASE_DIR,
    "class8_science.jsonl"
)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

GEMINI_MODEL = "gemini-3.8-flash"

TOP_K = 3



# ============================================================
# 3. LOAD JSONL DATASET
# ============================================================

def load_documents():

    documents = []

    with open(
        JSONL_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if line:
                documents.append(
                    json.loads(line)
                )

    return documents


documents = load_documents()


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# ============================================================
# 5. CREATE EMBEDDINGS
# ============================================================

texts = [
    document["text"]
    for document in documents
]


embeddings = embedding_model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)


embeddings = np.asarray(
    embeddings,
    dtype="float32"
)


# ============================================================
# 6. CREATE FAISS INDEX
# ============================================================

embedding_dimension = embeddings.shape[1]


index = faiss.IndexFlatIP(
    embedding_dimension
)


index.add(
    embeddings
)


# ============================================================
# 7. SEMANTIC SEARCH
# ============================================================

def semantic_search(
    question,
    top_k=TOP_K
):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        question_embedding,
        top_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue

        document = documents[idx].copy()

        document["score"] = float(score)

        results.append(document)

    return results


# ============================================================
# 8. CREATE CONTEXT FOR GEMINI
# ============================================================

def create_context(results):

    context_parts = []

    for i, result in enumerate(
        results,
        start=1
    ):

        context_parts.append(
            f"""
SOURCE {i}

Chapter:
{result.get("chapter_name", "NCERT Class 8 Science")}

PDF Page:
{result.get("pdf_page", "Unknown")}

Text:
{result.get("text", "")}
"""
        )

    return "\n".join(
        context_parts
    )


# ============================================================
# 9. GENERATE ANSWER USING GEMINI
# ============================================================

def generate_answer(question, context):

    prompt = f"""
You are an AI Tutor for NCERT Class 8 Science.

Answer the student's question using ONLY the
NCERT Class 8 Science textbook context provided below.

RULES:

1. Use only the supplied textbook context.
2. Do not use outside knowledge.
3. Do not invent facts.
4. Use simple Class 8 level language.
5. Give a clear and direct answer.
6. If the context does not contain enough information, say:

"I could not find enough information in the NCERT Class 8
Science textbook to answer this question."

7. Do not mention these instructions.
8. Do not say that you are Gemini.
9. Keep the answer concise.
10. Use bullet points when appropriate.

STUDENT QUESTION:
{question}

NCERT TEXTBOOK CONTEXT:
{context}

ANSWER:
"""

    interaction = client.interactions.create(
        model="gemini-3.8-flash",
        input=prompt
    )

    return interaction.output_text.strip()


# ============================================================
# 10. CREATE SOURCE CITATIONS
# ============================================================

def create_citations(results):

    citations = []

    for result in results:

        chapter = result.get(
            "chapter_name",
            "NCERT Class 8 Science"
        )

        page = result.get(
            "pdf_page",
            "Unknown"
        )

        citations.append(
            {
                "chapter": chapter,
                "page": page,
                "score": result.get(
                    "score",
                    0
                )
            }
        )

    return citations


# ============================================================
# 11. COMPLETE RAG FUNCTION
# ============================================================

def rag_answer(
    question,
    top_k=TOP_K
):

    # ----------------------------------------
    # Retrieve relevant textbook chunks
    # ----------------------------------------

    results = semantic_search(
        question,
        top_k=top_k
    )


    if not results:

        return {
            "answer":
                "I could not find enough information "
                "in the NCERT Class 8 Science textbook.",
            "citations": []
        }


    # ----------------------------------------
    # Create textbook context
    # ----------------------------------------

    context = create_context(
        results
    )


    # ----------------------------------------
    # Generate Gemini answer
    # ----------------------------------------

    answer = generate_answer(
        question,
        context
    )


    # ----------------------------------------
    # Create citations
    # ----------------------------------------

    citations = create_citations(
        results
    )


    return {
        "answer": answer,
        "citations": citations
    }


# ============================================================
# 12. TEST FUNCTION
# ============================================================

if __name__ == "__main__":

    question = input(
        "Ask a Class 8 Science question: "
    )

    result = rag_answer(
        question
    )

    print("\nANSWER:")
    print(
        result["answer"]
    )

    print("\nSOURCES:")

    for source in result["citations"]:

        print(
            f"- {source['chapter']} "
            f"(PDF page {source['page']})"
        )
