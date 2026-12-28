This project develops a curriculum-focused AI Tutor that answers student questions using the NCERT 
Class 8 Science textbook. The system applies Retrieval-Augmented Generation (RAG): it extracts and 
cleans textbook text, divides it into chunks, converts the chunks into embeddings using Sentence 
Transformers, retrieves relevant passages with FAISS, and sends the retrieved context to Google's 
Gemini API to generate a concise answer. A Streamlit chat interface provides an accessible way to ask 
questions and review retrieved source information. The evaluation plan uses ten test questions, 
BLEU and ROUGE-L text-overlap metrics, and human review. Actual scores should be inserted after 
the evaluation run; this report does not assume or invent performance results. 
