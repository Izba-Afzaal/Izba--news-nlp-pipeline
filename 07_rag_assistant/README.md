# Stage 07 — Project Knowledge Base RAG Assistant (Pinecone + MiniLM + Gemini)

- **Goal:** Build a grounded Retrieval-Augmented Generation (RAG) Q&A assistant over the complete project knowledge base (`RAG_PROJECT_DOCUMENT.md`) so users can query any pipeline stage, training challenge, or Exp-4 metric with zero hallucination.
- **Chunking & Embeddings:**
  - **Knowledge Base:** `RAG_PROJECT_DOCUMENT.md` (`13,988` chars / `1,716` words across `11` sections)
  - **Strategy:** Section-aware (`##`) + sentence-boundary splitting (`max_chars=750`, `overlap_sentences=1`) → **`26` clean chunks** (avg `674.4` chars)
  - **Embeddings:** L2-normalized **`384-D`** vectors via `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database & Generation:**
  - **Pinecone Serverless Index:** `izba-news-nlp-rag` (`dimension=384`, `metric=cosine`, `namespace=project-docs`)
  - **Retrieval + LLM:** Top-`4` cosine similarity search → grounded generation via Google Gemini + Gradio Chat UI (`share=True`)
- **Run in Google Colab:**
  1. Upload `rag_pinecone_colab.ipynb` to Google Colab.
  2. Provide `PINECONE_API_KEY` and `GEMINI_API_KEY`.
  3. Upload `RAG_PROJECT_DOCUMENT.md` when prompted in Cell 3 and run all cells.
