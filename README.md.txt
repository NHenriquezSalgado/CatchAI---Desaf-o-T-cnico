README.md

PDF Copilot — Local

A conversational assistant that lets you upload up to 5 PDFs and ask natural language questions about their content.
The system processes documents locally (no external APIs), extracts their text, splits into chunks, embeds them, and retrieves the most relevant passages to provide contextual answers with citations.

Built as part of the CatchAI Technical Challenge.

⸻

How to Run

1. Prerequisites
	•	Python 3.10+
	•	Ollama installed locally with models such as Mistral or Llama3
	•	Recommended: 8 GB+ RAM

2. Install dependencies

pip install -r requirements.txt

3. Start Ollama server

ollama serve

4. Run the app

streamlit run app.py

5. Usage
	•	Upload up to 5 PDF files (max ~200 MB each).
	•	Click Process documents → text is extracted, chunked, and embedded into ChromaDB.
	•	Ask your question in the chat box.
	•	Answers include inline citations with file name and page number.

⸻

System Architecture

flowchart TD
    A[PDF Upload] --> B[Text Extraction (PyPDF)]
    B --> C[Chunking (Recursive Splitter)]
    C --> D[Embeddings (OllamaEmbeddings)]
    D --> E[Vector Store (ChromaDB)]
    E --> F[Retriever]
    F --> G[LLM (Mistral / Llama3 via Ollama)]
    G --> H[Streamlit UI: Q&A with Citations]

Components:
	•	Frontend/UI: Streamlit (simple, interactive, browser-based)
	•	Document Processing: PyPDF + RecursiveCharacterTextSplitter
	•	Vector Store: Chroma (persistent local database)
	•	LLM: Mistral-7B or Llama3 via Ollama, running fully local
	•	Orchestration: LangChain for chaining embeddings, retrieval, and LLM calls

⸻

Technical Choices
	•	Streamlit → Quick and user-friendly way to build a local UI.
	•	LangChain → Orchestrates documents, embeddings, and queries in a structured way.
	•	Ollama → Runs LLMs locally (Mistral/Llama3), ensuring privacy and avoiding API costs.
	•	ChromaDB → Lightweight, persistent vector store.
	•	RecursiveCharacterTextSplitter → Keeps chunks coherent while balancing length and overlap.

These choices prioritize local deployment, transparency, and extensibility.

⸻

Conversational Flow
	1.	Upload PDFs (up to 5).
	2.	Extract + Chunk → PDFs split into ~800-character chunks with overlap.
	3.	Embed + Store → chunks embedded using nomic-embed-text and saved into Chroma.
	4.	Retrieve Context → top-k relevant chunks fetched (default k=2).
	5.	LLM Response → question + retrieved context passed to Mistral/Llama3.
	6.	Answer Displayed → concise response shown in Streamlit with inline citations.

⸻

Challenges and Solutions
	•	Slow inference on local hardware
Initial runs with large chunks and high token outputs took several minutes.
Solution: optimized chunk size/overlap (800/200), reduced max_tokens, and enabled streaming.
	•	Accurate page referencing
Default chunking lost page information.
Solution: implemented a page_ref mapping function to link chunks back to their page ranges.
	•	Memory constraints on Mac M2 with 8 GB RAM
Running Mistral-7B locally strained VRAM.
Solution: offloaded layers efficiently to Metal GPU, enabled low VRAM mode.

⸻

Limitations
	•	Only supports PDFs with extractable text (OCR not implemented).
	•	Response time is ~30–60 seconds on Mistral-7B, Mac M2, 8 GB RAM.
	•	Context window limited to 4096 tokens.
	•	Currently supports only Q&A (no summarization, comparisons, or topic classification).
	•	Not containerized (runs locally via Streamlit).

⸻

Roadmap / Future Improvements
	•	Add summarization of individual documents.
	•	Implement cross-document comparison features.
	•	Add topic classification and clustering.
	•	Support OCR for scanned/image PDFs.
	•	Containerize with Docker + docker-compose for simpler deployment.
	•	Optimize performance with quantized models or smaller LLMs.

⸻

Conclusion

This project demonstrates a local conversational PDF assistant built with LangChain, Ollama, Chroma, and Streamlit.
It satisfies all minimum requirements, provides a clear and extensible architecture, and establishes a foundation for further enhancements such as summarization and comparison.

