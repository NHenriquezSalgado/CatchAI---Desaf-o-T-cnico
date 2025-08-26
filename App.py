#import modules
import streamlit as st
import shutil, os
from pypdf import PdfReader
from langchain.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.schema import SystemMessage, HumanMessage

#general functions
def read_pdf(file, filename): #read pdf into whole text, splitted into pages by \n\n
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        pages.append(t)
    full_text = "\n\n".join(pages)
    page_starts = [] #marks at which character the pages starts
    pos = 0
    for i, t in enumerate(pages):
        page_starts.append((i+1, pos)) 
        pos += len(t) + 2 
    return Document(page_content=full_text,
        metadata={"source": filename, "page_starts": page_starts}) 

def page_ref(page_starts, span_start, span_end): #for accurately reference page(s)
    pages = [p for p, _ in page_starts]
    starts = [s for _, s in page_starts]

    first_idx = max(i for i, s in enumerate(starts) if s <= span_start)
    next_idx = max(i for i, s in enumerate(starts) if s <= span_end-1) #find page of appearance of chunk start and end

    p1 = pages[first_idx]
    p2 = pages[next_idx]
    return str(p1) if p1==p2 else f"{p1}-{p2}"

def make_clean_chunks(docs, chunks): #refining chunks metadata to only include the referenced page(s)
    full_by_src   = {d.metadata["source"]: d.page_content for d in docs}
    starts_by_src = {d.metadata["source"]: d.metadata["page_starts"] for d in docs}

    clean = []
    for ch in chunks:
        src = ch.metadata["source"]
        full_text   = full_by_src[src]
        page_starts = starts_by_src[src]

        i = full_text.find(ch.page_content)
        p_range = page_ref(page_starts, i, i + len(ch.page_content))

        clean.append(Document(
                page_content=ch.page_content,
                metadata={"source": src, "pages": p_range} ))
    return clean
    
#Start of the UI
st.set_page_config(page_title="PDF Copilot (Local)", layout="wide") 
st.title("🧠 PDF Copilot — Local")
st.caption("Upload up to 5 PDFs, then ask questions. Runs fully local via Ollama.")

#customizable variable as per user choice
model = st.sidebar.selectbox("Model", ["mistral", "llama3"], index=0)
k = st.sidebar.slider("Top-k chunks", 1, 5, 2)
max_tokens = st.sidebar.slider("Max answer tokens", 32, 256, 96, step=32)

if st.sidebar.button("Clear index"):
    if os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
    st.session_state.vs = None
    st.success("Index cleared.")

PERSIST_DIR = ".chroma_store"
EMBED_MODEL = "nomic-embed-text"

#Checking existing vector store
if "vs" not in st.session_state:
    try:
        emb = OllamaEmbeddings(model=EMBED_MODEL)
        st.session_state.vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=emb)
        st.success("Loaded existing index.")
    except Exception:
        st.session_state.vs = None
        st.info("No index yet. Upload PDFs to build one.")

#Pdf upload
uploads = st.file_uploader("Upload up to 5 PDFs", type=["pdf"], accept_multiple_files=True)
if uploads and len(uploads) > 5: #limit to 5 pdf
    st.warning("Up to 5 files are accepted; only the first 5 will be processed.")
    
if st.button("Process documents"):
    if not uploads:
        st.error("Please upload at least one PDF.")
    else:
        docs = []
        for f in uploads[:5]:
            doc = read_pdf(f, f.name)
            if doc.page_content.strip():
                docs.append(doc)
        if not docs:
            st.error("No extractable text found.")
        else:
            #
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800, chunk_overlap=200, separators=["\n\n", "\n", ". ", " "])

            chunks = splitter.split_documents(docs)

            chunks_clean = make_clean_chunks(docs, chunks)

            emb = OllamaEmbeddings(model=EMBED_MODEL)
            vs = Chroma.from_documents(chunks_clean, embedding=emb, persist_directory=PERSIST_DIR)
            vs.persist()
            st.session_state.vs = vs
            st.success(f"Indexed {len(chunks_clean)} chunks. Ready to chat!")

st.divider()
st.subheader("💬 Ask about your PDFs")

query = st.text_input("Your question")

llm = ChatOllama(model=model, temperature=0, streaming=True, 
    model_kwargs={"num_predict": max_tokens, "num_thread": -1, "num_batch": 64}) #num_thread=-1 to ensure max CPU usage. Llama3 and mistral are available

def cite(doc):
    src = doc.metadata.get("source", "?")
    pages = doc.metadata.get("pages")
    return f"[{src} p.{pages}]" if pages else f"[{src}]"

if st.button("Ask") and query:
    if "vs" not in st.session_state or st.session_state.vs is None:
        st.error("No index loaded. Process PDFs first.")
    else:
        retriever = st.session_state.vs.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": 20, "lambda_mult": 0.5})

        with st.spinner("Thinking…"):
            docs = retriever.get_relevant_documents(query)
            if not docs:
                st.write("I couldn't find relevant context in your PDFs for that question.")
                st.stop()
            context = "\n\n".join(f"{cite(d)}\n{' '.join(d.page_content.split())}" for d in docs) #relevant chunks retrieved
            
            system = SystemMessage(content=(
                "Answer using ONLY the provided context. "
                "If the answer is not in the context, say you don't know and suggest what to upload. "
                "Cite sources inline as [filename p.page]. Be concise.")) #system prompts to refine the response
            user = HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
            
            resp = llm([system, user]).content
        st.write(resp)
        with st.expander("Sources"):
            for d in docs:
                st.write(cite(d))
