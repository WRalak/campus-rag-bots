# rag/ingest.py
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

DATA_DIR = Path("../data")
CHROMA_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")

def load_documents():
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.*",
        loader_cls=PyPDFLoader,   # PDFs
        loader_kwargs={"extract_images": False},
        recursive=True
    )
    # Add CSV loader separately
    docs = loader.load()
    csv_loader = DirectoryLoader(DATA_DIR, glob="**/*.csv", loader_cls=CSVLoader)
    docs += csv_loader.load()
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(docs)

def main():
    docs = load_documents()
    chunks = split_docs(docs)
    print(f"Loaded {len(docs)} docs → {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings()   # works with Grok via custom class (see below)
    vectordb = Chroma.from_documents(
        chunks, embeddings, persist_directory=CHROMA_PATH
    )
    vectordb.persist()
    print(f"Vector DB saved to {CHROMA_PATH}")

if __name__ == "__main__":
    main()