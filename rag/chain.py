# rag/chain.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# ---------- Prompt (EN + Swahili fallback) ----------
template = """You are **CampusBot**, a helpful AI assistant for students at Mombasa Campus.
Answer in **Swahili** if the question is in Swahili, otherwise in **English**.
Use only the retrieved context. If unsure, say "Samahani, sijui. Tafadhali wasiliana na ofisi."

Context:
{context}

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# ---------- LLM ----------
llm = ChatOpenAI(
    model=os.getenv("GROK_MODEL", "gpt-4o-mini"),
    temperature=0.2,
    api_key=os.getenv("GROK_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url="https://api.x.ai/v1" if os.getenv("GROK_API_KEY") else None
)

# ---------- Vector Store ----------
embeddings = OpenAIEmbeddings()
db = Chroma(persist_directory=os.getenv("CHROMA_DB_PATH"), embedding_function=embeddings)

retriever = db.as_retriever(search_kwargs={"k": 4})

# ---------- RAG Chain ----------
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def answer_question(question: str) -> str:
    return rag_chain.invoke(question)