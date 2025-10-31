# rag/embeddings_grok.py
from langchain_openai import OpenAIEmbeddings
import openai
import os

class GrokEmbeddings(OpenAIEmbeddings):
    def __init__(self):
        api_key = os.getenv("GROK_API_KEY")
        openai.api_key = api_key
        openai.base_url = "https://api.x.ai/v1"
        super().__init__(model="text-embedding-3-small")  # any model name works