"""Same knowledge base through LlamaIndex, for comparison with genai/rag.py.
Needs: llama-index, llama-index-embeddings-huggingface, llama-index-llms-ollama and a running Ollama."""
import sys
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import config as C
from genai.agent import MODEL, OLLAMA
from genai.rag import MODEL as EMBED

Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED)
Settings.llm = Ollama(model=MODEL, base_url=OLLAMA, request_timeout=180)
engine = VectorStoreIndex.from_documents(SimpleDirectoryReader(str(C.ROOT / "knowledge")).load_data()).as_query_engine()
print(engine.query(" ".join(sys.argv[1:]) or "What is very heavy rainfall?"))
