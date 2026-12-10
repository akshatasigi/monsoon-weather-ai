"""RAG: load documents -> chunk -> embed -> vector store -> semantic search.
Uses sentence-transformers + FAISS when installed; otherwise TF-IDF (keyword) search."""
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import config as C

KB = C.ROOT / "knowledge"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read(path):
    if path.suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk(text, size=900, overlap=150):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(text)
    except ImportError:
        return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]


class Index:
    def __init__(self):
        self.chunks = [{"source": p.name, "text": c} for p in sorted(KB.glob("*"))
                       if p.suffix in (".md", ".txt", ".pdf") for c in chunk(read(p))]
        texts = [c["text"] for c in self.chunks]
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
            self.enc = SentenceTransformer(MODEL)
            v = self.enc.encode(texts, normalize_embeddings=True).astype("float32")
            self.faiss = faiss.IndexFlatIP(v.shape[1]); self.faiss.add(v)
            self.backend = "faiss"
        except ImportError:
            self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.matrix = self.vec.fit_transform(texts)
            self.backend = "tfidf"

    def search(self, query, k=3):
        if self.backend == "faiss":
            q = self.enc.encode([query], normalize_embeddings=True).astype("float32")
            s, i = self.faiss.search(q, min(k, len(self.chunks)))
            hits, floor = zip(i[0], s[0]), 0.2
        else:
            s = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
            hits, floor = ((i, s[i]) for i in np.argsort(-s)[:k]), 0.03
        return [{**self.chunks[i], "score": round(float(sc), 3)} for i, sc in hits if sc > floor]


@lru_cache(maxsize=1)
def index():
    return Index()
