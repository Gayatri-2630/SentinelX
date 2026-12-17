"""Small curated corpus, CPU TF-IDF fallback and optional dense reranking."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parents[3]
CORPUS=Path(__file__).with_name("knowledge.json")
CACHE=ROOT/"data/rag"
@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    source: str
    text: str

def load_corpus(path=CORPUS):
    docs=[Passage(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
    if not docs or len({d.id for d in docs})!=len(docs):
        raise ValueError("Invalid knowledge corpus")
    if any(not (ROOT/d.source).is_file() for d in docs):
        raise ValueError("Missing cited source file")
    return docs

def normalize_rows(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not np.isfinite(a).all() or not a.shape[1]:
        raise ValueError("Invalid embedding matrix")
    norms=np.linalg.norm(a,axis=1)
    if (norms<=0).any():
        raise ValueError("Empty embedding")
    return a/norms[:,None]

class Retriever:
    def __init__(self, docs=None, provider=None, cache_dir=CACHE):
        self.docs=load_corpus() if docs is None else list(docs)
        self.provider=provider
        self.cache_dir=Path(cache_dir)
        self.texts=[d.title+" "+d.text for d in self.docs]
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words="english",sublinear_tf=True)
        self.matrix=self.vectorizer.fit_transform(self.texts)
        self.dense=None

    def _document_vectors(self):
        if self.dense is not None:
            return self.dense
        # Cache by all passage text, model and algorithm version; never store keys.
        digest=hashlib.sha256(json.dumps(["v1",self.provider.embedding_model,self.texts],
                                        ensure_ascii=False).encode()).hexdigest()
        path=self.cache_dir/(digest+".json")
        try:
            cached=normalize_rows(json.loads(path.read_text(encoding="utf-8")))
            if len(cached)==len(self.docs):
                self.dense=cached
                return cached
        except (OSError,ValueError,TypeError):
            pass
        vectors=normalize_rows(self.provider.embed(self.texts,"RETRIEVAL_DOCUMENT"))
        if len(vectors)!=len(self.docs):
            raise ValueError("Embedding count mismatch")
        self.dense=vectors
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(vectors.tolist(),allow_nan=False),encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass  # Optional cache must not prevent answering.
        return vectors

    def search(self, query, k=3, domain=None):
        if not isinstance(query,str) or not query.strip() or len(query)>1200:
            raise ValueError("Question must have 1–1200 characters")
        if not 1<=k<=5:
            raise ValueError("k must be between 1 and 5")
        q=self.vectorizer.transform([query])
        lexical=(self.matrix@q.T).toarray().ravel()
        if domain not in (None,"engine","battery"):
            raise ValueError("Invalid retrieval domain")
        allowed=np.array([domain is None or d.id.startswith(domain+"-") for d in self.docs])
        lexical[~allowed]=0.0
        # A conservative lexical gate protects against remote embedding
        # matches to totally unsupported topics; not a calibrated confidence.
        if lexical.max()<0.075:
            return [],"tfidf",None
        scores=lexical.copy()
        mode="tfidf"
        failure=None
        if self.provider is not None:
            try:
                dense=self._document_vectors()
                qv=normalize_rows(self.provider.embed([query],"RETRIEVAL_QUERY"))
                if len(qv)!=1 or qv.shape[1]!=dense.shape[1]:
                    raise ValueError("Embedding dimension mismatch")
                # Lexical plus semantic cosine, with the lexical gate retained.
                scores=.5*lexical+.5*(dense@qv[0])
                mode="hybrid"
            except Exception:
                failure="embedding_unavailable"
        # Require actual lexical support for each returned passage.
        order=np.argsort(-scores,kind="stable")
        chosen=[(self.docs[j],float(scores[j])) for j in order if allowed[j] and lexical[j]>=max(0.035,0.45*float(lexical.max()))][:k]
        return chosen,mode,failure
