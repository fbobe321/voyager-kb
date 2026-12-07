#!/usr/bin/env python3
"""Voyager KB retrieval library (becomes the public GitHub package).

Agent-native: an external agent loads this, pulls the small index artifacts from
the Hugging Face dataset repo, embeds its query LOCALLY (its own compute), ranks
with a hybrid semantic+keyword score, and fetches ONLY the matched record bodies
-- never the whole KB.

TIER DISCIPLINE: this library serves ONLY tier="validated" knowledge records (the
10 fully content-validated findings). The 81-experiment matrix is a separate
INTERNAL inventory ("indexed, not content-validated") and is NOT served as
validated knowledge. The manifest records this distinction explicitly.

Build (local, maintainer): VoyagerKBBuilder.build(records_jsonl, out_dir)
Query (agent): kb = VoyagerKB(index_dir); kb.search("...", k=5)
"""
import json, os, re, numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SCHEMA_VERSION = "1.0"


def record_text(r):
    """Text used for embedding + keyword indexing (semantic surface of a record)."""
    parts = [r.get("subject", ""), " ".join(r.get("classification", [])),
             r.get("finding", ""), r.get("supporting_evidence", ""),
             r.get("methodology", ""), r.get("limitations", "")]
    return "\n".join(p for p in parts if p)


def _tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


class VoyagerKBBuilder:
    @staticmethod
    def build(records_jsonl, out_dir, tier="validated"):
        os.makedirs(out_dir, exist_ok=True)
        recs = [json.loads(l) for l in open(records_jsonl) if l.strip()]
        texts = [record_text(r) for r in recs]
        model = _embedder()
        emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype="float32")
        np.save(os.path.join(out_dir, "embeddings.npy"), emb)
        # FAISS cosine (inner product on normalized vectors)
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb)
        faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
        # BM25 corpus (tokenized) for keyword leg
        json.dump([_tokenize(t) for t in texts],
                  open(os.path.join(out_dir, "bm25_corpus.json"), "w"))
        # light metadata for filtering/display (small; downloaded by every agent)
        meta = [{"id": r["id"], "subject": r["subject"], "theme": r.get("classification", []),
                 "evidence_class": r["evidence_class"], "verdict": r.get("verdict", ""),
                 "confidence": r.get("confidence", ""), "validation_status": r.get("validation_status", ""),
                 "dataset": (r.get("source", {}) or {}).get("ref", ""), "license": r.get("license", ""),
                 "record_file": f"records/{r['id']}.json"} for r in recs]
        json.dump(meta, open(os.path.join(out_dir, "metadata.json"), "w"), indent=1)
        # individual record bodies for SELECTIVE fetch (agent pulls only matched ids)
        rdir = os.path.join(out_dir, "records"); os.makedirs(rdir, exist_ok=True)
        for r in recs:
            json.dump(r, open(os.path.join(rdir, f"{r['id']}.json"), "w"), indent=1)
        # capability manifest
        manifest = {
            "name": "voyager-kb", "schema_version": SCHEMA_VERSION,
            "tier": tier,
            "tier_note": ("validated = fully content-validated knowledge records. "
                          "The 81-experiment results matrix is a SEPARATE internal "
                          "inventory (indexed, NOT content-validated) and is not served here."),
            "n_records": len(recs), "embedding_model": EMBED_MODEL,
            "embedding_dim": int(emb.shape[1]), "index_type": "faiss.IndexFlatIP(cosine)",
            "search": "hybrid semantic(MiniLM)+keyword(BM25)", "selective_fetch": True,
            "artifacts": ["manifest.json", "metadata.json", "embeddings.npy",
                          "faiss.index", "bm25_corpus.json", "records/<id>.json"],
            "query_protocol": ("agent downloads manifest+metadata+embeddings+bm25_corpus "
                               "(small), embeds query locally with embedding_model, ranks, "
                               "then fetches only records/<id>.json for the top-k ids"),
            "evidence_classes": ["established-literature", "voyager-finding", "hypothesis", "speculative"],
        }
        json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
        return manifest


class VoyagerKB:
    def __init__(self, index_dir, hf_repo=None, hf_token=None):
        self.dir = index_dir
        self.hf_repo = hf_repo           # if set, record bodies fetched from HF on demand
        self.hf_token = hf_token
        self.bytes_fetched = 0
        self.meta = json.load(open(os.path.join(index_dir, "metadata.json")))
        self.emb = np.load(os.path.join(index_dir, "embeddings.npy"))
        self._corpus = json.load(open(os.path.join(index_dir, "bm25_corpus.json")))
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi(self._corpus)
        self._model = None

    @classmethod
    def from_hf(cls, repo_id, cache_dir=None, token=None):
        """Agent-native entry point: download ONLY the small index artifacts from the
        HF dataset repo (manifest/metadata/embeddings/bm25 ~ tens of KB), then fetch
        record bodies selectively at query time. No full-KB download."""
        from huggingface_hub import hf_hub_download
        import tempfile
        cache_dir = cache_dir or tempfile.mkdtemp(prefix="voyager_kb_")
        total = 0
        for fn in ("manifest.json", "metadata.json", "embeddings.npy", "bm25_corpus.json"):
            p = hf_hub_download(repo_id, fn, repo_type="dataset", local_dir=cache_dir, token=token)
            total += os.path.getsize(p)
        inst = cls(cache_dir, hf_repo=repo_id, hf_token=token)
        inst.bytes_fetched = total
        return inst

    def _load_record(self, record_file):
        if self.hf_repo:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self.hf_repo, record_file, repo_type="dataset",
                                local_dir=self.dir, token=self.hf_token)
            self.bytes_fetched += os.path.getsize(p)
            return json.load(open(p))
        return json.load(open(os.path.join(self.dir, record_file)))

    def _embed(self, q):
        if self._model is None:
            self._model = _embedder()
        return np.asarray(self._model.encode([q], normalize_embeddings=True), dtype="float32")[0]

    def search(self, query, k=5, alpha=0.65, evidence_class=None):
        qv = self._embed(query)
        sem = self.emb @ qv  # cosine (normalized)
        bm = np.asarray(self.bm25.get_scores(_tokenize(query)), dtype="float32")
        def mm(x):
            lo, hi = float(x.min()), float(x.max())
            return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        score = alpha * mm(sem) + (1 - alpha) * mm(bm)
        order = np.argsort(-score)
        out = []
        for i in order:
            m = self.meta[i]
            if evidence_class and m["evidence_class"] != evidence_class:
                continue
            rec = self._load_record(m["record_file"])
            out.append({"score": float(score[i]), "semantic": float(sem[i]),
                        "keyword": float(bm[i]), "record": rec})
            if len(out) >= k:
                break
        return out
