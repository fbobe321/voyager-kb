"""Voyager KB — agent-native retrieval client for the Voyager scientific knowledge base.

The knowledge lives in a public Hugging Face dataset repo; this package is the
retrieval tooling. External agents bring their own inference/compute and fetch only
the records they need.

    from voyager_kb import VoyagerKB
    kb = VoyagerKB.from_hf("fbobe3/voyager-kb")
    for hit in kb.search("evidence for individual neural identity reconstruction", k=5):
        print(hit["record"]["subject"], hit["record"]["source"]["ref"])
"""
from .lib import VoyagerKB, VoyagerKBBuilder, EMBED_MODEL, SCHEMA_VERSION

DEFAULT_REPO = "fbobe3/voyager-kb"
__all__ = ["VoyagerKB", "VoyagerKBBuilder", "EMBED_MODEL", "SCHEMA_VERSION", "DEFAULT_REPO"]
