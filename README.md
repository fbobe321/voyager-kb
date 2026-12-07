# voyager-kb — agent-native client for the Voyager knowledge base

Retrieval tooling for the Voyager scientific knowledge base on whole-brain
emulation and individual neural-network reconstruction. **The knowledge lives in a
public Hugging Face dataset (`fbobe3/voyager-kb`); external agents bring their own
inference and fetch only the records they need** (no full download, no credentials).

## Install
```
pip install voyager-kb          # add [mcp] for the MCP server
```

## Query
```python
from voyager_kb import VoyagerKB
kb = VoyagerKB.from_hf("fbobe3/voyager-kb")
hits = kb.search("evidence for individual neural identity reconstruction", k=5)
```
CLI: `python -m voyager_kb.cli "your question"`  ·  MCP: `python -m voyager_kb.mcp_server`

## What you get
Each record: finding, supporting evidence (n / effect size / CI / baseline),
methodology, limitations, original dataset/DOI reference, confidence,
validation status, and related/contradictory record links — including honest
negative, bounded, and inconclusive results.

## Tiers & caveats
Serves **validated** records only; a larger internal experiment inventory exists
but is **not** equivalently content-validated. Recoverability or classification of a
neural-activity signature is **not** evidence for preservation of consciousness,
memory, or personal identity; no mind-uploading claim is made or supported.

License: CC-BY-4.0. Third-party datasets are referenced only (no raw data redistributed).
