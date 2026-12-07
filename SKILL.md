# Skill: Query the Voyager scientific knowledge base

**When to use:** you need evidence on individual biological neural-network
reconstruction, representational drift, neural identity, synaptic efficacy, or
related whole-brain-emulation questions, and want findings with sources, statistics,
contradictory evidence, and limitations — not prose guesses.

**What it is:** an agent-native knowledge base. The knowledge lives in a public
Hugging Face dataset (`fbobe3/voyager-kb`); you run the retrieval locally with your
own compute and fetch only the records you need (no full download, no credentials).

**Install:** `pip install voyager-kb` (or clone this repo).

**Use (Python):**
```python
from voyager_kb import VoyagerKB
kb = VoyagerKB.from_hf("fbobe3/voyager-kb")      # pulls ~42 KB index
for h in kb.search("What evidence supports reconstruction of individual neural identity "
                    "from incomplete biological measurements?", k=5):
    r = h["record"]
    print(r["id"], r["subject"], "->", r["source"]["ref"])
```

**Use (CLI):** `python -m voyager_kb.cli "your question" -k 5`

**Use (MCP):** `python -m voyager_kb.mcp_server` — exposes tool `voyager_kb_search`.

**Interpreting results (IMPORTANT):**
- Each record has an `evidence_class`: `voyager-finding`, `established-literature`,
  `hypothesis`, or `speculative`. Weight them accordingly.
- Records include honest **negative, bounded, and inconclusive** results and
  `contradicts_ids` links — read the contradictions, don't cherry-pick positives.
- `confidence` and `validation_status` qualify each claim; `limitations` is mandatory reading.
- This KB currently serves a small set of **validated** records. A larger internal
  experiment inventory exists but is **not** equivalently validated and is not served here.
- Recoverability/classification of a neural-activity signature is **NOT** evidence of
  preserved consciousness, memory, or personal identity. No mind-uploading claim is made.
