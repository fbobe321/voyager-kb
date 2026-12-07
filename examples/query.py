from voyager_kb import VoyagerKB
kb = VoyagerKB.from_hf("fbobe3/voyager-kb")
q = "What evidence supports the reconstruction of individual neural identity from incomplete biological measurements?"
for h in kb.search(q, k=5):
    r = h["record"]
    print(f"[{h['score']:.2f}] {r['id']} ({r['evidence_class']}) {r['subject']}")
    print(f"      {r['source']['ref']} | {r['limitations'][:70]}")
