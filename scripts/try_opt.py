from forgeai.loader import load_folder, chunk_all
from forgeai.evalgen import generate_evals_with_provenance
from forgeai.evalqa import qa_filter
from forgeai.optimizer import optimize
from forgeai.schemas import AgentDefinition

docs = load_folder("data/sample")
print("generating evals...", flush=True)
cases, prov = generate_evals_with_provenance(docs, None, n_target=20)
kept, rep = qa_filter(cases, prov, chunk_all(docs, 700, 0))
print("kept", len(kept), "of", len(cases), flush=True)
d = AgentDefinition.model_validate_json(open("data/sample_agent/agent.json").read())
final, recs = optimize(d, kept, "data/sample", "runs/try_opt")
for r in recs:
    print(r.iteration, r.score_before, "->", r.score_after, "reverted" if r.reverted else "kept")
