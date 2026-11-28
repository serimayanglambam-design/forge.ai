from pathlib import Path
from forgeai.loader import load_folder, chunk_all
from forgeai.evalgen import generate_evals_with_provenance, save_evals
from forgeai.evalqa import qa_filter, save_qa

docs = load_folder("data/sample")
cases, prov = generate_evals_with_provenance(docs, None, n_target=20)
out = Path("runs/try_evalgen")
out.mkdir(parents=True, exist_ok=True)
save_evals(cases, prov, out)
kept, report = qa_filter(cases, prov, chunk_all(docs, 700, 0))
save_qa(kept, report, out)
print(report.generated, "generated,", report.kept, "kept")
for d in report.dropped:
    print(d.case_id, d.reason)
