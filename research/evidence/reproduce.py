"""Re-run Table 2's Bayesian component with cached language observations."""
import ast
import csv
import json
from pathlib import Path

import numpy as np

from config import MoBayesConfig
from research.evidence.updates import apply
from scripts.paper_tables.build_combined_n100 import find_tau_loocv, metrics_with_tau
from additional.world_model.knowledge.data_loader import load_world_model_from_schema

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KB = ROOT / "data/kbs/ddxplus"
OUT = HERE / "results"
CONFIG = MoBayesConfig()


def save_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def replay():
    source = ROOT / "data/benchmark_results/set_a/ddxplus_patientsim/mobayes/bmbe_gpt54nano.jsonl"
    wm, leaves = load_world_model_from_schema(str(KB), prior_mode="empirical")
    scores, audits = [], []
    for raw in source.read_text().splitlines():
        r = json.loads(raw)
        wm.reset_belief()
        opening = {}
        first_difference = None
        for t in r["dialog_history"]:
            if t["role"] == "system" and t["content"].startswith("Bulk extracted: "):
                opening = ast.literal_eval(t["content"].removeprefix("Bulk extracted: "))
                for fid, val in opening.items():
                    apply(wm, fid, val, CONFIG.bulk_extraction_confidence_cap, True)
            elif t["role"] == "doctor":
                asked = t["feature_id"]
                before = t.get("policy_info", {}).get("max_posterior")
                if before is not None and abs(wm.posterior().max() - before) > 1e-9 and first_difference is None:
                    first_difference = f"before question {t['turn']}"
            elif "extracted_value" in t:
                apply(wm, asked, t["extracted_value"], t["confidence"])
                if abs(wm.posterior().max() - t["confidence_after"]) > 1e-9 and first_difference is None:
                    first_difference = f"after question {t['turn']}"
        p = wm.posterior()
        assert leaves == r["leaf_diseases"]
        hits = [leaves[i] in r["ground_truth_id"] for i in np.argsort(-p)]
        scores.append(dict(conf=p.max(), t1=hits[0], t3=any(hits[:3])))
        audits.append(dict(patient=r["patient_id"], hit=int(hits[0]), confidence=p.max(),
                           archived_confidence=r["confidence"], top1_agreement=int(p.argmax()==np.argmax(r["final_posterior"])),
                           max_posterior_error=max(abs(p - r["final_posterior"])),
                           first_difference=first_difference or "", intake_features=len(opening)))
    assert len(set(a["patient"] for a in audits)) == 50
    tau = find_tau_loocv(scores)
    m = metrics_with_tau(scores, tau)
    save_csv("baseline_cases.csv", audits)
    save_csv("baseline.csv", [dict(metric=k, published=v, replay=m[k]) for k,v in
                              [("t1",78), ("sa",81.2), ("dhs",88.0)]])
    print(m)
    print([a for a in audits if a["max_posterior_error"] > 1e-9])
    assert m["t1"] == 78 and abs(m["sa"]-81.2) < 0.051 and abs(m["dhs"]-88) < .051
    assert all(a["top1_agreement"] for a in audits)


if __name__ == "__main__":
    replay()
