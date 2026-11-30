"""Frozen-question perturbation on archived dialogues from two external simulators."""
import json
from pathlib import Path

import numpy as np

from research.evidence.accounting import EvidenceLedger, Report
from research.evidence.dialogue import METHODS
from research.evidence.reproduce import KB, OUT, ROOT, save_csv
from world_model import load_world_model_from_schema
from world_model.core.engine import WorldModel
from world_model.knowledge.data_loader import load_disease_names


def main():
    base, leaves = load_world_model_from_schema(str(KB),prior_mode="uniform")
    names = load_disease_names(str(KB))
    rows, fidelity, packet, key = [], [], [], []
    for sim in ("patientsim","htsim"):
        files = sorted((ROOT/f"data/benchmark_results/set_b/ddxplus_{sim}/mobayes/bmbe").glob("case_*.json"))
        assert len(files)==50
        cases = [json.loads(p.read_text()) for p in files]
        if sim=="patientsim":
            profiles=json.loads((ROOT/"data/cases/ddxplus_patientsim_b/plain/profiles.json").read_text())
            ids=[p["hadm_id"] for p in profiles]
            labels=[p["_ddxplus_meta"]["diagnosis_name"] for p in profiles]
        else:
            profiles=list(map(json.loads,(ROOT/"data/cases/ddxplus_htsim_b/selected_cases.jsonl").read_text().splitlines()))
            ids=[p["patient_id"] for p in profiles]
            labels=[p["PATHOLOGY"] for p in profiles]
        assert len(set(ids))==50
        for i,case in enumerate(cases):
            assert case["case_idx"]==i and case["ground_truth"].casefold()==labels[i].casefold()
            gt=next(j for j,d in enumerate(leaves) if names[d].casefold()==labels[i].casefold())
            turns=case["turns"]
            qa=[t for t in turns if t["kind"]=="qa"]
            candidate=next((j for j,t in enumerate(qa) if t["extracted_value"] not in ("unknown","clarification_needed")),None)
            for condition in ("observed","echo"):
                for method in METHODS:
                    wm=WorldModel(len(leaves),base.likelihood_model,base.taxonomy,base.base_prior.copy(),leaves)
                    ledger=EvidenceLedger(wm,method)
                    for f,val in turns[0]["extracted_features"].items():
                        ledger.ingest(Report(f,val,.8,0,"opening"))
                    immediate_shift=0.
                    threshold_q=0 if wm.posterior().max()>=.8 else None
                    for j,t in enumerate(qa):
                        f,val,c=t["feature_id"],t["extracted_value"],t["extraction_confidence"]
                        ledger.ingest(Report(f,val,c,j+1))
                        before=wm.posterior().max()
                        if condition=="echo" and j==candidate:
                            for _ in range(3):
                                ledger.ingest(Report(f,val,c,j+1,"volunteer"))
                            immediate_shift=wm.posterior().max()-before
                        if threshold_q is None and wm.posterior().max()>=.8:
                            threshold_q=j+1
                    p=wm.posterior()
                    hit=int(p.argmax()==gt)
                    rows.append(dict(simulator=sim,patient=ids[i],condition=condition,method=method,
                        eligible=int(candidate is not None),correct=hit,confidence=p.max(),log_loss=-np.log(max(p[gt],1e-300)),
                        wrong_commit=int(p.max()>=.8 and not hit), immediate_shift=immediate_shift,
                        threshold_questions=threshold_q if threshold_q is not None else len(qa),
                        reached=int(threshold_q is not None),scheduled_questions=len(qa)))
                    if method=="original" and condition=="observed":
                        fidelity.append(dict(simulator=sim,patient=ids[i],logged_top1=case["final"]["predicted"],
                            replay_top1=names[leaves[p.argmax()]],abs_conf_error=abs(p.max()-case["final"]["confidence"])))
            # Blinded independent review packet, including natural, unedited conversations.
            if i in (2,12,22,32,42):
                packet.append({"turns":[[turns[0]["doctor_opening"],turns[0]["patient_opening"]]]+
                               [[t["doctor_question"],t["patient_answer"]] for t in qa]})
                key.append([sim,ids[i],"published"])
    save_csv("external_cases.csv",rows)
    save_csv("external_fidelity.csv",fidelity)
    # Mix natural archive controls with ten controlled interviews selected by patient ID.
    from research.evidence.dialogue import Interview, CONDITIONS
    study=Interview()
    eligible=json.loads((OUT/"adaptive_split.json").read_text())["eligible"]
    by_id={p["hadm_id"]:p for p in map(json.loads,(KB/"patients.jsonl").read_text().splitlines())}
    for j,pid in enumerate(eligible[::max(1,len(eligible)//10)][:10]):
        profile=by_id[pid]
        cond=CONDITIONS[j%6]
        _,history=study.run(profile,study.record(profile),cond,"ledger")
        packet.append({"turns":[[t.get("question","What brings you in?"),t["patient"]] for t in history]})
        key.append(["controlled",pid,cond])
    rng=np.random.default_rng(2026)
    with (OUT/"clinician_review.md").open("w") as form, (OUT/"review_key.csv").open("w") as answers:
        form.write("# Blinded realism review\n\nFor each dialogue, rate symptom reporting and questioning separately from 1 (implausible) to 5 (credible in clinic). Identify the first implausible turn, a missed clarification, or a clinically important off-question fact. Include your clinical role and setting. Ratings are blank pending an independent reviewer.\n")
        answers.write("review_id,source,case,condition\n")
        for j,k in enumerate(rng.permutation(len(packet)),1):
            form.write(f"\n## Dialogue {j}\n\n")
            for n,(q,a) in enumerate(packet[k]["turns"]):
                form.write(f"{n}. **Nurse** {q}  \n   **Patient** {a}\n\n")
            form.write("Patient realism ___   Question realism ___   First issue and turn ___\n")
            answers.write(f"{j},"+",".join(key[k])+"\n")
    print(f"{len(rows)} external replays, {len(fidelity)} baseline comparisons")


if __name__=="__main__":
    main()
