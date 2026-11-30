"""Regression checks against the published loader and released DDxPlus counts."""
import ast
import itertools
import json

import numpy as np
import pandas as pd

from additional.world_model.knowledge.data_loader import load_world_model_from_schema as published
from config import CONFIDENCE_WEIGHTS
from llm_interface.ddxplus_display import is_numeric_scale
from llm_interface.structured_parser import enforce_schema
from research.evidence.accounting import EvidenceLedger, Report
from research.evidence.reproduce import KB, OUT, ROOT
from research.evidence.updates import apply
from world_model import load_world_model_from_schema


def run():
    old, leaves=published(str(KB))
    new, _=load_world_model_from_schema(str(KB))
    counts=pd.read_csv(KB/"likelihood_counts.csv",dtype={"value":str})
    scales={f for f,s in old.likelihood_model.schema.items() if is_numeric_scale(s.values)}
    rows=counts[counts.feature_id.isin(scales)&counts.value.str.isdigit()]
    for r in rows.itertuples():
        idx=leaves.index(r.disease_id)
        assert old.likelihood_model.alpha_table[r.feature_id][int(r.value)][idx]==1
        assert new.likelihood_model.alpha_table[r.feature_id][r.value][idx]==1+r.count
    fid="f_e_56"
    original_prior=old.posterior().copy()
    parsed=enforce_schema("8",old.likelihood_model.schema[fid].values)
    old.update(fid,parsed,.8,"opening")
    assert np.array_equal(original_prior,old.posterior()) and old.evidence()[fid]=="8"
    try:
        old.soft_update(fid,parsed)
    except AttributeError as error:
        observed_error=str(error)
    else:
        raise AssertionError("Numeric soft-update regression no longer present")
    new.update(fid,parsed,.8,"opening")
    assert not np.allclose(new.posterior(),original_prior)
    new.reset_belief()
    new.soft_update(fid,parsed)
    assert not np.allclose(new.posterior(),original_prior)
    assert np.array_equal(new.likelihood_model.get_likelihood(fid,8),new.likelihood_model.get_likelihood(fid,"8"))
    # Independent identity checks: a repeat has zero influence, a correction equals a clean history.
    new.reset_belief()
    ledger=EvidenceLedger(new,"ledger")
    sample=Report("f_e_201","yes",.8,1)
    ledger.ingest(sample)
    once=new.posterior().copy()
    ledger.ingest(sample)
    np.testing.assert_array_equal(new.posterior(),once)
    ledger.ingest(Report("f_e_201","no",.8,2))
    assert "f_e_201" in ledger.disputed
    np.testing.assert_allclose(new.posterior(),original_prior)
    ledger.ingest(Report("f_e_201","no",.8,3,"clarification"))
    reference=old
    reference.reset_belief()
    reference.update("f_e_201","no",.8)
    np.testing.assert_allclose(new.posterior(),reference.posterior())
    ledger.ingest(Report("f_e_201","unknown",0.,4,"volunteer",True))
    np.testing.assert_allclose(new.posterior(),original_prior)
    ledger.ingest(Report("f_e_201","yes",.8,5,"clarification"))
    ledger.ingest(Report("f_e_77","yes",.8,5,"volunteer"))
    reference.reset_belief()
    reference.update("f_e_77","yes",.8)
    np.testing.assert_allclose(new.posterior(),reference.posterior())
    assert len(ledger.active)==2
    # Post hoc diagnostic only. The confidence vector inferred below is never scored in the baseline.
    src=ROOT/"data/benchmark_results/set_a/ddxplus_patientsim/mobayes/bmbe_gpt54nano.jsonl"
    rec=next(r for r in map(json.loads,src.read_text().splitlines()) if r["patient_id"]=="ddx_058593")
    h=rec["dialog_history"]
    opening=ast.literal_eval(h[1]["content"].split(": ",1)[1])
    solutions=[]
    for cs in itertools.product(sorted({min(.8,c) for c in CONFIDENCE_WEIGHTS.values()}),repeat=len(opening)):
        old.reset_belief()
        for (f,v),c in zip(opening.items(),cs):
            apply(old,f,v,c,True)
        if abs(old.posterior().max()-h[2]["policy_info"]["max_posterior"])>1e-9:
            continue
        for t in h[2:]:
            if t["role"]=="doctor":
                asked=t["feature_id"]
            elif "extracted_value" in t:
                apply(old,asked,t["extracted_value"],t["confidence"])
        if np.allclose(old.posterior(),rec["final_posterior"],atol=1e-12,rtol=0):
            solutions.append(dict(zip(opening,cs)))
    out=dict(scale_count=len(scales),numeric_count_rows=len(rows),diseases=rows.disease_id.nunique(),
             old_numeric_error=observed_error,reported_value_retained_but_neutral=True,
             consistent_intake_weights=solutions)
    (OUT/"engine_checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    run()
