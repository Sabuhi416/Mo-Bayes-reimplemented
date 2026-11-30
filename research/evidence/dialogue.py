"""Controlled patient speech, independent schema lexicon, and adaptive interviews."""
import hashlib
import json
import re
from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.special import xlogy

from research.evidence.accounting import EvidenceLedger, Report
from research.evidence.reproduce import KB, OUT, ROOT, save_csv
from llm_interface.ddxplus_display import is_numeric_scale
from scripts.data_prep.ddxplus.patientsim_format import question_to_symptom
from world_model import load_world_model_from_schema
from world_model.core.engine import WorldModel

METHODS = ("original", "naive", "ledger", "corroborate")
CONDITIONS = ("asked", "volunteer", "repeat", "hedge", "correct", "several")


class Interview:
    def __init__(self):
        self.prototype, self.diseases = load_world_model_from_schema(str(KB), prior_mode="empirical")
        lm = self.prototype.likelihood_model
        self.schema = lm.schema
        labels = {f: question_to_symptom(s.metadata["name"]).lower() for f,s in self.schema.items()
                  if s.ftype == "binary" or is_numeric_scale(s.values)}
        counts = Counter(labels.values())
        self.labels = {k:v for k,v in labels.items() if counts[v] == 1}
        self.ids = sorted(self.labels)
        self.lookup = {v:k for k,v in self.labels.items()}
        self.index = {k:i for i,k in enumerate(self.ids)}
        # I(D;X) = H(X) - sum_d p(d) H(X|d); zero-padding permits one matrix product.
        self.likes = np.zeros((len(self.ids), 12, len(self.diseases)))
        for i,f in enumerate(self.ids):
            for j,v in enumerate(self.schema[f].values):
                self.likes[i,j] = lm.get_likelihood(f,v)
        self.cond_entropy = -xlogy(self.likes,self.likes).sum(axis=1)
        self.matrix = self.likes.reshape(-1,len(self.diseases))

    def new_world(self):
        w = self.prototype
        return WorldModel(w.num_diseases, w.likelihood_model, w.taxonomy, w.base_prior, list(self.diseases))

    def choose(self, ledger):
        p = ledger.wm.posterior()
        marginal = (self.matrix @ p).reshape(len(self.ids),-1)
        gain = -xlogy(marginal,marginal).sum(axis=1) - self.cond_entropy @ p
        seen = ledger.asked | set(ledger.active) | ledger.disputed
        gain[[self.index[f] for f in seen]] = -np.inf
        return self.ids[gain.argmax()]

    def clarification(self, ledger):
        if ledger.method in ("naive","original"):
            return None
        best, best_gain = None, .002
        candidates = ledger.disputed | {f for f,r in ledger.active.items() if r.confidence < .8}
        for f in sorted(candidates - ledger.clarified):
            factors = ledger.factors()
            # Recompute the distribution excluding this report. Use the current
            # risk for stopping and the leave-one-feature-out predictive for VOI.
            w = self.new_world()
            from research.evidence.updates import apply
            for g,r in factors.items():
                if g != f:
                    apply(w,g,r.value,r.confidence,r.source=="opening")
            joint = self.likes[self.index[f]] * w.posterior()
            mass = joint.sum(axis=1)
            post_risk = np.minimum(.2*mass, mass-joint.max(axis=1)).sum()
            gain = min(.2,1-ledger.wm.posterior().max()) - post_risk
            if gain > best_gain:
                best,best_gain = f,gain
        return best

    def parse(self, text, asked, turn):
        # A deliberately closed grammar. A clause that fails to match never updates
        # belief. No access to hidden profile, diagnosis, or simulator event stream.
        out = []
        for clause in re.split(r"(?<=[.!?])\s+", text):
            clause = clause.rstrip(".!?").lower().strip()
            answer = {"yes":"yes", "no":"no", "i'm not sure":"unknown"}.get(clause)
            if clause.endswith(" out of 10") and clause.split(" ",1)[0].isdigit():
                answer = clause.split(" ",1)[0]
            if answer is not None and asked:
                out.append(Report(asked,answer,.8,turn,"answer"))
                continue
            correction = clause.startswith("let me correct that, ")
            clause = clause.removeprefix("let me correct that, ")
            hedge = clause.startswith("i think ")
            clause = clause.removeprefix("i think ").removeprefix("also, ").removeprefix("as i mentioned, ")
            patterns = [(r"i have (.+)", "yes"), (r"i don't have (.+)", "no"),
                        (r"i would rate my (.+) at (\d+) out of 10", None)]
            for pattern, value in patterns:
                match = re.fullmatch(pattern,clause)
                if match:
                    fid = self.lookup.get(match[1])
                    value = value or match[2]
                    if fid and value in self.schema[fid].values:
                        out.append(Report(fid,value,.5 if hedge else .8,turn,"volunteer",correction))
                    break
        return out

    def record(self, profile):
        meta = profile["_ddxplus_meta"]
        truth = {}
        for f,raw in meta["feature_map"].items():
            val = raw.rsplit(": ",1)[-1].lower().removesuffix("/10")
            if f in self.labels and val in self.schema[f].values:
                truth[f] = val
        def order(f):
            return hashlib.sha256((profile["hadm_id"]+"/"+f).encode()).digest()
        ordered = sorted(truth, key=order)
        symptom = next((f for f in ordered if f.startswith("f_e_") and truth[f]=="yes"), None)
        if symptom is None or len(ordered)<2:
            return None
        return truth, symptom, [f for f in ordered if f!=symptom]

    def supplemental(self, cond, turn, extras, truth):
        f = extras[0]
        if cond == "asked":
            return []
        if cond == "several" and turn == 1:
            return [(k,truth[k],"") for k in extras[:3]]
        if cond == "correct" and turn == 2:
            return [(f,truth[f],"Actually, ")]
        if turn == 1 or (cond == "repeat" and 2<=turn<=4):
            if cond == "correct":
                wrong = {"yes":"no","no":"yes"}.get(truth[f])
                if wrong is None:
                    wrong = str((int(truth[f])+4)%11)
                return [(f,wrong,"")]
            return [(f,truth[f],"Maybe, " if cond=="hedge" else "")]
        return []

    def run(self, profile, data, cond, method):
        truth, opening, extras = data
        ledger = EvidenceLedger(self.new_world(),method)
        ledger.ingest(Report(opening,truth[opening],.8,0,"opening"))
        spoken = {opening:truth[opening]}
        exchanges = [{"patient":"I have "+self.labels[opening]+"."}]
        clarify = opportunities = supplied = 0
        pending_speech = set()
        pending_unknown = None
        for turn in range(1,13):
            target = self.clarification(ledger)
            # One ordinary retry after an unknown, matching the legacy protocol.
            if target is None:
                target = pending_unknown
            pending_unknown = None
            retry = target is not None
            opportunities += int(bool(pending_speech))
            if retry:
                clarify += 1
            else:
                target = self.choose(ledger)
            v = truth.get(target,"unknown")
            answer = {"yes":"Yes.", "no":"No.", "unknown":"I'm not sure."}.get(v, v+" out of 10.")
            speech = [answer]
            if retry:
                pending_speech.discard(target)
            if v == "unknown" and not retry:
                pending_speech.add(target)
            elif v != "unknown":
                pending_speech.discard(target)
            if v!="unknown":
                spoken[target] = v
            items = self.supplemental(cond,turn,extras,truth)
            for f,val,cue in items:
                if cue == "Maybe, ":
                    pending_speech.add(f)
                if cue == "Actually, ":
                    pending_speech.discard(f)
                prefix = {"Maybe, ":"I think ", "Actually, ":"Let me correct that, "}.get(cue,
                    "As I mentioned, " if cond=="repeat" and turn>1 else "Also, ")
                if val.isdigit():
                    statement = "I would rate my "+self.labels[f]+" at "+val+" out of 10"
                else:
                    statement = ("I have " if val=="yes" else "I don't have ")+self.labels[f]
                speech.append(prefix+statement+".")
                spoken[f] = val
            supplied += len(items)
            text = " ".join(speech)
            for r in self.parse(text,target,turn):
                if r.source=="answer" and retry:
                    r=replace(r,source="clarification")
                ledger.ingest(r)
            if v=="unknown" and not retry and target not in ledger.clarified:
                pending_unknown = target
            exchanges.append(dict(question=self.schema[target].metadata["name"],clarification=retry,patient=text))
            if turn>=4 and ledger.wm.posterior().max()>=.8:
                break
        p = ledger.wm.posterior()
        gt = self.diseases.index(profile["_ddxplus_meta"]["ground_truth_ids"][0])
        active = {f:r.value for f,r in ledger.active.items()}
        retained = sum(active.get(k)==v for k,v in spoken.items())
        confidence = float(p.max())
        hit = int(p.argmax()==gt)
        row = dict(patient=profile["hadm_id"],condition=cond,method=method,correct=hit,
                   confidence=confidence,log_loss=-np.log(max(p[gt],1e-300)),wrong_commit=int(confidence>=.8 and not hit),
                   commit=int(confidence>=.8),questions=turn,clarifications=clarify,opportunities=opportunities,
                   spoken=len(spoken),retained=retained,supplemental_mentions=supplied,
                   numeric_spoken=sum(v.isdigit() for v in spoken.values()),
                   numeric_kept=sum(v.isdigit() and active.get(k)==v for k,v in spoken.items()),
                   loss=(1-hit if confidence>=.8 else .2)+.002*turn)
        return row,exchanges


def main():
    study = Interview()
    profiles = [json.loads(x) for x in (KB/"patients.jsonl").read_text().splitlines()]
    halves = [{r["hadm_id"] for r in json.loads((ROOT/f"data/cases/ddxplus_patientsim_{half}/plain/profiles.json").read_text())} for half in "ab"]
    ids={r["hadm_id"] for r in profiles}
    assert len(ids)==len(profiles)==500 and all(len(h)==50 and h<=ids for h in halves)
    reserved=set.union(*halves)
    test=[p for p in profiles if p["hadm_id"] not in reserved]
    rows, eligible=[],[]
    for p in test:
        data=study.record(p)
        if data is None:
            continue
        eligible.append(p["hadm_id"])
        for cond in CONDITIONS:
            for method in METHODS:
                row,_=study.run(p,data,cond,method)
                rows.append(row)
    save_csv("adaptive_cases.csv",rows)
    print(dict(total=len(ids), paper_A_B_overlap=len(halves[0]&halves[1]), reserved=len(reserved),
               held_out=len(test),eligible=len(eligible),runs=len(rows)))
    (OUT/"adaptive_split.json").write_text(json.dumps(dict(reserved=sorted(reserved),eligible=sorted(eligible),
        ineligible=sorted(ids-reserved-set(eligible))),indent=2)+"\n")


if __name__=="__main__":
    main()
