"""Single-patient, single-episode adapter to the released MoBayes WorldModel."""
from dataclasses import dataclass, replace

from research.evidence.updates import apply


@dataclass(frozen=True)
class Report:
    fid: str
    value: str
    confidence: float
    turn: int
    source: str = "answer"  # opening, answer, volunteer, clarification
    correction: bool = False


class EvidenceLedger:
    def __init__(self, world, method):
        if method not in ("original", "naive", "ledger", "corroborate"):
            raise ValueError(method)
        self.wm, self.method = world, method
        self.history = []
        self.active = {}
        self.disputed = set()
        self.clarified = set()
        self.asked = set()

    def factors(self):
        factors = self.active.copy()
        # Productive cough entails cough in the same episode. Keep both reports
        # for display and use the more specific likelihood when both are positive.
        if all(k in factors and factors[k].value == "yes" for k in ("f_e_77", "f_e_201")):
            del factors["f_e_201"]
        return factors

    def ingest(self, r):
        schema = self.wm.likelihood_model.schema.get(r.fid)
        if schema is None or not 0 <= r.confidence <= 1:
            raise ValueError(r)
        if r.value != "unknown" and r.value not in schema.values:
            raise ValueError(r)
        self.history.append(r)
        if r.source in ("answer", "clarification"):
            self.asked.add(r.fid)
        if r.source == "clarification":
            self.clarified.add(r.fid)
        if self.method == "original" and r.source == "volunteer":
            return
        if r.value == "unknown":
            if self.method in ("ledger","corroborate") and r.correction:
                self.active.pop(r.fid, None)
                self.disputed.add(r.fid)
                self.rebuild()
            self.wm.evidence_store.asked_features.update(self.asked)
            return
        if self.method in ("original", "naive"):
            self.active[r.fid] = r
            apply(self.wm, r.fid, r.value, r.confidence, r.source == "opening")
            return
        old = self.active.get(r.fid)
        if r.correction or r.source == "clarification":
            self.disputed.discard(r.fid)
        elif r.fid in self.disputed:
            return
        elif old and old.value != r.value:
            self.disputed.add(r.fid)
            del self.active[r.fid]
            self.rebuild()
            return
        elif old:
            c = max(old.confidence, r.confidence)
            if self.method == "corroborate":
                # Sensitivity model with a fixed quarter-weight for same-source
                # confirmation and a 0.95 cap on any gain from repetition alone.
                c = max(c, min(.95, 1 - (1 - c) * (1 - .25 * min(old.confidence, r.confidence))))
            if c == old.confidence:
                return
            r = replace(old, confidence=c)
        self.active[r.fid] = r
        # Rebuild for revisions or for the two features affected by entailment.
        if old or r.fid in ("f_e_77", "f_e_201"):
            self.rebuild()
        else:
            apply(self.wm, r.fid, r.value, r.confidence, r.source == "opening")

    def rebuild(self):
        self.wm.reset_belief()
        for f in self.factors().values():
            apply(self.wm, f.fid, f.value, f.confidence, f.source == "opening")
        self.wm.evidence_store.asked_features.update(self.asked | self.disputed | set(self.active))
