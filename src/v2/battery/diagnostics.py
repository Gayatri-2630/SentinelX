"""Advisory cycle-level health states; not BMS safety logic or vehicle control."""
from dataclasses import dataclass
import math

STATES = ("NORMAL", "WATCH", "WARNING", "CRITICAL")

def classify(soh):
    if soh is None or not math.isfinite(soh) or not 0 <= soh <= 130:
        return "UNKNOWN"
    if soh < 70:
        return "CRITICAL"
    if soh < 80:
        return "WARNING"
    if soh < 90:
        return "WATCH"
    return "NORMAL"

@dataclass
class BatteryDiagnostic:
    """One instance per cell; duplicate events do not advance persistence.

    Thresholds and two-cycle persistence are illustrative research choices.
    Recovery requires 3 percentage points above the current boundary.
    """
    state: str = "UNKNOWN"
    last_cycle: int = 0
    candidate: str | None = None
    count: int = 0
    def update(self, cycle: int, soh: float | None):
        if not isinstance(cycle,int) or isinstance(cycle,bool) or cycle < 1:
            return {"state":"UNKNOWN","reason":"INVALID_CYCLE"}
        if cycle <= self.last_cycle:
            return {"state":"UNKNOWN","reason":"DUPLICATE_OR_OUT_OF_ORDER"}
        if self.last_cycle and cycle != self.last_cycle+1:
            self.candidate, self.count, self.state = None, 0, "UNKNOWN"
        self.last_cycle = cycle
        requested = classify(soh)
        if requested == "UNKNOWN":
            self.state, self.candidate, self.count = "UNKNOWN", None, 0
            return {"state":self.state,"reason":"INSUFFICIENT_OR_INVALID_SOH"}
        boundaries = {"WATCH":90,"WARNING":80,"CRITICAL":70}
        if self.state in boundaries and STATES.index(requested) < STATES.index(self.state):
            if soh < boundaries[self.state]+3:
                requested = self.state
        if requested == self.state:
            self.candidate, self.count = None, 0
            return {"state":self.state,"reason":"STATE_MAINTAINED"}
        if self.candidate == requested:
            self.count += 1
        else:
            self.candidate, self.count = requested, 1
        if self.count >= 2:
            self.state, self.candidate, self.count = requested, None, 0
            return {"state":self.state,"reason":"PERSISTENCE_CONFIRMED"}
        return {"state":self.state,"reason":"PERSISTENCE_PENDING","candidate":requested}
