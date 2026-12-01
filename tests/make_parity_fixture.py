"""產生 Python 端的標準答案，供 tests/parity.test.mjs 比對 JS 實作。"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "sim"), str(ROOT / "train")]
from simulator import RuleEngine, generate_cases, sample_state
from features import state_to_vector
spec = json.loads((ROOT / "docs/model/feature_spec.json").read_text(encoding="utf-8"))
eng = RuleEngine(); rng = np.random.default_rng(7)
cases = generate_cases(200); out = []
for i in range(3000):
    st, _ = sample_state(cases[i % 200], rng, n_events=int(rng.integers(0, 5)))
    ev = eng.evaluate(st)
    out.append({"state": st, "fired": [r["id"] for r in eng.fire(st)], "boost": ev["boost"],
                "suppressed": ev["suppressed"], "vec": state_to_vector(st, spec).round(5).tolist()})
(ROOT / "tests/parity_fixture.json").write_text(json.dumps(out, ensure_ascii=False))
print("fixtures", len(out))
