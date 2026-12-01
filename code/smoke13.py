import sys, json, time
from pathlib import Path
import train13 as X, llm_api as L, env13 as E, prompts13 as P, train as t
L.setup(E.ROOT / "run13" / "api_spend.jsonl", 8.0)
model, tok = t.build_policy()
cases = E.load("dev")[:3]
t0 = time.time(); eps = X.rollouts(model, tok, cases, 0.7, P.system("new2")); X.score(eps)
print(json.dumps(X.summary(eps)), round(time.time() - t0), "s")
for e in eps:
    print("=====", e["case"].id, e["case"].style, round(e["reward"], 2), e["person"].status)
    for a, b in e["talk"]: print("  H:", a[:300].replace("\n", " "), "\n  P:", b)
