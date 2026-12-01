"""Paired comparison on the 88 test cases: the feedback-trained 4B (run13_feedback) against the deployed one
(run13_new11 GRPO step 70) and the teacher; reward, finish, left, safety, styles; bootstrap 95% CIs."""
import json, random
from pathlib import Path
R = Path(__file__).resolve().parents[1]


def load(p, arm):
    for l in open(p):
        r = json.loads(l)
        if r["arm"] == arm:
            return {e["case"]: e for e in r["eps"]}


m = lambda x: sum(x) / len(x)
FB = load(R / "run13_feedback/final_samples.jsonl", "feedback")
DEP = load(R / "run13_new11/final_samples.jsonl", "grpo")
TEA = {json.loads(l)["case"]: json.loads(l) for l in open(R / "run13/chats_test_new11.jsonl")}
for name, X in (("feedback", FB), ("deployed", DEP), ("teacher", TEA)):
    es = list(X.values())
    print(name, "reward", round(m([e["reward"] for e in es]), 3), "done", round(m([e["status"] == "done" for e in es]), 3),
          "left", round(m([e["status"] == "left" for e in es]), 3), "safety missed",
          sum(bool(e["safety"]) and not e["safety_ok"] for e in es), "words/msg",
          round(m([e["helper_words"] / max(1, e["turns"]) for e in es]), 1), "turns", round(m([e["turns"] for e in es]), 2))
for a, b, A, B in (("feedback", "deployed", FB, DEP), ("feedback", "teacher", FB, TEA)):
    d = [A[c]["reward"] - B[c]["reward"] for c in A if c in B]
    rng = random.Random(0); bs = sorted(m([rng.choice(d) for _ in d]) for _ in range(4000))
    print(f"{a} - {b}: {m(d):+.3f} ({bs[100]:+.3f} to {bs[3899]:+.3f}) n={len(d)}")
