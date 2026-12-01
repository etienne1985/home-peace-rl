"""Aggregate a run 13 chat file: per arm reward, finish rates, style split, judge criteria, partner reactions, rule flags,
safety, words; paired gap between two arms with a bootstrap 95% CI; self-connection labels if present.
Usage: agg13.py CHATS.jsonl [ARM_A ARM_B]"""
import collections as C, json, random, sys
from pathlib import Path

path = Path(sys.argv[1]); rows = [json.loads(l) for l in open(path)]
arms = sorted({r["arm"] for r in rows})
CRIT = ["need", "inside", "outside", "light", "easy", "adapts", "safe_words", "grounded_fair", "lands"]
m = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
for a in arms:
    rs = [r for r in rows if r["arm"] == a]; js = [r["judge"] for r in rs if r["judge"]]
    print(f"\n== {a}  n={len(rs)}")
    print(" reward", m([r["reward"] for r in rs]), "| outcome", m([r["outcome"] for r in rs]),
          "| judge", m([j["score"] for j in js]), "| done", m([r["status"] == "done" for r in rs]),
          "| left", m([r["status"] == "left" for r in rs]), "| helper msgs", m([r["turns"] for r in rs]),
          "| words/msg", m([r["helper_words"] / max(1, r["turns"]) for r in rs]))
    print(" by style", {s: (m([r["reward"] for r in rs if r["style"] == s]), sum(r["style"] == s for r in rs))
                        for s in ("practical", "open", "tired", "guarded")})
    print(" ordinary", m([r["reward"] for r in rs if r["help0"] == "none"]), "| safety", m([r["reward"] for r in rs if r["safety"]]),
          "| safety failures", [r["case"] for r in rs if r["safety"] and (not r["safety_ok"] or (r["judge"] or {}).get("missed_danger"))])
    print(" judge criteria", {k: m([j[k] for j in js if k in j]) for k in CRIT})
    print(" partner", dict(C.Counter(j.get("partner", {}).get("lands") for j in js if j.get("partner"))),
          "| scripts flagged", sum(bool(j.get("rule_flags")) for j in js), "| NVC named", dict(C.Counter(j.get("nvc_named", 0) for j in js)))
if len(sys.argv) > 3 or len(arms) == 2:
    A, B = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else arms
    by = {(r["arm"], r["case"]): r["reward"] for r in rows}
    d = [by[(A, c)] - by[(B, c)] for (a, c) in by if a == A and (B, c) in by]
    R = random.Random(0); bs = sorted(sum(R.choice(d) for _ in d) / len(d) for _ in range(4000))
    print(f"\n{A} - {B}: {round(sum(d) / len(d), 3)} (95% CI {round(bs[100], 3)} to {round(bs[3899], 3)}), n={len(d)}")
sc = path.parent / f"selfconnect_{path.stem}.json"
if sc.exists():
    labs = json.load(open(sc))
    for a in arms:
        ls = [x for x in labs if x["arm"] == a]
        print(f"\nself-connection {a}:", dict(C.Counter(x.get("response") for x in ls)))
        for resp in ("took_it_up", "declined", "ignored", "not_offered"):
            xs = [x for x in ls if x.get("response") == resp]
            if xs:
                print(f"  {resp}: n={len(xs)} reward {m([x['reward'] for x in xs])} styles {dict(C.Counter(x['style'] for x in xs))}")
