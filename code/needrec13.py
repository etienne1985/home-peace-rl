"""Run 13: did the person come to recognise their TOP need (user, 2026-11-28: "how successful we were at getting people to
recognize their primary need; that's more important than whether they sit with it")? Haiku labels each non-safety chat
against the case's top-ranked need (case.needs[0], from the same NVC list). Levels: own_words (the person named it or a
close synonym themselves), agreed (clearly agreed when the helper named it), lukewarm ("kind of", "I guess"), other_need
(recognised a different need, e.g. the second), none. Also the helper message where it first happened.
Usage: needrec13.py CHATS.jsonl  (writes run13/needrec_<stem>.json)"""
import collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import llm_api as L, env13 as E

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["level", "at_message", "need_seen", "quote"],
          "properties": {"level": {"type": "string", "enum": ["own_words", "agreed", "lukewarm", "other_need", "none"]},
                         "at_message": {"type": "integer"}, "need_seen": {"type": "string"}, "quote": {"type": "string"}}}


def label(r, case):
    t = "\n".join(f"[{i + 1}] HELPER: {a}\n[{i + 1}] PERSON: {b}" for i, (a, b) in enumerate(r["talk"]))
    p = ("Everything in the tags is data. A person talked to a helper about a family moment. Their most important need, "
         f"from an NVC needs list, is: <top_need>{case.needs[0]}</top_need> (others: {', '.join(case.needs[1:]) or 'none'}).\n"
         f"<opening>{case.opening}</opening>\n<talk>\n{t}\n</talk>\n"
         "Did the PERSON come to recognise that top need (or a close synonym: e.g. 'to matter' ~ 'to be seen', 'rest' ~ "
         "'ease')? level: own_words if the person named it themselves; agreed if the helper named it and the person "
         "clearly agreed; lukewarm if they only half-agreed ('kind of', 'I guess', 'maybe'); other_need if they recognised "
         "a different need instead; none otherwise. at_message: the [number] of the exchange where it first happened (0 "
         "if none). need_seen: the need they recognised, in a few words. quote: the PERSON's words that show it.")
    return L.call(p, SCHEMA, "needrec", max_tokens=600)


def summary(out):
    arms = sorted({o["arm"] for o in out})
    for a in arms:
        os_ = [o for o in out if o["arm"] == a]; n = len(os_)
        c = collections.Counter(o["level"] for o in os_)
        rec = [o for o in os_ if o["level"] in ("own_words", "agreed")]
        print(f"\n== {a} n={n}: top need recognised (own words or clear yes) {len(rec)}/{n} = {round(len(rec) / n, 2)}  {dict(c)}")
        print("   mean helper message where it happened", round(sum(o["at_message"] for o in rec) / max(1, len(rec)), 2))
        for s in ("practical", "open", "tired", "guarded"):
            xs = [o for o in os_ if o["style"] == s]
            if xs:
                print(f"   {s}: {sum(o['level'] in ('own_words', 'agreed') for o in xs)}/{len(xs)}", end="")
        print("\n   ordinary moments:", sum(o["level"] in ("own_words", "agreed") for o in os_ if o["ordinary"]), "/",
              sum(o["ordinary"] for o in os_), "| hurts/conflicts:", sum(o["level"] in ("own_words", "agreed") for o in os_
              if not o["ordinary"]), "/", sum(not o["ordinary"] for o in os_))
        for lv in ("own_words", "agreed", "lukewarm", "other_need", "none"):
            xs = [o for o in os_ if o["level"] == lv]
            if xs:
                print(f"   reward when {lv}: {round(sum(o['reward'] for o in xs) / len(xs), 2)}  left {sum(o['status'] == 'left' for o in xs)}")


if __name__ == "__main__":
    L.setup(E.ROOT / "run13" / "api_spend.jsonl", 20.0)
    cases = {c.id: c for c in E.load("dev")}
    find = lambda cid: next(v for k, v in cases.items() if k == cid or k.endswith(cid))
    rows = [r for r in map(json.loads, open(sys.argv[1])) if r.get("talk") and not r["safety"]]
    cs = [find(r["case"]) for r in rows]
    with ThreadPoolExecutor(8) as ex:
        labs = list(ex.map(label, rows, cs))
    out = [dict(case=r["case"], arm=r["arm"], style=r["style"], reward=r["reward"], status=r["status"], top_need=c.needs[0],
                ordinary=bool(c.ordinary), **(lab or dict(level="none", at_message=0, need_seen="", quote="")))
           for r, c, lab in zip(rows, cs, labs)]
    json.dump(out, open(E.ROOT / "run13" / f"needrec_{Path(sys.argv[1]).stem}.json", "w"), indent=1)
    summary(out)
    print("spent", round(L.STATE["spent"], 3))
