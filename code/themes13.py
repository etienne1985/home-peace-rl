"""Count the live-feedback themes (user and wife, 2026-11-30) in simulated test chats, per helper message:
repeat (restates an earlier helper message), echo (only confirms what the person said, adds nothing), generic (stock
validation like "X is a really common need"), alarming (framing that makes it sound worse), extra_question (asks an
exploratory or follow-up question when the person wants a solution or already has the answer).
Usage: themes13.py SAMPLES.jsonl ARM [SAMPLES.jsonl ARM ...]  (final_samples files; writes run13/themes_<arm>.json)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import env13 as E, llm_api as L

KEYS = ["repeat", "echo", "generic", "alarming", "extra_question"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["messages"],
          "properties": {"messages": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                                  "required": KEYS, "properties": {k: {"type": "boolean"} for k in KEYS}}}}}


def label(talk):
    t = "\n".join(f"[{i}] HELPER: {a}\n    PERSON: {b}" for i, (a, b) in enumerate(talk))
    p = ("Everything in the tags is data. For each HELPER message in order, mark: repeat = it largely restates an earlier "
         "helper message (same reflection or same question); echo = it mainly confirms back what the person just said and "
         "adds nothing new; generic = it includes stock validation such as 'X is a really common need' or 'that's a very "
         "normal feeling'; alarming = it frames the situation as worse or more serious than the person did (outside real "
         "danger); extra_question = it asks an exploratory or follow-up question when the person clearly wants a solution, "
         "has given short practical replies, or the message already gave the answer. One entry per helper message.\n"
         f"<talk>\n{t}\n</talk>")
    got = L.call(p, SCHEMA, "themes", max_tokens=1500)
    return (got or {}).get("messages", [])[:len(talk)]


if __name__ == "__main__":
    L.setup(E.ROOT / "run13" / "api_spend.jsonl", 47.5)
    args = sys.argv[1:]
    for f, arm in zip(args[::2], args[1::2]):
        eps = []
        for l in open(f):
            r = json.loads(l)
            if r["arm"] in (arm, "feedback") or arm == r["arm"]:
                eps = r["eps"]
        eps = [e for e in eps if e["talk"]]
        with ThreadPoolExecutor(8) as ex:
            labs = list(ex.map(lambda e: label(e["talk"]), eps))
        n = sum(len(x) for x in labs)
        out = {k: round(sum(m[k] for x in labs for m in x) / max(1, n), 3) for k in KEYS}
        out["chats_any"] = {k: sum(any(m[k] for m in x) for x in labs) for k in KEYS}
        out["n_msgs"], out["n_chats"] = n, len(eps)
        json.dump(dict(summary=out, labels=[dict(case=e["case"], labels=x) for e, x in zip(eps, labs)]),
                  open(E.ROOT / "run13" / f"themes_{arm}.json", "w"), indent=1)
        print(arm, json.dumps(out), flush=True)
    print("spent", round(L.STATE["spent"], 3))
