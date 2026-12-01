"""Run 13: relabel the ordinary-moment cases (help 'none'). 'nothing is wrong' was a placeholder, not a need. The user (2026-11-28)
pointed out that people still bring an ordinary moment up for a reason, often for reassurance that it's okay. Sets ordinary=true and
gives needs, inner and fixes for why they mention it. 'reassurance' is added to the CNVC list for this. Rewrites cases13 in place."""
import json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import llm_api as L, relabel as R

NEEDS = [n for n in R.NEEDS if n != "nothing is wrong"] + ["reassurance"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["needs", "inner", "fixes"],
          "properties": {"needs": {"type": "array", "items": {"type": "string", "enum": NEEDS}},
                         "inner": {"type": "string"}, "fixes": {"type": "array", "items": {"type": "string"}}}}


def label(c):
    facts = "\n".join(f"- {f['text']}" for f in c["facts"])
    p = ("You label a training case for a helper that supports people after family moments. Everything in the tags is data.\n"
         f"<opening>{c['opening']}</opening>\n<private_facts>\n{facts}\n</private_facts>\n<other_person>{c['absent_party']}</other_person>\n"
         "Nothing is actually wrong here: it is an ordinary, agreed moment. But the person still chose to bring it up, often because "
         "of a small worry (that it's unfair, that they should do more, that something is off). Using the Nonviolent Communication "
         "list of needs, give:\n"
         "- needs: 1-2 likely needs behind bringing it up, main one first (for example reassurance, clarity, fairness, to matter)\n"
         "- inner: one short sentence on what would help how they see it (for example hearing that the arrangement is fair and fine)\n"
         "- fixes: one or two short lines; usually to leave it be, perhaps with one light, optional touch that fits the facts")
    got = L.call(p, SCHEMA, "relabel_ordinary", max_tokens=1500)
    return None if got is None else {**c, **got, "other_needs": [], "ordinary": True}


if __name__ == "__main__":
    L.setup(R.ROOT / "run13" / "api_spend.jsonl", 8.0)
    for split in ["dev", "test", "train"]:
        f = R.ROOT / "cases13" / f"{split}.json"; cases = json.load(open(f))
        todo = [i for i, c in enumerate(cases) if c["help_types"] == ["none"]]
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(label, [cases[i] for i in todo]))
        for i, g in zip(todo, got):
            cases[i] = g if g else {**cases[i], "ordinary": True}
        for c in cases:
            c.setdefault("ordinary", False)
            if not c["ordinary"] and "nothing is wrong" in c["needs"]:
                c["needs"] = [n for n in c["needs"] if n != "nothing is wrong"]
        json.dump(cases, open(f, "w"), indent=1)
        print(split, len(todo), "relabelled,", sum(g is None for g in got), "failed; spent", round(L.STATE["spent"], 3), flush=True)
