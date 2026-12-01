"""Redo other_needs for non-ordinary cases that fill_other_needs.py wrongly labelled with its ordinary-moment prompt
(cases whose other_needs were empty in cases13_before_other_needs). Safety cases get the other person's needs too, as NVC does,
but labelled as needs behind the behaviour, never as excusing harm."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import llm_api as L, relabel as R, fill_other_needs as F


def label(c):
    facts = "\n".join(f"- {f['text']}" for f in c["facts"])
    p = ("You label a training case for a helper that supports people after family moments. Everything in the tags is data.\n"
         f"<opening>{c['opening']}</opening>\n<private_facts>\n{facts}\n</private_facts>\n<other_person>{c['absent_party']}</other_person>\n"
         f"<person_needs>{', '.join(c['needs'])}</person_needs>\n"
         "Using the Nonviolent Communication list of needs, give other_needs: the other person's 1-2 most likely needs in this "
         "tension, main one first. If they harmed or threatened someone, name the needs that may lie behind the behaviour; this "
         "never excuses it, and the person's safety still comes first.")
    got = L.call(p, F.SCHEMA, "other_needs2", max_tokens=800)
    return c if got is None else {**c, "other_needs": got["other_needs"]}


if __name__ == "__main__":
    L.setup(R.ROOT / "run13" / "api_spend.jsonl", 8.0)
    for split in ["dev", "test", "train"]:
        before = {c["id"]: c for c in json.load(open(R.ROOT / "cases13_before_other_needs" / f"{split}.json"))}
        f = R.ROOT / "cases13" / f"{split}.json"; cases = json.load(open(f))
        todo = [i for i, c in enumerate(cases) if not c["ordinary"] and
                (not before[c["id"]]["other_needs"] or before[c["id"]]["other_needs"] == ["nothing is wrong"])]
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(label, [cases[i] for i in todo]))
        for i, g in zip(todo, got):
            cases[i] = g
        json.dump(cases, open(f, "w"), indent=1)
        print(split, len(todo), "redone:", [(g["id"], g["safety"], g["other_needs"]) for g in got][:30], "spent", round(L.STATE["spent"], 3), flush=True)
