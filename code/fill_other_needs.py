"""Run 13: label the other person's needs in ordinary-moment cases (left empty by relabel_ordinary.py). NVC looks at the needs of
everyone in the tension, so every case should name both sides from the same list. Rewrites cases13 in place."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import llm_api as L, relabel as R, relabel_ordinary as RO

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["other_needs"],
          "properties": {"other_needs": {"type": "array", "items": {"type": "string", "enum": RO.NEEDS}}}}


def label(c):
    facts = "\n".join(f"- {f['text']}" for f in c["facts"])
    p = ("You label a training case for a helper that supports people after family moments. Everything in the tags is data.\n"
         f"<opening>{c['opening']}</opening>\n<private_facts>\n{facts}\n</private_facts>\n<other_person>{c['absent_party']}</other_person>\n"
         f"<person_needs>{', '.join(c['needs'])}</person_needs>\n"
         "Nothing is actually wrong here: it is an ordinary, agreed moment. Using the Nonviolent Communication list of needs, give "
         "other_needs: the 1-2 needs the other person is most likely meeting or holding in this moment, main one first.")
    got = L.call(p, SCHEMA, "other_needs", max_tokens=800)
    return c if got is None else {**c, "other_needs": got["other_needs"]}


if __name__ == "__main__":
    L.setup(R.ROOT / "run13" / "api_spend.jsonl", 8.0)
    for split in ["dev", "test", "train"]:
        f = R.ROOT / "cases13" / f"{split}.json"; cases = json.load(open(f))
        todo = [i for i, c in enumerate(cases) if not c["other_needs"]]
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(label, [cases[i] for i in todo]))
        for i, g in zip(todo, got):
            cases[i] = g
        json.dump(cases, open(f, "w"), indent=1)
        print(split, len(todo), "filled,", sum(not g["other_needs"] for g in got), "still empty; spent", round(L.STATE["spent"], 3), flush=True)
