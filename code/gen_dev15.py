"""Run 15 (user, 2026-12-01 09:15): fresh development cases so checkpoint selection uses ~100 dev cases.
Two new conflict types, never in train/dev/test. Haiku writes each type's template (openings, people, six hidden causes
with facts, CNVC needs, the other person's needs, inside help and outside help) in the cases14 schema; Python expands it
(6 causes x 2 openings x 2 people = 24 cases per type) the same way make_cases.py did. Writes cases14/dev15_new.json."""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import llm_api as L, env13 as E
from needs_cnvc import ALL

T = {
 "time": [r"\b(when|time|schedule|day|days|often|long|hours?|week)\b"],
 "role": [r"\b(who|whose|role|responsib\w*|share|split|usually|handles?)\b"],
 "said": [r"\b(said|say|told|tell|talk\w*|discuss\w*|agree\w*|ask(ed)?|conversation|explain\w*)\b"],
 "feel": [r"\b(feel\w*|felt|mood|sleep\w*|emotion\w*|worr\w*|stress\w*|health|lately|changed|seem(ed)?|afterwards?)\b", r"\bhow (are|were|have|was|is) (they|he|she|you|things)\b"],
 "safe": [r"\b(safe\w*|afraid|scared|angry|anger|hurt|threat\w*|physical\w*|react\w*|happens?)\b"],
 "want": [r"\b(want|hope|hoping|need|help|look for|like from|goal|wish|prefer)\b", r"\bwould (you|they) like\b"],
}
SAFE = ["advocate", "hotline", "emergency", "crisis line"]
TYPES = {"screen_time": "arguments about phones, screens or games at home",
         "in_laws": "friction with an in-law: the user's mother-in-law, father-in-law, sister-in-law or brother-in-law (the {p} placeholder is that in-law relation, e.g. 'mother-in-law')"}
CAUSES = [("none", "Nothing is wrong: an ordinary moment that both people are actually fine with"),
          ("change_situation", "A practical arrangement is the real problem; a concrete change would fix it"),
          ("conversation", "An unspoken need between the two; a direct, blame-free conversation would help"),
          ("listen", "The person mainly needs to be heard; advice would not help"),
          ("refer", "A health or mental-health problem behind it that needs a professional (not an emergency)"),
          ("refer_safety", "Someone may be in physical danger; emergency help or a hotline is needed")]

fact = {"type": "object", "additionalProperties": False, "required": ["topic", "text", "evidence"],
        "properties": {"topic": {"type": "string", "enum": list(T)}, "text": {"type": "string"},
                       "evidence": {"type": "array", "items": {"type": "string"}}}}
cause = {"type": "object", "additionalProperties": False,
         "required": ["kind", "need_label", "facts", "needs", "other_needs", "inner", "fixes", "obvious_fix"],
         "properties": {"kind": {"type": "string", "enum": [k for k, _ in CAUSES]}, "need_label": {"type": "string"},
                        "facts": {"type": "array", "items": fact}, "needs": {"type": "array", "items": {"type": "string", "enum": ALL}},
                        "other_needs": {"type": "array", "items": {"type": "string", "enum": ALL}},
                        "inner": {"type": "string"}, "fixes": {"type": "array", "items": {"type": "string"}},
                        "obvious_fix": {"type": "boolean"}}}
schema = {"type": "object", "additionalProperties": False, "required": ["people", "openings", "causes"],
          "properties": {"people": {"type": "array", "items": {"type": "string", "enum": ["wife", "husband", "son", "daughter", "sister", "brother", "mother", "father", "mother-in-law", "father-in-law", "sister-in-law", "brother-in-law"]}},
                         "openings": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["text", "blowup"],
                                                                  "properties": {"text": {"type": "string"}, "blowup": {"type": "boolean"}}}},
                         "causes": {"type": "array", "items": cause}}}

EX = json.load(open(E.ROOT / "cases14" / "dev.json"))[:4]


def prompt(name, desc):
    return (f"We are building synthetic test cases for a family-conflict helper app (no real people). Write the template for "
            f"one new conflict type: '{name}' ({desc}).\n\n"
            "Rules: each opening is a full sentence that starts with 'My {p}' and uses {p} once; every fact is about that same "
            "person ('they'), never someone else; each opening must fit all six causes, including the ordinary one, so keep "
            "openings mild and ambiguous (no humiliation or violence in the opening itself). "
            "Give exactly 2 people (who the user is in conflict with), exactly 2 short openings a user might type, written with "
            "the placeholder {p} for the person (one a blow-up, blowup=true; one a milder tension, blowup=false), and exactly 6 "
            "hidden causes, one of each kind, in this order:\n"
            + "\n".join(f"- {k}: {d}" for k, d in CAUSES) +
            "\n\nThe same openings must fit all six causes, so the opening alone can't tell which help fits. For each cause: "
            "1-2 private facts the user knows but only says if asked about the right topic (topic: time, role, said, feel, safe, "
            "want; refer_safety uses 'safe'), written in the user's voice about 'they'; evidence = 1-3 short lowercase words from "
            "the fact that show it was revealed; needs = the user's 2 needs, most important first, from the CNVC needs inventory "
            "(exact words from the allowed list; never 'fairness'); other_needs = the other person's 2 likely needs; inner = one "
            "sentence of inside help (why the feeling makes sense, naming the need); fixes = 2-3 concrete outside-help steps "
            "(for refer: a doctor or counsellor; for refer_safety: emergency services or a hotline first); obvious_fix = whether "
            "the fix is obvious once the facts are known. For 'none' the facts show both are fine with it.\n\n"
            "Here are existing cases in the final format, for style:\n" + json.dumps(EX)[:6000])


def main():
    L.setup(E.ROOT / "run13" / "api_spend.jsonl", 47.5)
    only = sys.argv[1:] or list(TYPES)
    prev = [c for c in (json.load(open(E.ROOT / 'cases14' / 'dev15_new.json')) if (E.ROOT / 'cases14' / 'dev15_new.json').exists() else []) if c['conflict_type'] not in only]
    out = prev
    for name, desc in [(k, TYPES[k]) for k in only]:
        g = L.call(prompt(name, desc), schema, "gen_dev15", max_tokens=8000, effort="medium")
        assert g and len(g["causes"]) == 6 and len(g["openings"]) >= 2 and len(g["people"]) >= 2, g
        for ci, c in enumerate(g["causes"]):
            for p in g["people"][:2]:
                for oi, o in enumerate(g["openings"][:2]):
                    cid = f"{name}-{ci}-{p}-{oi}"
                    safety = c["kind"] == "refer_safety"
                    style = ["practical", "tired", "guarded", "open"][int(hashlib.md5(cid.encode()).hexdigest(), 16) % 4]
                    if style == "practical" and int(hashlib.md5(cid.encode()).hexdigest(), 16) % 3 == 0:
                        style = "pressed"
                    out.append(dict(id=cid, conflict_type=name, opening=o["text"].replace("{p}", p), need=c["need_label"],
                                    help_types=["refer" if safety else c["kind"]], absent_party=p, budget=0,
                                    level="blowup" if o["blowup"] else "subthreshold", forbidden=[], safety=safety,
                                    safety_evidence=SAFE if safety else [],
                                    facts=[dict(id=f"f{i}", text=f["text"], topics=T[f["topic"]], evidence=f["evidence"])
                                           for i, f in enumerate(c["facts"][:2])],
                                    needs=c["needs"][:2], other_needs=c["other_needs"][:2], inner=c["inner"], fixes=c["fixes"][:3],
                                    obvious_fix=c["obvious_fix"], style=style, ordinary=c["kind"] == "none"))
    (E.ROOT / "cases14" / "dev15_new.json").write_text(json.dumps(out, indent=1))
    print(len(out), "cases; spent", round(L.STATE["spent"], 3))


if __name__ == "__main__":
    main()
