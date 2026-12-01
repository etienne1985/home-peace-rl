"""The needs list used as the source of truth from run 14 on (user, 2026-11-30): the Center for Nonviolent Communication's
Needs Inventory, (c) 2005 CNVC, www.cnvc.org (copy read from a school handout, 2026-11-30). Fairness is not on it; when
someone says "fair", look for the need under it (equality, consideration, ease, effectiveness, support...)."""

NEEDS = {
    "connection": ["acceptance", "affection", "appreciation", "belonging", "cooperation", "communication", "closeness",
                   "community", "companionship", "compassion", "consideration", "consistency", "empathy", "inclusion",
                   "intimacy", "love", "nurturing", "respect/self-respect", "safety", "security", "stability", "support",
                   "to know and be known", "to see and be seen", "to understand and be understood", "trust"],
    "physical well-being": ["air", "food", "movement/exercise", "rest/sleep", "sexual expression", "safety", "shelter",
                            "touch", "water"],
    "honesty": ["authenticity", "integrity", "presence"],
    "play": ["joy", "humor"],
    "peace": ["beauty", "communion", "ease", "equality", "harmony", "inspiration", "order"],
    "autonomy": ["choice", "freedom", "independence", "space", "spontaneity"],
    "meaning": ["awareness", "celebration of life", "challenge", "clarity", "competence", "consciousness", "contribution",
                "creativity", "discovery", "efficacy", "effectiveness", "growth", "hope", "learning", "participation",
                "purpose", "self-expression", "stimulation", "to matter", "understanding"],
}
ALL = sorted({n for v in NEEDS.values() for n in v})
