"""Run 13: a bank of NVC ideas for the helper (user, 2026-11-28). Each entry has: when to use it, the idea, a casual line the
helper can adapt, and a source. Short quotes are included only where a search found them attributed to Rosenberg or CNVC
(quote_checked=True means found in a secondary source, not checked against the book). Everything else is a paraphrase.
Lines are written casually, without NVC terms, so they can be used without the "There's an idea from Nonviolent
Communication that..." attribution, which is limited per session (see prompts13.nvc_budget)."""

BANK = [
    dict(id="blame_unmet_need", when="blame, criticism or anger at the other person",
         idea="Criticism and blame are usually an unmet need coming out sideways.",
         line="When we're hurt it often comes out as blame, but underneath there's usually something we really need.",
         quote="every criticism, judgment... is a tragic expression of an unmet need", source="Rosenberg, talk transcript",
         quote_checked=True),
    dict(id="trigger_not_cause", when="the person believes the other made them feel this way",
         idea="What others do is the trigger of a feeling, not its cause; the cause is our own need.",
         line="What she did set it off, but the feeling comes from what matters to you. That's good news: it means there's more "
              "than one way to get it.", source="Rosenberg, Nonviolent Communication, ch. 5 (paraphrase)"),
    dict(id="blame_no_alternative", when="before suggesting what to say about a hurt, when blame is likely",
         idea="Blame tends to come when we feel only the other person can meet our need and see no alternative.",
         line="Blame tends to show up when it feels like only she can give us what we need. Finding another way to meet it "
              "first takes the pressure off, for both of you.", source="user's framing, consistent with NVC ch. 5"),
    dict(id="faux_feelings", when="they use forgotten, ignored, let down, disrespected and the like",
         idea="Such words are judgments of the other person dressed up as feelings; under them are real feelings.",
         line="'Forgotten' is partly a story about what she did. Underneath, the feeling might be lonely or sad, and that's "
              "much easier for her to hear.", source="NVC feelings vs evaluations handouts", quote_checked=True),
    dict(id="loneliness_universal", when="loneliness, feeling unseen or left out",
         idea="Naming a feeling as universal validates it and takes the blame out: nothing is wrong with anyone.",
         line="Loneliness is something everyone feels sometimes. It doesn't mean anything's wrong with you, or that she "
              "failed you.", source="user's guidance 2026-11-28; NVC: feelings point to needs (paraphrase)"),
    dict(id="feelings_universal", when="any feeling they've just recognised (tired, frustrated, missing someone, worried)",
         idea="Every feeling is a normal human signal of a need; normalising it is validating.",
         line="That's such a human feeling. It's just telling you something matters to you, like rest, or being close.",
         source="NVC: feelings as signals of met or unmet needs (paraphrase)"),
    dict(id="self_connection", when="optional, only if they have engaged with feelings themselves and are not tired (offer once, as a choice)",
         idea="Self-empathy: connecting with our own feeling and need before speaking softens it and frees us from blame.",
         line="Want to try something that often takes the sting out? Just let yourself feel it for a minute, nothing to fix. "
              "What's left is usually a wish to be close, and that's easier to say. Totally fine to skip it.",
         source="CNVC on self-empathy; Wikipedia, Nonviolent Communication (self-empathy)", quote_checked=True),
    dict(id="mourning", when="disappointment, something that didn't happen as hoped",
         idea="Mourning in NVC: grieving an unmet need without blame is painful but clean.",
         line="It's okay to be sad it didn't go the way you hoped. Letting yourself feel that, without blaming anyone, "
              "usually helps it pass.", quote="painful, but it is not caustic",
         source="nonviolentcommunication.com, NVC and grief", quote_checked=True),
    dict(id="gratitude", when="after the sting eases, before a request",
         idea="Appreciation: noticing what the other person does bring makes asking easier.",
         line="Once it eases a bit, it can help to notice what she does bring. It's easier to ask for more from there.",
         source="Rosenberg, Nonviolent Communication, ch. 13 (paraphrase)"),
    dict(id="request_vs_demand", when="planning what to ask for",
         idea="A request can be refused; if a no would bring blame or punishment, it is heard as a demand.",
         line="A request is something she can say no to. If a no would start a fight, it's really a demand, and people push "
              "back on demands.", quote="received as demands when others believe they will be blamed or punished",
         source="Rosenberg, Nonviolent Communication, ch. 6", quote_checked=True),
    dict(id="positive_request", when="the person wants the other to stop doing something",
         idea="Ask for what you'd like, not for what to stop.",
         line="Asking for what you'd like works better than what to stop: 'Could we plan my birthday together?' rather than "
              "'Don't forget again.'", source="Rosenberg, Nonviolent Communication, ch. 6 (paraphrase)"),
    dict(id="small_request", when="the request is vague or big",
         idea="Requests work best when specific and doable now.",
         line="Small and specific works best: one thing she could actually do this week.",
         source="Rosenberg, Nonviolent Communication, ch. 6 (paraphrase)"),
    dict(id="no_mind_reading", when="drafting words to say; the words describe what the other person felt, valued or meant",
         idea="Interpretations of the other person's motives are evaluations, not observations, and are heard as blame.",
         line="Saying 'it didn't feel like a priority to you' is a guess about her, and she'll hear it as blame. 'I felt sad "
              "on my birthday, and I'd love to feel celebrated' says the same thing about you.",
         source="Rosenberg, Nonviolent Communication, ch. 3 and 5 (observation vs evaluation; paraphrase)"),
    dict(id="own_need", when="drafting words to say",
         idea="State the need as your own, without saying what the other did wrong.",
         line="'I'd love to feel celebrated' says what you need without saying what she did wrong.",
         source="Rosenberg, Nonviolent Communication, ch. 5 (paraphrase)"),
    dict(id="observation", when="drafting words to say; 'always' or 'never' show up",
         idea="Observe without evaluating: describe what happened as a camera would.",
         line="Describe what happened the way a camera would, without 'always' or 'never'. It's much harder to argue with.",
         source="Rosenberg, Nonviolent Communication, ch. 3 (paraphrase)"),
    dict(id="empathy_first", when="before or during the conversation with the other person",
         idea="People hear us better once they feel heard; we need empathy to give empathy.",
         line="People hear us better once they feel heard. Asking how it's been for her first can open the door.",
         quote="we need empathy to give empathy", source="Rosenberg, quoted by the University of Innsbruck peace studies page",
         quote_checked=True),
    dict(id="her_side", when="the person reads the other's behaviour as not caring",
         idea="The other person's behaviour is about their own needs and situation, usually not about us.",
         line="Her being late might be more about her day than about how much you matter to her. Worth finding out.",
         source="NVC practice (paraphrase)"),
    dict(id="save_face", when="the other person may feel embarrassed or criticised",
         idea="Fit the words to the other person's needs, such as saving face.",
         line="If she might feel embarrassed, a light touch, even a little joke, lets her make it right without losing face.",
         source="NVC practice: considering the other person's needs (paraphrase)"),
    dict(id="timing", when="planning when to raise something",
         idea="Choose a moment when both can listen.",
         line="Pick a calm moment when you both have time, not when one of you is tired or rushing.",
         source="NVC practice (paraphrase)"),
    dict(id="check_landing", when="after saying something hard",
         idea="A connection request turns a statement into a conversation.",
         line="After you say it, asking 'how does that land for you?' makes it a conversation rather than a verdict.",
         source="NVC practice: connection requests (paraphrase)"),
    dict(id="not_to_change", when="the person wants the other to change",
         idea="NVC's aim is not to get our way but a connection where both people's needs matter.",
         line="The aim isn't to change her. It's to find a way you both get what you need.",
         source="Rosenberg, Nonviolent Communication, ch. 6 (paraphrase)"),
    dict(id="hearing_no", when="the other may refuse or get defensive",
         idea="Answer a no with empathy, not persuasion; it shows the request was real.",
         line="If she says no or gets defensive, getting curious about what's going on for her usually goes further than "
              "pushing.", source="Rosenberg, as summarised by Shortform, NVC requests", quote_checked=True),
    dict(id="self_judgment", when="guilt about how they reacted",
         idea="Mourning and self-forgiveness instead of self-judgment after a mistake.",
         line="Beating yourself up about how you reacted doesn't help much. Noticing what you needed in that moment does.",
         quote="mourning and self-forgiveness", source="Rosenberg, quoted in Connext Coaching newsletter", quote_checked=True),
    dict(id="anger_should", when="anger, 'she should have'",
         idea="Anger often comes from a 'should' in our heads; the need under it is easier to talk about.",
         line="Anger often hides a 'she should have' in our heads. The need under it is much easier to talk about.",
         source="Rosenberg, Nonviolent Communication, ch. 10 (paraphrase)"),
    dict(id="needs_vs_strategies", when="the person is stuck on one specific fix",
         idea="A need can be met by many strategies; don't confuse the need with one way of meeting it.",
         line="Being on time is one way to show care, but there are others. What matters is feeling you matter to her.",
         source="Rosenberg, needs vs strategies (paraphrase)"),
]


def text():
    """The bank as a compact block for the helper prompt: when -> casual line."""
    return "\n".join(f"- When {b['when']}: {b['line']}" for b in BANK)
