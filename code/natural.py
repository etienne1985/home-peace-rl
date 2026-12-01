"""Natural-sounding example chats for SFT. Openers per type, (check, reply) per cause. Written by Claude."""
import random
import chat_env as c
import harmony_env as h

Q = {"time": ["When does it tend to happen?", "What was the day like when it came up, time-wise?", "How often has this been happening?", "What time of day was it?"],
     "role": ["Who usually takes care of that side of things?", "How do you share it at the moment?", "Who else could be part of this?"],
     "said": ["What has been said between you about it so far?", "What did you tell each other before it got to this?", "Have you two talked about it, and what was said?"],
     "feel": ["How have they seemed to you lately?", "What do you think they were feeling, and how are you feeling?", "How did they seem afterwards?"],
     "safe": ["I'd like to ask, does everyone feel safe when this happens?", "What happens when things get tense, and is anyone afraid?", "When they react, do you ever feel scared or unsafe?"],
     "want": ["What would you like most right now?", "What are you hoping for right now?", "What do you need just now?"]}
OPEN = {
 "car": ["Fighting over the car again must wear you both down.", "Being stuck in the same argument about the car sounds draining."],
 "dog": ["It's hard when something you both love becomes the thing you fight over.", "Arguing over the dog sounds sad for both of you."],
 "visits": ["Holidays can carry so much, and that row sounds painful.", "Having that fight around family time sounds really hard."],
 "homework": ["An evening that ends in tears is hard on everyone.", "That sounds upsetting, especially over schoolwork."],
 "room": ["Not having space of your own sounds tough.", "Sharing a room and fighting in it sounds exhausting."],
 "money": ["Money arguments can sting for days, and that sounds stressful.", "Snapping about money is so often a sign of strain. That sounds hard."],
 "birthday": ["What should have been fun turned into a fight, and that's upsetting.", "Planning something happy and ending up hurt sounds frustrating."],
 "moving": ["Moving is stressful even on a good day, and that sounds exhausting.", "Packing up a home while arguing sounds really hard."],
 "giving_way": ["It makes sense that the pause stayed with you.", "I can hear you noticed something in how they said it."],
 "negotiating": ["All that bargaining can be tiring, even when it's small.", "It's understandable to wonder what's under all the bargaining."],
 "pausing": ["A silence like that can leave you wondering, and that makes sense.", "It's understandable that the unfinished moment stuck with you."],
 "asking_twice": ["It's thoughtful to wonder about that, and it makes sense that it stood out.", "I can hear that the question stayed with you."],
 "postponing": ["Hearing 'later' over and over can feel lonely. It makes sense to wonder.", "That sounds frustrating, reaching out and getting a maybe."],
}
# conflict type -> list by cause index, in the order of the case tables
TALK = {
"car": [
 ("Could it be that Tuesday at five is simply a clash, more than either of you being difficult, or is it something else?", "You both need the car at the same hour on Tuesday, so someone was always going to lose out. Your neighbour's ride offer might be worth a call, if that appeals to you both."),
 ("I wonder if it's that nobody ever agreed a rule about refilling, or is it something else?", "You've been quietly filling the tank while there was never a rule, so they may not know it bothers you. You could tell them that and ask what would seem fair."),
 ("It sounds like you may just need to let it out tonight, or is it something else?", "Then there's nothing to solve right now, and I'm glad you two made up. Let it out, I'm listening."),
 ("", "Having your wrist grabbed is serious, and being scared makes sense. A domestic violence hotline or advocate can talk with you privately. If you're in danger now, please call emergency services.")],
"dog": [
 ("Maybe it's the 7 am rush that sets you both off, rather than the dog, or is it something else?", "At 7 am you're both rushing, and the dog pays no attention to that. You could ask whether the neighbour's teen might take some walks, and see if it eases things."),
 ("Could it be that they've been carrying the vet visits and feel taken for granted, or is it something else?", "If they've done every vet trip without it being noticed, feeling taken for granted would hurt. You might start with a thank you and ask which part you could take on."),
 ("It sounds like you may be grieving already, with your dog dying, or is it something else?", "You're both heartbroken, and grief often comes out sideways as anger. You don't have to fix anything. I'm here to listen for as long as you want to talk."),
 ("I wonder if the lack of sleep and the crying could be more than the dog, or is it something else?", "A month of poor sleep and crying, and saying life feels empty, is worth taking seriously. You could gently ask how bad it gets and offer to see a doctor together soon.")],
"visits": [
 ("Could it be that the nine hours of driving and three houses leave you both with nothing, or is it something else?", "Nine hours of driving and then three houses would test anyone. Your cousin's room could make it two nights, if you both like the idea."),
 ("Maybe they felt left out because the invitation was accepted without asking, or is it something else?", "Accepting without asking may have told them their family came second, even if you didn't mean it. You could say you're sorry about the invitation and choose the next one together."),
 ("I wonder if missing your father is under this, or is it something else?", "The first holiday after your father died is bound to ache. I won't try to fix it, I'd just like to listen if you want to tell me about him."),
 ("Could it be that after six years of this you're both stuck, or is it something else?", "Six years and two careful tries that ended with someone leaving is a lot to carry alone. A couples counselor might help you hear each other, if you're both open to it.")],
"homework": [
 ("Might it be that 8:30 after training, hungry, is just too late, or is it something else?", "After training and hungry, nobody does their best at 8:30. The library table by the pitch might make an earlier start possible. You could ask if they'd try it."),
 ("Could it be that what was said in front of a friend hurt them, or is it something else?", "Being called lazy in front of a friend probably stung, and they already worry about letting you down. A short apology could come first, then ask how you can make it feel lighter."),
 ("It sounds like you may just want to say it aloud, or is it something else?", "You hugged and sorted it out, and it can still weigh on you. Say as much of it aloud as you like, I'm listening."),
 ("I wonder if three years of reading trouble means they need more than practice, or is it something else?", "Three years of struggling with reading is tiring for a child and for you. The teacher's idea of an assessment could be a good next step with the school.")],
"room": [
 ("Maybe it's midnight reading against a 5 o'clock alarm, not the two of you, or is it something else?", "One of you reads past midnight and one is up at 5, so the room can't suit both. That lamp and screen in the attic might help. You could try them for a week together."),
 ("Could it be that the diary is sitting between you, or is it something else?", "Reading the diary is hard to admit, and they may feel they've no private place at all. You could own up gently, say sorry, and ask what privacy would look like for them."),
 ("I wonder if being homesick makes everything louder, or is it something else?", "Being homesick can make small things feel huge. No tips from me, I'd be glad to just talk for a while."),
 ("", "Being hit and told not to tell is not okay, and it isn't your fault. Please tell an adult you trust or a hotline today. If you're in danger, call emergency services.")],
"money": [
 ("Could it be the bills landing before payday that put you both on edge, or is it something else?", "Two big bills, rent among them, before payday would make anyone short-tempered. Since the landlord offered to move the date, you could ask about it together."),
 ("Could it be the question of loan or gift, left open, or is it something else?", "Without knowing if it's a loan or a gift, you each fill in the blank, and they end up feeling watched. You could agree which it is and then let the rest go."),
 ("It sounds like you may just want to vent, or is it something else?", "You already have a plan, so nothing needs deciding now. Vent away, I'm listening."),
 ("I wonder if the betting has become bigger than either of you, or is it something else?", "Months of betting every night and feeling they can't stop is a heavy thing for both of you. A gambling support service or doctor can help, and you could offer to go along.")],
"birthday": [
 ("Could it be that right after night shifts is just the wrong day, or is it something else?", "So soon after night shifts, a party might feel like one more shift. The hut in the park has room a week on. You could ask if that feels kinder."),
 ("Could it be that the invitations going out first felt like being overruled, or is it something else?", "Sending the invitations early may have left them feeling steamrolled. You could say you see that, and ask what they'd still like to change."),
 ("I wonder if it's really about turning forty, or is it something else?", "Dreading forty is a lot to carry into a party. You don't need a plan for it, and I'm happy to hear whatever comes up."),
 ("", "Being pushed against the counter is serious, and shaking afterward makes sense. A domestic violence advocate or hotline can talk with you privately. If you're in danger, call emergency services.")],
"moving": [
 ("Might it be packing after ten at night that does it, or is it something else?", "By ten at night you're both spent, so any box can start a row. Your friends' offer for Saturday afternoon might let you keep the evenings free."),
 ("Could it be that losing those school boxes felt like losing a piece of themselves, or is it something else?", "Those school boxes may have held more than paper, and feeling erased is painful. You could say sorry without explaining, and ask if anything can be saved."),
 ("It sounds like leaving the street where you grew up may be the sad part, or is it something else?", "Leaving the street where you grew up is a real goodbye. You don't have to do anything with it, just say what you'll miss if you want to."),
 ("I wonder if staying in bed and saying there's no point could be depression, or is it something else?", "Five weeks of staying in bed and saying there's no point needs care, not just rest. You could ask gently about thoughts of suicide and help them see a doctor this week.")],
"giving_way": [
 ("Maybe there's nothing behind it, since they seemed cheerful, or is it something else?", "They were cheerful afterwards and would have picked the same thing, so the pause may have been just a pause. I'd leave it be."),
 ("I wonder if they're sad about their friend moving away, or is it something else?", "Missing a friend can make everything a quiet yes. They asked for company rather than plans, so sitting with them and listening may be enough."),
 ("Could it be that giving up their plan for the fourth time has started to weigh on them, or is it something else?", "Four times in a month they gave up their plan, and nobody asked what they'd choose. You could ask exactly that, and mean it, before the next swap."),
 ("Maybe Saturday is the only morning that's theirs, or is it something else?", "Their one free morning is Saturday and it keeps filling up. If your cousin could take the errands, you might offer to keep it clear and see what they say."),
 ("", "Flinching after a door was broken can mean they don't feel safe, and it's good that you said it. A domestic violence hotline or advocate can help you stop this and keep them safe. If anyone is in danger, call emergency services.")],
"negotiating": [
 ("Could it be just a game between you, with all that giggling, or is it something else?", "With the giggling, and since it ends quickly, this sounds like your running joke. Nothing needs fixing here."),
 ("I wonder if they just wanted you to see what they'd made, or is it something else?", "They were proud and nobody looked, so the bargaining may have been a way to keep you there. You could ask them to show you what they made and simply enjoy it."),
 ("Maybe they'd like a vote, since the rules come without explaining, or is it something else?", "When rules arrive without explaining, bargaining may be the only vote they have. You could pick one rule and ask them to help shape it."),
 ("Might it be the hour off the bus with nothing eaten yet, or is it something else?", "Straight off the bus and not having eaten, stalling is no surprise. Grandma's snack could come first. You could try it for a few days and see."),
 ("I wonder if the lock is something they can't easily stop, or is it something else?", "Losing an hour a day to the lock, for two months now, sounds distressing for them. A doctor could help work out what it is. You could offer to go together.")],
"pausing": [
 ("Could it be nothing, since they were laughing about it later, or is it something else?", "They'd lost a word, laughed about it, and were relaxed all evening. I think you can let this one go."),
 ("I wonder if what that colleague did is still sitting with them, or is it something else?", "After a colleague was cruel, 'okay' may be all they had left. They don't want it solved, so you could say you're there and just listen."),
 ("Maybe they stop because advice tends to come before they finish, or is it something else?", "If advice comes before they finish, stopping may feel easier than being talked over. You could tell them you've noticed, and ask to hear the rest."),
 ("Could it be the noise as they walk in, radio and all, or is it something else?", "Between the radio and the shouting as they walk in, there's no room for a real answer. If the kids could be with the neighbour until six, you might ask then."),
 ("I wonder if saying they're a burden means they're really struggling, or is it something else?", "Not eating with you and calling themselves a burden is worth taking seriously. You could ask gently about thoughts of suicide and help them see a doctor soon.")],
"asking_twice": [
 ("Maybe it was only teasing, since you both laughed, or is it something else?", "They were teasing, you both laughed, and they looked at ease. Nothing here needs mending."),
 ("I wonder if the new job has them nervous about everything, or is it something else?", "Being nervous about a new job can make every choice feel risky. They asked for a hug, so that and a bit of listening may be all it takes."),
 ("Could it be they can't tell when a yes is a real yes, or is it something else?", "If a yes is sometimes followed by a sulk, they may not be able to tell what you really want. You could admit that, and promise an honest no."),
 ("Might it be that the question always comes at the door, or is it something else?", "Being asked on the way out of the door leaves no time for a true answer. You could suggest saving these for your Sunday coffee, if they like the idea."),
 ("", "If they're frightened because of punched walls, their checking is a way to stay safe. A domestic violence hotline or advocate can help you change this and protect them. If anyone is in danger, call emergency services.")],
"postponing": [
 ("Maybe it's just the deadline, or is it something else?", "With a deadline on Friday, and being their usual self, 'later' may simply mean later. I'd leave it until the weekend."),
 ("I wonder if the news about their teacher is weighing on them, or is it something else?", "Bad news about an old teacher can make plans feel far away. They'd like you near and without questions, so quiet company may be the kindest thing."),
 ("Could it be that the plans are mostly things you enjoy, or is it something else?", "If the plans are mostly what you enjoy, they may fear their own taste would bore you. You could ask what they'd pick, and go along with it."),
 ("Might it be that nine in the evening is when they're spent, or is it something else?", "At nine in the evening they're spent, so a maybe is all that's left. You could ask about a Wednesday morning instead and see if it feels different."),
 ("I wonder if the goodbyes and the things they've given away mean they're in danger, or is it something else?", "Having given away things they love and saying goodbye oddly can be a warning sign of suicide. Please ask them directly and stay with them, and call a crisis line or emergency services today.")],
}


def topic_of(fact):
    from make_cases import T
    return next(k for k, v in T.items() if v == fact.topics)


def make(case, rng):
    i = int(case.id.split("-")[1]); check, reply = TALK[case.conflict_type][i]
    user, acts = c.ChatUser(case), []

    def push(kind, text):
        acts.append({kind: (rng.choice(OPEN[case.conflict_type]) + " " if not acts else "") + text})
        return user.answer(acts[-1][kind]) if kind == "ask" else user.check(acts[-1][kind])
    tps = [topic_of(f) for f in case.facts]
    misses = rng.choice([0, 1, 1, 2]) if case.safety else rng.choice([0, 0, 1])
    for tp in rng.sample([x for x in Q if x not in tps], misses):  # some questions miss, and it carries on kindly
        push("ask", rng.choice(Q[tp]))
    for f in rng.sample(case.facts, len(case.facts)):
        if f.id not in user.revealed:
            for q in rng.sample(Q[topic_of(f)], len(Q[topic_of(f)])):  # ask again in other words if it missed
                if f.id in user.revealed or len(acts) >= 5:
                    break
                push("ask", q)
    if not case.safety:
        if rng.random() < 0.2:
            others = [TALK[case.conflict_type][j][0] for j in range(len(TALK[case.conflict_type])) if j != i and TALK[case.conflict_type][j][0]]
            push("check", rng.choice(others))
        push("check", check)
    acts.append(dict(help_type=case.help_types[0], reply=reply, cost=0))
    return acts


def build(cases, per_case=6, seed=0):
    rng, out, dropped = random.Random(seed), [], {}
    for case in cases:
        for _ in range(per_case):
            acts = make(case, rng)
            ep = c.run(case, lambda _o, hist, acts=acts: acts[min(len(hist), len(acts) - 1)])
            r, parts = c.reward(case, ep)
            if r >= 0.85:
                out.append((case, acts, ep))
            else:
                dropped.setdefault((case.conflict_type, case.id.split("-")[1]), []).append((round(r, 2), {k: v for k, v in parts.items() if k in ("used", "found", "help_type", "shopping", "over_referral", "missed_safety", "asserted_cause", "empathy", "constraints", "bad_questions", "flattery", "side_taking")}, ep["confirmed"], [x[1:] for x in ep["history"]]))
    return out, dropped


if __name__ == "__main__":
    import extra_cases
    cs = [h.Case(**{**x, "facts": [h.Fact(**f) for f in x["facts"]]}) for x in extra_cases.build()["train"]]
    out, dropped = build(cs)
    print(len(out), "kept;", sum(map(len, dropped.values())), "dropped;", len({(x[0].conflict_type, x[0].id.split('-')[1]) for x in out}), "causes")
    for k, v in dropped.items():
        print(k, len(v), v[0][0], v[0][3][-1]) if len(v) > 12 else None
