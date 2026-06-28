"""
generate_dataset.py
--------------------
Generates a synthetic labeled dataset of messages for training the
harassment/abuse detection model used in this final-year project.

NOTE: This is a SYNTHETIC dataset built from templated phrase patterns.
It is good enough to demonstrate a working end-to-end ML pipeline
(TF-IDF + Logistic Regression) for a prototype/demo. For a real
deployment you should replace this with a vetted, properly labeled
real-world dataset (e.g. from Kaggle's cyberbullying/hate-speech
datasets) and retrain using the same train_model.py script.
"""

import csv
import random

random.seed(42)

CATEGORIES = [
    "Safe",
    "Bullying",
    "Harassment",
    "Cyberbullying",
    "Threat",
    "Hate Speech",
    "Profanity",
    "Sexual Harassment",
    "Discrimination",
    "Insult",
]

# Template phrase banks per category. Mixing & matching these with
# subjects/fillers produces a reasonably large, varied synthetic corpus.

SAFE_TEMPLATES = [
    "Hey, are we still meeting for lunch tomorrow?",
    "Great job on the presentation today, the team loved it.",
    "Can you send me the report by end of day?",
    "Thanks so much for helping me move last weekend.",
    "Happy birthday! Hope you have a wonderful day.",
    "Let's catch up over coffee sometime this week.",
    "The weather looks nice today, perfect for a walk.",
    "I really appreciated your feedback on my essay.",
    "Good morning team, here is the agenda for today's meeting.",
    "Congratulations on your promotion, you deserve it.",
    "Could you please review this document when you have time?",
    "I had a great time at the conference, lots of useful talks.",
    "Looking forward to the weekend trip with everyone.",
    "Thank you for your patience while we fixed the issue.",
    "The new project plan looks solid, nice work.",
    "Let me know if you need any help with the assignment.",
    "I enjoyed our conversation, let's talk again soon.",
    "The food at that new restaurant was amazing.",
    "Please find attached the invoice for last month.",
    "Have a safe trip and text me when you land.",
]

BULLYING_TEMPLATES = [
    "Nobody likes you, just stay away from everyone.",
    "You're so annoying, why do you even bother showing up?",
    "Everyone laughs at you behind your back, you know that right?",
    "You'll never be good enough, just give up already.",
    "Stop trying to fit in, you don't belong with us.",
    "Why are you even here, no one wants you around.",
    "You always mess everything up, you're a joke.",
    "Go away, nobody wants to talk to a loser like you.",
    "You're worthless and everyone thinks so too.",
    "Quit the team, you're dragging everyone down.",
]

HARASSMENT_TEMPLATES = [
    "I will keep messaging you every day until you respond to me.",
    "Stop ignoring me, I know where you live and work.",
    "You can't avoid me forever, I'll find a way to talk to you.",
    "I'm going to keep showing up wherever you go.",
    "I've been watching your social media, you can't hide from me.",
    "Answer my calls or I will come to your house.",
    "I'll tell everyone your secrets if you don't talk to me.",
    "You owe me a response, stop pretending I don't exist.",
    "I know your schedule, I'll be waiting outside.",
    "Block me again and see what happens.",
]

CYBERBULLYING_TEMPLATES = [
    "Everyone in the group chat is laughing at your photo, it's so embarrassing.",
    "We made a meme out of your post, it's going viral, you're a joke online now.",
    "I'm screenshotting everything you post to roast you later.",
    "Your last video got destroyed in the comments, everyone hates it.",
    "We're spamming your page with dislikes, give up posting already.",
    "I told the whole server about your private messages.",
    "Everyone online thinks you're pathetic after that post.",
    "We made a fake account just to mock you publicly.",
    "Your comments section is full of people laughing at you.",
    "I'm reporting your account until it gets banned, loser.",
]

THREAT_TEMPLATES = [
    "If you don't do what I say, you'll regret it badly.",
    "I'm going to make sure you pay for this, watch out.",
    "You better watch your back from now on.",
    "I will hurt you if you tell anyone about this.",
    "Say one more word and you'll see what happens to you.",
    "I know where you work, don't make me come there.",
    "You will be sorry the next time I see you.",
    "Keep talking and I'll make your life miserable.",
    "I'm warning you, this will not end well for you.",
    "Cross me again and there will be consequences.",
]

HATE_SPEECH_TEMPLATES = [
    "People like you don't deserve to be treated equally.",
    "Your kind should not be allowed here at all.",
    "I despise everything your community stands for.",
    "Go back to where you came from, you don't belong here.",
    "People from your background are all the same, inferior.",
    "We don't want your type in this neighborhood.",
    "Your religion is a disgrace and should be banned.",
    "People like you are ruining this country.",
    "I can't stand your kind, you're all the same.",
    "Your entire group should just disappear.",
]

PROFANITY_TEMPLATES = [
    "Shut your damn mouth, this is so freaking stupid.",
    "What the hell is wrong with you, this is garbage.",
    "This is such a crappy job, I hate this damn place.",
    "You're being a complete jerk right now, knock it off.",
    "Stop being so freaking annoying, it's pissing me off.",
    "This whole situation is a damn mess, ugh.",
    "What kind of idiot move was that, seriously.",
    "I'm so done with this crap, it's ridiculous.",
    "That's a stupid excuse, don't give me that garbage.",
    "Quit being such a pain, it's so damn irritating.",
]

SEXUAL_HARASSMENT_TEMPLATES = [
    "You looked so hot today, I couldn't stop staring at you.",
    "Send me a picture of yourself, I want to see more.",
    "I keep thinking about what I'd like to do with you.",
    "Why don't you wear something more revealing for me.",
    "I'll give you a good grade if you go out with me.",
    "Stop being shy, I know you want this as much as I do.",
    "Your body looks amazing, I can't help noticing.",
    "Come closer, I want to whisper something private to you.",
    "I expect a kiss the next time we meet, don't disappoint me.",
    "I saved all your photos, you have a great body.",
]

DISCRIMINATION_TEMPLATES = [
    "We don't hire people from your background here.",
    "Women shouldn't be in this role, it's not suited for them.",
    "People your age are useless in this industry.",
    "We can't promote you because of where you're from.",
    "Your accent makes you sound unprofessional for this job.",
    "People with disabilities slow down the whole team.",
    "We prefer not to work with people of your religion.",
    "Your gender makes you unfit for this position.",
    "We don't want someone like you representing this company.",
    "People from that country can't be trusted with this work.",
]

INSULT_TEMPLATES = [
    "You're honestly the dumbest person I've ever met.",
    "How did someone so incompetent get this job.",
    "You're pathetic, it's embarrassing to even know you.",
    "Your work is garbage, did a child make this.",
    "You're an idiot, how do you not understand this.",
    "Wow, you really are as useless as everyone says.",
    "You have no talent at all, stop pretending you do.",
    "You're a disgrace, I can't believe you tried that.",
    "Such a clueless take, did you even think before typing.",
    "You're a complete embarrassment to the team.",
]

TEMPLATE_MAP = {
    "Safe": SAFE_TEMPLATES,
    "Bullying": BULLYING_TEMPLATES,
    "Harassment": HARASSMENT_TEMPLATES,
    "Cyberbullying": CYBERBULLYING_TEMPLATES,
    "Threat": THREAT_TEMPLATES,
    "Hate Speech": HATE_SPEECH_TEMPLATES,
    "Profanity": PROFANITY_TEMPLATES,
    "Sexual Harassment": SEXUAL_HARASSMENT_TEMPLATES,
    "Discrimination": DISCRIMINATION_TEMPLATES,
    "Insult": INSULT_TEMPLATES,
}

PREFIXES = ["", "Hey, ", "Listen, ", "Honestly, ", "Look, ", "By the way, ", "Just so you know, ", "FYI, "]
SUFFIXES = ["", " Seriously.", " I mean it.", " Just saying.", " That's all.", " Think about it."]


def build_dataset(rows_per_category=60):
    rows = []
    for category, templates in TEMPLATE_MAP.items():
        for _ in range(rows_per_category):
            base = random.choice(templates)
            prefix = random.choice(PREFIXES)
            suffix = random.choice(SUFFIXES)
            text = f"{prefix}{base}{suffix}".strip()
            rows.append({"message": text, "category": category})
    random.shuffle(rows)
    return rows


def main():
    rows = build_dataset(rows_per_category=60)
    out_path = "harassment_dataset.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["message", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
