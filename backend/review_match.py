"""Conservative equivalence checks for transferring a publisher's reviewed wording."""
import re
import numpy as np
from evidence_models import encode_texts, stance_scores

# Compare ordered quantities, dates, polarity, attribution and scope before running NLI.
CRITICAL = re.compile(
    r"[$£€₹]|\d+(?:[.,:/-]\d+)*%?|n't\b|\b(?:no|not|never|without|none|neither|nor|"
    r"can|could|may|might|should|would|will|must|only|some|any|either|each|all|every|"
    r"always|more|less|over|under|above|below|before|after|at least|at most|"
    r"claimed|alleged|reportedly|rumor|rumour|possibly|denied|plans|proposed|if|"
    r"thousand|million|billion|trillion|lakh|crore|percent|dollars?|rupees?|"
    r"january|february|march|april|june|july|august|september|october|november|december)\b")
NUMBERS = 'zero one two three four five six seven eight nine ten eleven twelve'.split()


def normalized(text):
    for i, word in enumerate(NUMBERS):
        text = re.sub(r'\b'+word+r'\b', str(i), text)
    return text


def compatible(left, right):
    a, b = normalized(left.casefold()), normalized(right.casefold())
    if CRITICAL.findall(a) != CRITICAL.findall(b):
        return False
    # Require all named anchors in the same order, including when a user types lowercase.
    def names(s):
        return [w.casefold() for w in re.findall(r"\b[A-Z][\w-]*", s)
                if w.lower() not in NUMBERS and w.lower() not in {'a','an','the','in','on','at','as','during','this','that','by','for'}]
    anchors = set(names(left) + names(right))
    def order(s):
        return [w for w in re.findall(r'\b[\w-]+', s.casefold()) if w in anchors]
    if order(left) != order(right):
        return False
    # A lowercase subject/object reversal can fool an entailment model too.
    shared = set(re.findall(r'\b\w{4,}\b', a)) & set(re.findall(r'\b\w{4,}\b', b))
    def ordered_words(text):
        return [w for w in re.findall(r'\b\w{4,}\b', text) if w in shared]
    return ordered_words(a) == ordered_words(b)


def equivalent(claim, reviewed):
    if any(len(s) > 320 or len(s.split()) < 4 or s.rstrip().endswith('?') for s in (claim, reviewed)):
        return False
    if not compatible(claim, reviewed):
        return False
    a, b = normalized(claim.casefold()), normalized(reviewed.casefold())
    try:
        vec = encode_texts([a, b])
        if vec is None or not float(vec[0] @ vec[1]) >= .82:
            return False
        scores = stance_scores([(a,b), (b,a)])
        return scores is not None and bool(np.all(scores[:, 0] >= .94))
    except (RuntimeError, ImportError, ValueError):
        return False
