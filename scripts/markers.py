"""Overthinking markers penalized by the logit penalty of Lotfi et al., arXiv:2606.00206, App. (token lists).

The paper lists 50 tokens, all with a leading space. "paper" uses exactly those. In the Qwen
tokenizer " recheck" is two tokens (" re" + "check"), so it is skipped rather than penalizing " re".
"paper+nospace" (our extension, not in the paper) also penalizes the no-space form of the
capitalized markers, which is how R1 starts a paragraph ("\\n\\nWait,", "\\n\\nBut", ...).
"""
PAPER = ("perhaps maybe wait Wait actually hold Hmm hmm Alternatively alternatively However however "
         "instead Instead But but though although yet rather unless otherwise nonetheless nevertheless "
         "regardless still anyway Or or either whether uncertain unsure possibly might could another "
         "different reconsider rethink backtrack retry recheck revisit doubt confused wrong mistake "
         "error incorrect").split()


def marker_ids(tokenizer, which):
    """Token ids for marker set `which` ("paper" or "paper+nospace"); words that are not one token are skipped."""
    forms = [" " + w for w in PAPER]
    if which == "paper+nospace":
        forms += [w for w in PAPER if w[0].isupper()]
    elif which != "paper":
        raise ValueError(which)
    ids, skipped = {}, []
    for f in forms:
        t = tokenizer(f, add_special_tokens=False).input_ids
        if len(t) == 1:
            ids[t[0]] = f
        else:
            skipped.append(f)
    return ids, skipped
