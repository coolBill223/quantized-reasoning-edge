"""Answer-convergence early stopping, simulated offline on finished 32k GGUF runs.

Candidate answers are explicit answer statements inside the thinking (text before </think>, or the whole
output if it never closed). Detector "strict": \\boxed{X} and "answer is / should be / would be / must be / = X";
"broad" also counts paragraph-initial conclusions "So / Therefore / Thus / Hence ... is / = / equals X", which
fire earlier but also on intermediate results.
Candidates are grouped by math_verify equivalence. With repeat count k, generation stops at the end of the
statement where some answer has appeared for the (k+1)-th time (first occurrence + k repeats); the output is
then that answer, at the cost of the tokens so far plus FORCE + "X}" (as with budget forcing). A problem where
no answer reaches k+1 statements before the thinking ends keeps its original output (natural end or 32k cut).
"""
import functools
import re

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

_STRICT = r"\\boxed\{|\banswer\s*(?:is|should be|would be|must be|will be|=|:)\s*(?:\*\*)?\s*"
STATEMENT = {"strict": re.compile(_STRICT, re.I),
             "broad": re.compile(_STRICT + r"|\n\n(?:So|Therefore|Thus|Hence)\b[^\n]{0,120}?(?:\bis\b|=|\bequals\b)\s*")}
PRED_CFG = (ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0))
FORCE = "\n</think>\n\nThe final answer is \\boxed{"


def balanced(text, i):
    """Text from i up to the brace closing an already opened {, or None."""
    depth = 1
    for j in range(i, min(len(text), i + 200)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j], j + 1
    return None


def grab(text, i):
    """The answer expression starting at i (after an answer phrase) and the index after it, or None."""
    for open_, close in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if text.startswith(open_, i):
            j = text.find(close, i + len(open_), i + 200)
            return (text[i + len(open_):j], j + len(close)) if j > 0 else None
    m = re.compile(r"(.{1,80}?)(?=\.\s|\.$|\n|,\s|;|\?|\*\*| because| since| but| which|$)", re.S).match(text, i)
    return (m.group(1).rstrip(". "), m.end()) if m else None


@functools.lru_cache(maxsize=None)
def norm(x):
    """math_verify parse of a candidate text, or None."""
    return parse(f"${x}$", extraction_config=PRED_CFG, fallback_mode="first_match") or None


@functools.lru_cache(maxsize=None)
def same(a, b):
    """Candidate texts a and b parse to equivalent answers."""
    return a == b or verify(norm(a), norm(b), float_rounding=5)


def statements(output, kind="strict"):
    """[(answer text, end char)] for the answer statements inside the thinking."""
    end = output.find("</think>")
    think = output if end < 0 else output[:end]
    out = []
    for m in STATEMENT[kind].finditer(think):
        g = balanced(think, m.end()) if m.group().startswith("\\boxed") else grab(think, m.end())
        if not g or not g[0].strip():
            continue
        if norm(g[0].strip()):
            out.append((g[0].strip(), g[1]))
    return out


def stop_point(stmts, k):
    """(answer text, end char) where an answer reaches k+1 statements, or None."""
    groups = []                       # [first text, count]
    for text, end in stmts:
        for g in groups:
            if same(g[0], text):
                g[1] += 1
                if g[1] == k + 1:
                    return text, end
                break
        else:
            groups.append([text, 1])
            if k == 0:
                return text, end
    return None
