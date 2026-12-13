"""Post-hoc v2 answer grading. Extraction cannot inspect the reference or the method."""
import re
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

VERSION = "final-answer-v2.1"
TASKS = ("gsm8k", "math", "aime24", "aime25")
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
MARK = re.compile(r"(?im)(?:####|\b(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|:|=))\s*")
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:/\d+)?"
SUFFIX = r"(?:\\?%|°|\^\{?\\circ\}?|\s+(?:degrees?|percent))?"
QUANTITY = rf"\$?{NUMBER}{SUFFIX}"
END = re.compile(r"\\end\{(align\*?|equation\*?|aligned|eqnarray\*?)\}[.,]?$")
UNITS = (r"(?:dollars?|cents?|years?(?: old)?|days?|weeks?|months?|hours?|minutes?|"
         r"seconds?|feet|miles?|meters?|inches|pounds?|people|votes?|ml|km|cm|mph)")
CONCLUSION = re.compile(r"(?:^|[.!?]\s+|\n)(?:so|therefore|hence|thus|finally)[,:]?\s+", re.I)


class Answer(NamedTuple):
    source: str
    value: str


def clean(x):
    x = x.strip().rstrip(".,;").strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if x.startswith(left) and x.endswith(right) and len(x) > len(left)+len(right):
            x = x[len(left):-len(right)].strip().rstrip(".,;").strip()
            break
    return x.replace("−", "-")


def box(text):
    """Use the last box. A later unfinished box invalidates earlier intermediate boxes."""
    markers = list(BOX.finditer(text))
    if not markers:
        return None
    start = markers[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i-1] != "\\":
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return clean(text[start:i]) or ""
    return ""


def canonical(x):
    x = " ".join(clean(x).split())
    x = x.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    x = re.sub(r"(?<=\d),\\!(?=\d{3}(?!\d))", "", x)
    x = re.sub(r"\\frac\s*(\\pi)\s*(\d)", r"\\frac{\1}{\2}", x)
    x = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", x)
    return x


def number(s):
    """Only complete scalars. Percentages use the dataset's percentage-point convention."""
    x = clean(s).removeprefix(r"\$").removeprefix("$")
    x = re.sub(SUFFIX + r"\Z", "", x, flags=re.I).strip()
    if re.fullmatch(NUMBER, x):
        x = x.replace(",", "")
    else:
        m = re.fullmatch(r"(-?)\\(?:[dt]?frac)\s*\{(-?\d+)\}\{(\d+)\}", x)
        if m is None:
            return None
        x = m[1] + m[2] + "/" + m[3]
    try:
        return Fraction(x)
    except (ValueError, ZeroDivisionError):
        return None


def expressed(s):
    """A self-contained answer, optionally with a simple unit or a final equality."""
    s = clean(s)
    if not s or len(s) > 300 or "..." in s or "…" in s:
        return ""
    if "=" in s and not re.search(r"<=|>=|!=|==", s):
        s = clean(s.rsplit("=", 1)[1])
    m = re.fullmatch(rf"({QUANTITY})\s+{UNITS}", s, re.I)
    if m:
        return m[1]
    if number(s) is not None:
        return s
    if re.fullmatch(r"[A-Za-z]+", s):
        return s
    # Reject fragments and running prose instead of passing them to a numeric search.
    if re.search(r"[+*/^=\\-]$|\$|\b[a-zA-Z]{2,}\s+[a-zA-Z]{2,}\b", s):
        return ""
    return s


def extract(text):
    """Prefer explicit final markers. Never pick a candidate based on the answer key."""
    t = text.strip()
    if not t:
        return Answer("missing", "")
    boxes = list(BOX.finditer(t))
    labels = list(MARK.finditer(t))
    if boxes and (not labels or boxes[-1].start() > labels[-1].start()):
        b = box(t)
        if not b and len(boxes) >= 3:
            # An unfinished repetition must be a prefix of two identical, complete boxes.
            previous = [box(t[m.start():n.start()]) for m,n in zip(boxes[-3:-1],boxes[-2:])]
            if previous[0] and previous[0] == previous[1] and previous[0].startswith(t[boxes[-1].end():].strip()):
                return Answer("repeated_box", previous[0])
        return Answer("box" if b else "broken_box", b or "")
    if labels:
        tail = t[labels[-1].end():]
        line = tail.splitlines()[0] if tail else ""
        value = expressed(line)
        if not value and len(labels) >= 3:
            previous = [t[m.end():n.start()].strip() for m,n in zip(labels[-3:-1],labels[-2:])]
            if previous[0] == previous[1] and previous[0].startswith(line.strip()):
                return Answer("repeated_marker", expressed(previous[0]))
        return Answer("marked", value)
    if number(t) is not None:
        return Answer("scalar", clean(t))
    m = END.search(t)
    if m and r"\begin{" + m[1] + "}" in t:
        last = t[:m.start()].strip().split(r"\\")[-1]
        if "=" in last:
            return Answer("aligned", expressed(last.replace("&", "")))
    # A completed final statement may be followed by a check of that same answer.
    parts = re.split(r"(?i)\.\s+(?:we can (?:check|verify)|to (?:check|verify))\b", t, maxsplit=1)
    tail = t
    if len(parts) == 2:
        # Only remove verification prose that explicitly reuses the same stated value.
        claim = re.search(r"\$([^$]+)\$$", parts[0])
        if claim and parts[1].lstrip().removeprefix("that ").startswith(claim[0]) and "=" not in parts[1]:
            tail = parts[0]
    tail = tail.strip()
    if not tail or tail.endswith(("...", "…")):
        return Answer("missing", "")
    closed = tail.endswith((".", "!", "$", r"\]"))
    tail = tail.rstrip(".").strip()
    # Isolated final equation or a delimited span after an assertion, not arbitrary math in prose.
    m = re.search(r"(?:^|[.!?]\s+|\n|\b(?:is|equals|gives|obtain|have|get)\s+|"
                  r"\b(?:thus|therefore|so|hence)[,:]?\s+)\$([^$\n]+)\$"
                  r"(?:\s+(?:degrees?|percent))?$", tail, re.I)
    if m:
        return Answer("final_math", expressed(m[1]))
    if tail.startswith(r"\[") and tail.endswith(r"\]") and tail.count(r"\[") == 1:
        return Answer("display", expressed(tail))
    # Restrict bare numbers in prose to a complete assertion at the end.
    sentence = re.split(r"(?<=[.!?])\s+|\n", tail)[-1]
    if closed and len(sentence) <= 240:
        last_age = re.search(r"\$([^$\n]+)\$ years? old(?: now)?$",sentence,re.I)
        if last_age and "=" in last_age[1]:
            return Answer("quantity",expressed(last_age[1]))
        m = re.search(rf"(?:\b(?:is|are|equals|gets?|got|has|earns?|needs?|spent|takes?|took|"
                      rf"will be|total of|answer of)\s+|=\s*)({QUANTITY})(?:\s+{UNITS})?$", sentence, re.I)
        if m and not re.search(r"\b(?:if|either|or)\b", sentence, re.I):
            return Answer("assertion", m[1])
        if CONCLUSION.match(sentence):
            statement = CONCLUSION.sub("", sentence, count=1)
            inline = re.fullmatch(r"(?:there (?:are|is) )?\$([^$]+)\$ [a-zA-Z ]+", statement, re.I)
            if inline:
                return Answer("count", expressed(inline[1]))
            possible = expressed(statement)
            if possible:
                return Answer("conclusion", possible)
    first = re.match(r"^([^\n]{1,60})\n\s*(?:explanation|solution)\s*:", t, re.I)
    if first and number(first[1]) is not None:
        claim = number(first[1])
        last = re.search(rf"(?:=|\bis)\s*({QUANTITY})(?:\s+[a-zA-Z ]+)?$", sentence)
        if closed and last and number(last[1]) != claim:
            return Answer("conflict", "")
        return Answer("before_explanation", clean(first[1]))
    return Answer("missing", "")


@lru_cache(maxsize=20000)
def latex(s):
    from math_verify import LatexExtractionConfig, parse
    if not s or len(s) > 1024 or re.search(r"(?<!\\)\$", s):
        return []
    return parse(f"${s}$", extraction_config=[LatexExtractionConfig()],
                 fallback_mode="no_fallback", extraction_mode="first_match")


def reference(task, solution):
    if task == "math":
        value = box(solution)
        if not value:
            raise ValueError("Missing reference box")
        return canonical(value)
    if task == "gsm8k":
        if "####" not in solution:
            raise ValueError("Missing reference marker")
        solution = solution.rsplit("####", 1)[-1]
    if task not in TASKS or number(solution) is None:
        raise ValueError(f"Invalid reference for {task}")
    return clean(solution)


def equivalent(task, key, answer):
    if not answer.value:
        return False
    p = canonical(answer.value)
    if task == "math":
        if p == key:
            return True
        a, b = number(key), number(p)
        if a is not None and b is not None and "%" not in key + p:
            return a == b
        from math_verify import verify
        g, x = latex(key), latex(p)
        return bool(g and x and verify(g, x))
    actual = number(p)
    if actual is None or (task.startswith("aime") and (actual.denominator != 1 or not 0 <= actual <= 999)):
        return False
    return actual == number(key)


def grade(task, completion, solution):
    ans = extract(completion)
    return equivalent(task, reference(task, solution), ans), ans
