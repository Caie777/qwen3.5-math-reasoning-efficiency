"""Per-task answer comparison. Never one string matcher for every benchmark.

Each task has its own checker with its own, recorded fidelity:

* ``numeric_decimal``  - GSM8K / SVAMP. Exact Decimal equality with the already
  verified extraction protocol from :mod:`efficient_llm.evaluation.legacy_gsm8k`
  (stdlib only, no floats).
* ``math_expression``  - MATH. The final answer is a mathematical *expression*,
  so equality is decided by symbolic equivalence, not string equality. Two paths:
    - ``sympy_symbolic`` (exact) when sympy is importable;
    - ``stdlib_rational`` (exact for +,-,*,/,^ of integers and fractions) using
      ``fractions.Fraction`` and a tiny shunting-yard parser;
    - ``normalized_string`` (LOW fidelity) only under an explicitly declared
      degraded policy. A record always carries ``fidelity`` and ``sympy_available``
      so a reduced check is visible, never silent.
* ``mc_letter``        - ARC. Deterministic letter choice from the generated text;
  optional ``mc_text`` matches the option body as a secondary criterion.

Every function is a pure function of (reference, prediction, policy) and is
importable under a bare stdlib interpreter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import importlib
import math
import re
from typing import Any, Mapping, Optional

FIDELITY_EXACT = "exact"
FIDELITY_REDUCED = "reduced"
FIDELITY_LOW = "low"

# Checking methods, most to least faithful. A record states which one ran.
METHOD_NUMERIC = "numeric_decimal"
METHOD_MATH_VERIFY = "math_verify"
METHOD_EXACT_STRING = "exact_string"
METHOD_STRUCTURAL = "structured_container"
METHOD_SYMPY = "sympy_symbolic"
METHOD_RATIONAL = "stdlib_rational"
METHOD_NORMALIZED = "normalized_string"
METHOD_MC = "mc_letter"
METHOD_MC_TEXT = "mc_letter_or_text"


# --------------------------------------------------------------------------- #
# GSM8K / SVAMP: numeric equality (reuses the verified legacy extractor)
# --------------------------------------------------------------------------- #
def _legacy():
    """The verified GSM8K extraction protocol, imported lazily and defensively."""
    try:
        return importlib.import_module("efficient_llm.evaluation.legacy_gsm8k")
    except ImportError:  # pragma: no cover - only if legacy module is absent
        return None


_LEGACY = _legacy()


def legacy_available() -> bool:
    return _LEGACY is not None


def extract_gsm8k_ground_truth(answer: str) -> Optional[str]:
    """Canonical Decimal string of the dataset's final ``####`` value."""
    if _LEGACY is not None:
        return _LEGACY.extract_ground_truth(answer)
    return _fallback_ground_truth(answer)


def extract_gsm8k_prediction(text: str) -> Optional[str]:
    """Last ``####`` value, else last boxed number, else last number in text."""
    if _LEGACY is not None:
        return _LEGACY.extract_prediction(text)
    return _fallback_prediction(text)


_DECIMAL_RE = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)(?![\w.]|\.\d)")


def _fallback_ground_truth(answer: str) -> Optional[str]:
    if "####" not in answer:
        return None
    values = _DECIMAL_RE.findall(answer.replace("\N{MINUS SIGN}", "-").rsplit("####", 1)[1])
    return _canonical(values[0]) if values else None


def _fallback_prediction(text: str) -> Optional[str]:
    clean = text.replace("\N{MINUS SIGN}", "-")
    if "####" in clean:
        values = _DECIMAL_RE.findall(clean.rsplit("####", 1)[1])
        if values:
            return _canonical(values[0])
    values = _DECIMAL_RE.findall(clean)
    return _canonical(values[-1]) if values else None


def _canonical(value: str) -> Optional[str]:
    try:
        from decimal import Decimal

        number = Decimal(value)
    except (ArithmeticError, ValueError):
        return None
    if not number.is_finite():
        return None
    text = format(number.normalize(), "f")
    return "0" if text in ("-0", "+0") else text


def numeric_equal(reference: str, prediction: Optional[str]) -> bool:
    """Exact canonical-Decimal equality; None never equals anything."""
    return prediction is not None and reference is not None and prediction == reference


def grading_method_for_numeric() -> str:
    return METHOD_NUMERIC + ("+legacy_gsm8k" if legacy_available() else "+builtin_fallback")


# --------------------------------------------------------------------------- #
# MATH: mathematical-expression equivalence
# --------------------------------------------------------------------------- #
_BOXED_CMD = re.compile(r"\\boxed\s*")


def _boxed_contents(text: str) -> list:
    """Every \\boxed{...} body, in document order (brace-balanced)."""
    contents = []
    for match in _BOXED_CMD.finditer(text or ""):
        start = match.end()
        if start >= len(text) or text[start] != "{":
            continue
        depth, index = 0, start
        while index < len(text):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    contents.append(text[start + 1:index])
                    break
            index += 1
    return contents


def strip_latex_wrappers(text: str) -> str:
    r"""Remove presentation wrappers (\boxed, $, \left\right, \text) but keep math."""
    if not isinstance(text, str):
        raise ValueError("answer text must be a string")
    value = text.replace("\N{MINUS SIGN}", "-").replace("\u2212", "-")
    boxes = _boxed_contents(value)
    if boxes:
        value = boxes[-1]
    value = value.replace("$", "").replace("\\[", "").replace("\\]", "")
    value = re.sub(r"\\(?:displaystyle|left|right)\b", "", value)
    value = re.sub(r"\\[,;!:]", "", value)
    value = _TEXT_CMD.sub(r"\1", value)
    value = value.replace("{,}", ",").replace("\\,", "")
    return value.strip().rstrip(".").strip()


def extract_math_ground_truth(solution: str) -> Optional[str]:
    r"""Final \boxed{...} answer of a MATH solution, or None."""
    if not isinstance(solution, str) or not solution.strip():
        return None
    boxes = _boxed_contents(solution)
    if not boxes:
        return None
    value = strip_latex_wrappers("\\boxed{" + boxes[-1] + "}")
    return value or None


def extract_math_prediction(text: str) -> Optional[str]:
    """The model's final answer: last \\boxed{...}, else the last nonempty line."""
    if not isinstance(text, str) or not text.strip():
        return None
    boxes = _boxed_contents(text)
    if boxes:
        value = strip_latex_wrappers("\\boxed{" + boxes[-1] + "}")
        if value:
            return value
    for line in reversed(text.strip().splitlines()):
        candidate = strip_latex_wrappers(line)
        if candidate:
            return candidate
    return None


class _Unparsable(ValueError):
    """The exact-rational parser cannot represent this answer."""


_SQRT_CMD = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_FRAC_CMD = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_TEXT_CMD = re.compile(r"\\(?:text|mathrm|mbox)\s*\{([^{}]*)\}")
_OPERATOR_WORDS = {"times": "*", "cdot": "*", "div": "/", "quad": " ", "qquad": " ", " ": " "}
_GREEK_KEEP = {"pi", "infty", "alpha", "beta", "gamma", "delta", "theta",
               "lambda", "mu", "sigma", "phi", "omega", "epsilon"}


_FUNC_NAMES = ("sqrt", "sin", "cos", "tan", "log", "ln", "exp", "abs")


def _insert_implicit_multiplication(text: str) -> str:
    r"""Insert '*' for LaTeX-style implicit multiplication so sympify accepts it.

    Handles both the glued form (``3\sqrt{13}``) and the spaced form
    (``3 \sqrt{13}``); the latter appears whenever a LaTeX source separates a
    coefficient from a command, and without this it parses as ``3 sqrt(13)``.
    """
    result = text
    result = re.sub(r"(?<=[0-9])(?=[A-Za-zα-ω])", "*", result)
    result = re.sub(r"\)(?=[0-9A-Za-zα-ω])", ")*", result)
    result = result.replace(")(", ")*(")
    # `coef FUNC(` and `coef <var>(` with optional whitespace in between.
    functions = "|".join(_FUNC_NAMES)
    result = re.sub(rf"(?<=[0-9A-Za-z)])\s+(?=(?:{functions})\()", "*", result)
    result = re.sub(rf"(?<=[0-9])(?=(?:{functions})\()", "*", result)
    return result


_IMPLICIT_RULES = ()  # kept for API stability; logic lives in the function above


_FRAC_LOOSE = re.compile(r"\\(?:d|t)?frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])")


def _normalize_math_text(text: str) -> str:
    r"""Expand LaTeX into a form the rational parser / sympify can read.

    Handles both ``\frac{1}{2}`` and the single-token shorthand ``\frac12``,
    which LaTeX renders identically but a naive pattern would leave behind.
    """
    value = strip_latex_wrappers(text)
    value = _FRAC_CMD.sub(r"((\1)/(\2))", value)
    value = _FRAC_LOOSE.sub(r"((\1)/(\2))", value)
    value = _SQRT_CMD.sub(r"sqrt(\1)", value)
    for word, symbol in _OPERATOR_WORDS.items():
        value = re.sub(rf"\\{word}\b" if word.isalpha() else re.escape(word), symbol, value)
    value = _insert_implicit_multiplication(value)
    value = value.replace("{", "(").replace("}", ")").replace("^", "**")
    value = re.sub(r"\s+", " ", value).strip()
    return value.rstrip(".").strip()


def parse_rational(text: str) -> Fraction:
    """Exact rational value of an arithmetic expression over ints/fractions."""
    source = _normalize_math_text(text)
    if not source:
        raise _Unparsable("empty expression")
    tokens = re.findall(r"\d+(?:\.\d+)?|\*\*|[-+*/()]|sqrt", source)
    if "".join(tokens).replace(" ", "") != re.sub(r"\s+", "", source):
        raise _Unparsable(f"unsupported token in {source!r}")
    position = [0]

    def peek():
        return tokens[position[0]] if position[0] < len(tokens) else None

    def take():
        token = tokens[position[0]]
        position[0] += 1
        return token

    def parse_expr():
        value = parse_term()
        while peek() in ("+", "-"):
            op = take()
            right = parse_term()
            value = value + right if op == "+" else value - right
        return value

    def parse_term():
        value = parse_factor()
        while peek() in ("*", "/"):
            op = take()
            right = parse_factor()
            if op == "*":
                value = value * right
            else:
                if right == 0:
                    raise _Unparsable("division by zero")
                value = value / right
        return value

    def parse_factor():
        value = parse_atom()
        while peek() == "**":
            take()
            exponent = parse_atom()
            if exponent.denominator != 1:
                raise _Unparsable("non-integer exponent")
            value = value ** int(exponent)
        return value

    def parse_atom():
        token = peek()
        if token is None:
            raise _Unparsable("unexpected end of expression")
        if token == "-":
            take()
            return -parse_atom()
        if token == "+":
            take()
            return parse_atom()
        if token == "(":
            take()
            value = parse_expr()
            if peek() != ")":
                raise _Unparsable("missing )")
            take()
            return value
        if token == "sqrt":
            take()
            if peek() != "(":
                raise _Unparsable("sqrt needs (")
            take()
            value = parse_expr()
            if peek() != ")":
                raise _Unparsable("sqrt missing )")
            take()
            if value < 0:
                raise _Unparsable("sqrt of negative")
            numerator = _isqrt(value.numerator)
            denominator = _isqrt(value.denominator)
            if numerator is None or denominator is None:
                raise _Unparsable("irrational sqrt")
            return Fraction(numerator, denominator)
        take()
        return Fraction(token)

    try:
        result = parse_expr()
    except (IndexError, ZeroDivisionError) as exc:
        raise _Unparsable(str(exc)) from exc
    if position[0] != len(tokens):
        raise _Unparsable(f"trailing tokens in {source!r}")
    return result


def _isqrt(value: int) -> Optional[int]:
    if value < 0:
        return None
    root = math.isqrt(value)
    return root if root * root == value else None


def _rational_ok() -> bool:
    try:
        return parse_rational("1/2+1/3") == Fraction(5, 6)
    except _Unparsable:  # pragma: no cover
        return False


_SYMPY_TEXT = {}


def _sympy():
    return importlib.import_module("sympy")


def _sympy_parse(text: str):
    sympy = _sympy()
    if text not in _SYMPY_TEXT:
        local = {"sqrt": sympy.sqrt, "pi": sympy.pi, "e": sympy.E, "oo": sympy.oo,
                 "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan, "log": sympy.log,
                 "ln": sympy.log, "exp": sympy.exp, "abs": sympy.Abs}
        _SYMPY_TEXT[text] = sympy.sympify(text, locals=local)
    return _SYMPY_TEXT[text]


def _sympy_equal(reference: str, prediction: str) -> bool:
    sympy = _sympy()
    left = _sympy_parse(_normalize_math_text(reference))
    right = _sympy_parse(_normalize_math_text(prediction))
    difference = sympy.simplify(sympy.expand(left - right))
    if difference == 0:
        return True
    try:
        return bool(abs(sympy.N(difference, 30)) < sympy.Float("1e-20"))
    except (TypeError, ValueError):
        return False


def sympy_available() -> bool:
    """Importable sympy? Checked at call time so a bare interpreter degrades."""
    try:
        importlib.import_module("sympy")
    except Exception:  # ImportError, and also a broken install
        return False
    return True


_MATH_VERIFY = {}


def _math_verify():
    r"""Import ``math_verify`` lazily; returns the module or None.

    ``math_verify`` is HuggingFace's maintained LaTeX/AST equivalence checker
    (used by open-r1 / trl MATH rewards). It handles tuples, intervals, degrees,
    matrices, equations and ``\pm`` that a hand-written sympy path cannot, which
    is why it is the PRIMARY MATH checker rather than an optional extra.
    """
    if "module" in _MATH_VERIFY:
        return _MATH_VERIFY["module"]
    try:
        module = importlib.import_module("math_verify")
    except Exception:  # ImportError or a broken install -> graceful degradation
        module = None
    _MATH_VERIFY["module"] = module
    return module


def math_verify_available() -> bool:
    return _math_verify() is not None


def _math_verify_equal(reference: str, prediction: str) -> Optional[bool]:
    """True/False from math_verify, or None when it cannot decide.

    A parse failure is NOT an answer: it returns None so the caller can fall
    through to the next checker instead of silently reporting "incorrect".
    """
    module = _math_verify()
    if module is None:
        return None
    try:
        parsed_reference = module.parse(reference)
        parsed_prediction = module.parse(prediction)
    except Exception:
        return None
    if not parsed_reference or not parsed_prediction:
        return None
    # A "verified" result is only trustworthy when both sides were CONTAINED in
    # the parse. math_verify silently truncates a string it only partially
    # understands: `90^\circ+1` and `3\sqrt{13}+1` both parse to the same short
    # list as their gold, making differently-valued answers verify as equal.
    if not _consumed_entirely(reference, parsed_reference):
        return None
    if not _consumed_entirely(prediction, parsed_prediction):
        return None
    try:
        return bool(module.verify(parsed_reference, parsed_prediction))
    except Exception:
        return None


def _consumed_entirely(raw: str, parsed) -> bool:
    r"""Did the parser model the WHOLE answer, or silently drop a tail?

    ``math_verify.parse`` returns ``[sympy_expr, normalized_string]``, where the
    second element is the parse's OWN serialization - not the input. It is
    therefore no evidence about what was understood: ``90^\circ+1``,
    ``10,\!080+1`` and ``.0000672+1`` all come back identical to their gold,
    so ``verify`` would call a different value "equal".

    Rule: reject when the raw answer has a visible **trailing operator term**
    that the parse did not represent. Comparing serialized lengths is not enough
    because normalisation can add digits (``.5`` -> ``0.5``).
    """
    if not parsed or len(parsed) < 2:
        return False
    original = parsed[1]
    if not isinstance(original, str):
        return True

    def signal(text: str) -> str:
        return re.sub(r"[^0-9a-zA-Z]", "", text).lower()

    raw_signal, parsed_signal = signal(raw), signal(original)
    if not raw_signal or raw_signal == parsed_signal:
        return True
    # A top-level trailing term (+/- at depth 0) must be reflected in the parse.
    if _has_trailing_term(raw) and not _has_trailing_term(original):
        return False
    # Otherwise require the parse to retain at least the raw's numeric content.
    raw_digits = re.sub(r"[^0-9]", "", raw).lstrip("0")
    parsed_digits = re.sub(r"[^0-9]", "", original).lstrip("0")
    if len(parsed_digits) < len(raw_digits):
        return False
    return True


def _has_trailing_term(text: str) -> bool:
    """True when the answer contains a top-level '+'/'-' beyond a leading sign."""
    stripped = (text or "").strip()
    body = stripped[1:] if stripped[:1] in "+-" else stripped
    depth = 0
    for char in body:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char in "+-" and depth == 0:
            return True
    return False


_OPEN = "([{"
_CLOSE = ")]}"


def _split_top_level(body: str) -> list:
    """Split on commas that are not nested inside (), [] or {}."""
    depth, parts, current = 0, [], []
    for char in body:
        if char in _OPEN:
            depth += 1
        elif char in _CLOSE:
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append("".join(current).strip())
    return parts


def _structural_components(text: str):
    """(opener, closer, components) for a tuple/interval/list, else None."""
    value = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", text or "")
    value = re.sub(r"\\[,;!:]", "", value).strip()
    if len(value) < 3 or value[0] not in _OPEN or value[-1] not in _CLOSE:
        return None
    parts = _split_top_level(value[1:-1])
    if len(parts) < 2 or any(not part for part in parts):
        return None
    return value[0], value[-1], parts


def structure_equal(reference: str, prediction: str) -> Optional[bool]:
    """Compare two tuple/interval/list answers component by component.

    ``math_verify`` parses a bare ``(6,31,-1)`` as an empty interval, so a
    tuple can never be decided by that library alone. Here the container shape
    (open/close bracket) must match exactly, and every component must be
    individually equivalent under :func:`math_equal`'s symbolic layers.
    Returns None when either side is not a container, so the caller can fall
    through - it never guesses.
    """
    left = _structural_components(reference)
    if left is None:
        return None
    right = _structural_components(prediction)
    if right is None:
        return False  # reference is a container but prediction is not
    (l_open, l_close, l_parts), (r_open, r_close, r_parts) = left, right
    if l_open != r_open or l_close != r_close or len(l_parts) != len(r_parts):
        return False
    for l_part, r_part in zip(l_parts, r_parts):
        sub = math_equal(l_part, r_part)
        if not sub.correct:
            return False
    return True


@dataclass(frozen=True)
class MathVerdict:
    correct: bool
    method: str
    fidelity: str
    reference_form: str
    prediction_form: str
    detail: str = ""
    sympy_available: Optional[bool] = None
    math_verify_available: Optional[bool] = None

    def as_dict(self) -> dict:
        return {"correct": self.correct, "method": self.method, "fidelity": self.fidelity,
                "reference_form": self.reference_form, "prediction_form": self.prediction_form,
                # `predicted` mirrors prediction_form so coverage statistics never
                # depend on an internal field name.
                "predicted": self.prediction_form or None,
                "detail": self.detail, "sympy_available": self.sympy_available,
                "math_verify_available": self.math_verify_available}


# Keep normalization narrow: joining arbitrary whitespace can merge numbers
# or identifiers, or change the content of a LaTeX text command.
_SIMPLE_RADICAL_PRODUCT = re.compile(r"([+-]?[0-9]*[a-zA-Z])\s*(\\sqrt\{[0-9]+[a-zA-Z]\})")
_SIMPLE_LIST = re.compile(r"[+-]?(?:[0-9]+|[a-zA-Z])(?:\s*,\s*[+-]?(?:[0-9]+|[a-zA-Z]))+")


def _safe_spacing_form(text: str) -> Optional[str]:
    radical = _SIMPLE_RADICAL_PRODUCT.fullmatch(text)
    if radical:
        return "".join(radical.groups())
    if _SIMPLE_LIST.fullmatch(text):
        return ",".join(item.strip() for item in text.split(","))
    return None


def math_equal(reference: str, prediction: Optional[str], *,
               degraded_policy: str = "rational_only") -> MathVerdict:
    r"""Mathematical equivalence for MATH answers, using a layered checker.

    Layers, most faithful first. Every deciding layer reports its own ``method``
    so a run record always states how an answer was graded:

    1. ``exact_string``        - byte-identical after wrapper stripping. Cannot
       be a false positive, and recovers answers no parser supports.
    2. ``math_verify``         - HuggingFace's maintained LaTeX/AST checker
       (tuples, intervals, degrees, matrices, equations, ``\pm``).
    3. ``structured_container``- component-wise comparison for containers that
       ``math_verify`` parses as an empty interval (``(6,31,-1)``).
    4. ``sympy_symbolic`` / ``stdlib_rational`` - the original hand-written
       paths, kept as a fallback for bare interpreters.

    A parser that cannot decide yields ``unparsable`` (correct=False); it is
    never turned into a guessed "incorrect". ``degraded_policy="normalized_string"``
    enables a LOW-fidelity string match and is NOT acceptable for official MATH
    numbers (it separates ``1/2`` from ``0.5`` and can match substrings).
    """
    if not isinstance(reference, str):
        raise ValueError("reference answer must be a string")
    if degraded_policy not in ("rational_only", "normalized_string"):
        raise ValueError("degraded_policy must be 'rational_only' or 'normalized_string'")
    have_sympy = sympy_available()
    have_math_verify = math_verify_available()
    base = dict(sympy_available=have_sympy,
                reference_form=strip_latex_wrappers(reference),
                prediction_form=_safe_strip(prediction),
                math_verify_available=have_math_verify)
    if prediction is None or not predicate_text(prediction):
        return MathVerdict(False, "unparsable", FIDELITY_LOW,
                           detail="empty prediction", **base)

    # Layer 1: identical text after wrapper stripping (never a false positive).
    if base["prediction_form"] and base["reference_form"] == base["prediction_form"]:
        return MathVerdict(True, METHOD_EXACT_STRING, FIDELITY_EXACT,
                           detail="answers are identical after LaTeX wrapper stripping", **base)

    reference_spacing = _safe_spacing_form(base["reference_form"])
    if reference_spacing is not None and reference_spacing == _safe_spacing_form(base["prediction_form"]):
        return MathVerdict(True, METHOD_EXACT_STRING, FIDELITY_EXACT,
                           detail="identical after narrow mathematical spacing normalization", **base)

    # Layer 2: math_verify, guarded against silent tail truncation.
    if have_math_verify:
        verdict = _math_verify_equal(base["reference_form"], base["prediction_form"])
        if verdict is not None:
            return MathVerdict(bool(verdict), METHOD_MATH_VERIFY, FIDELITY_EXACT,
                               detail="math_verify.verify(parse(ref), parse(pred))", **base)
        detail = "math_verify could not decide"
    else:
        detail = "math_verify not importable"

    # Layer 3: containers math_verify cannot represent as a whole.
    structural = structure_equal(base["reference_form"], base["prediction_form"])
    if structural is not None:
        return MathVerdict(bool(structural), METHOD_STRUCTURAL, FIDELITY_EXACT,
                           detail="container shape matched; components compared individually",
                           **base)

    # Layer 4: the original hand-written paths (sympy, then exact rational).
    if have_sympy:
        try:
            equal = _sympy_equal(base["reference_form"], base["prediction_form"])
            return MathVerdict(bool(equal), METHOD_SYMPY, FIDELITY_EXACT,
                               detail=f"{detail}; sympy.simplify(reference - prediction) == 0",
                               **base)
        except Exception as exc:  # parse failures are degradations, not answers
            detail = f"{detail}; sympy could not decide: {type(exc).__name__}: {exc}"[:300]

    try:
        left = parse_rational(base["reference_form"])
        right = parse_rational(base["prediction_form"])
        return MathVerdict(left == right, METHOD_RATIONAL, FIDELITY_EXACT,
                           detail=f"{detail}; exact rational comparison", **base)
    except _Unparsable as exc:
        detail = f"{detail}; rational path: {exc}"

    if degraded_policy == "normalized_string":
        equal = _normal_form(base["reference_form"]) == _normal_form(base["prediction_form"])
        return MathVerdict(equal, METHOD_NORMALIZED, FIDELITY_LOW,
                           detail=f"{detail}; LOW-FIDELITY string comparison only", **base)
    return MathVerdict(False, "unparsable", FIDELITY_LOW, detail=detail, **base)


def _safe_strip(value: Optional[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        return strip_latex_wrappers(value)
    except ValueError:
        return ""


def predicate_text(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _normal_form(text: str) -> str:
    value = re.sub(r"\s+", "", text or "")
    value = re.sub(r"\.0+(?=\D|$)", "", value)
    return value.strip("()").rstrip(".")


def math_checking_label(degraded_policy: str = "rational_only") -> dict:
    """Machine-readable description of the checker actually in use."""
    available = sympy_available()
    return {
        "method": METHOD_SYMPY if available else METHOD_RATIONAL,
        "sympy_available": available,
        "fidelity": FIDELITY_EXACT if available else FIDELITY_EXACT if _rational_ok() else FIDELITY_REDUCED,
        "degraded_policy": degraded_policy,
        "note": ("sympy present: symbolic equivalence is decided exactly."
                 if available else
                 "sympy absent: exact rational equivalence for +,-,*,/,^ of integers and fractions; "
                 "irrational/transcendental answers cannot be decided and are reported as unparsable "
                 "rather than compared as strings."),
    }


def _rational_ok() -> bool:
    try:
        return parse_rational("1/2+1/3") == Fraction(5, 6)
    except _Unparsable:  # pragma: no cover
        return False


# --------------------------------------------------------------------------- #
# ARC: deterministic multiple choice
# --------------------------------------------------------------------------- #
_LETTER_RE = re.compile(r"(?<![\w])([A-J])(?![\w])")
_ANSWER_PHRASE = re.compile(
    r"(?:final\s+answer|answer|choice|option)\s*(?:is|:|=)?\s*\(?([A-J])\)?", re.IGNORECASE
)


def extract_mc_letter(text: str, num_choices: int) -> Optional[str]:
    """Deterministic letter choice; returns None when the text does not decide.

    Priority: an explicit "answer is X" / "option X" phrase, else a letter in
    parentheses, else a single standalone letter token. Ambiguity (two different
    letters in the strongest available tier) yields None - it is not a guess.
    """
    if not isinstance(text, str):
        raise ValueError("generated text must be a string")
    if type(num_choices) is not int or num_choices < 2 or num_choices > 10:
        raise ValueError("num_choices must be an integer between 2 and 10")
    valid = [chr(ord("A") + index) for index in range(num_choices)]
    clean = text.strip()
    if not clean:
        return None
    for pattern in (_ANSWER_PHRASE, re.compile(r"\(([A-J])\)"), None):
        if pattern is None:
            found = [candidate for candidate in _LETTER_RE.findall(clean) if candidate in valid]
            found = list(dict.fromkeys(found))
            return found[0] if len(found) == 1 else None
        found = list(dict.fromkeys(match.upper() for match in pattern.findall(clean)))
        found = [candidate for candidate in found if candidate in valid]
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            # Multiple candidates at the strongest tier: prefer the last one only
            # if it is the tail of the answer, else refuse to guess.
            tail = re.findall(r"([A-J])[^A-J]*$", clean)
            if tail and tail[0] in valid:
                return tail[0]
            return None
    return None


def mc_correct(reference_letter: str, prediction_text: Optional[str], num_choices: int, *,
               option_texts: Optional[Mapping[str, str]] = None) -> dict:
    """Deterministic ARC scoring; text matching is a recorded secondary criterion."""
    reference = reference_letter.strip().upper() if isinstance(reference_letter, str) else ""
    if len(reference) != 1 or reference not in [chr(ord("A") + i) for i in range(num_choices)]:
        raise ValueError(f"reference letter {reference_letter!r} is not one of A..{chr(ord('A') + num_choices - 1)}")
    letter = extract_mc_letter(prediction_text, num_choices) if prediction_text else None
    text_match = False
    text_note = "not attempted"
    if option_texts is not None:
        wanted = option_texts.get(reference, "")
        text_match = _normal_form(wanted) != "" and _normal_form(wanted) in _normal_form(prediction_text or "")
        text_note = "option body appears in the generation" if text_match else "option body absent"
    return {
        "correct": letter == reference or text_match,
        "method": METHOD_MC_TEXT if option_texts is not None else METHOD_MC,
        "fidelity": FIDELITY_EXACT,
        "reference": reference,
        "predicted": letter,
        "text_match": text_match,
        "detail": text_note,
    }


# --------------------------------------------------------------------------- #
# Task dispatch
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AnswerPolicy:
    """Declared answer-checking policy for one run; recorded in every result."""

    math_degraded_policy: str = "rational_only"
    arc_text_fallback: bool = False

    def __post_init__(self):
        if self.math_degraded_policy not in ("rational_only", "normalized_string"):
            raise ValueError("math_degraded_policy must be 'rational_only' or 'normalized_string'")
        if type(self.arc_text_fallback) is not bool:
            raise ValueError("arc_text_fallback must be boolean")

    def as_dict(self) -> dict:
        return {"math_degraded_policy": self.math_degraded_policy,
                "arc_text_fallback": self.arc_text_fallback,
                "numeric_extractor": grading_method_for_numeric(),
                "math_checker": math_checking_label(self.math_degraded_policy)}


def check_gsm8k(reference: str, prediction_text: Optional[str]) -> dict:
    prediction = extract_gsm8k_prediction(prediction_text or "")
    ground_truth = extract_gsm8k_ground_truth(reference) if _LEGACY is not None else reference
    return {"correct": numeric_equal(ground_truth, prediction),
            "method": METHOD_NUMERIC, "fidelity": FIDELITY_EXACT,
            "reference": ground_truth, "predicted": prediction}


def check_math(reference: str, prediction_text: Optional[str], policy: AnswerPolicy = AnswerPolicy()) -> dict:
    return math_equal(reference, extract_math_prediction(prediction_text or ""),
                      degraded_policy=policy.math_degraded_policy).as_dict()


def check_arc(reference: str, prediction_text: Optional[str], num_choices: int,
              option_texts: Optional[Mapping[str, str]] = None,
              policy: AnswerPolicy = AnswerPolicy()) -> dict:
    return mc_correct(reference, prediction_text, num_choices,
                      option_texts=option_texts if policy.arc_text_fallback else None)
