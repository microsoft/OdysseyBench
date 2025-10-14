import ast, re, json
import time
import json5


_QUOTE_FIX = re.compile(r"(?<![\\])'")          # single->double quote
_COMMA_FIX = re.compile(r",\s*([}\]])")         # dangling comma
_BOOL_FIXT = re.compile(r"\bTrue\b")
_BOOL_FIXF = re.compile(r"\bFalse\b")

def _strip_md_fence(txt: str) -> str:
    """
    Remove leading / trailing triple-backtick blocks if present.
    Works for ```json ... ``` or ``` ... ```.
    """
    if "```" not in txt:
        return txt.strip()

    first = txt.find("```")
    last  = txt.rfind("```")
    if first == last:               # only one fence - treat as plain text
        return txt.strip()

    inner = txt[first + 3:last]     # drop the two fences
    # drop a possible language tag after the opening ```
    if inner.lstrip().startswith(("json", "JSON")):
        inner = inner.lstrip()[4:]
    return inner.strip()


def safe_parse(raw: str) -> dict:
    """Robustly coerce GPT output to a dict; tolerates minor JSON violations."""
    txt = _strip_md_fence(raw)

    # txt = _QUOTE_FIX.sub('"',   txt)          # ‘ → "
    txt = _COMMA_FIX.sub(r"\1", txt)          # dangling comma
    txt = _BOOL_FIXT.sub("true",  txt)        # True  → true
    txt = _BOOL_FIXF.sub("false", txt)        # False → false

    # 1) strict JSON
    try:
        return json.loads(txt)
    except Exception:
        pass

    # 2) tolerant JSON5 (handles un-escaped interior quotes, trailing commas, etc.)
    cleaned = (
        txt.replace("“", '')
           .replace("”", '')
           .replace("'", "")
    )
    if json5 is not None:
        try:
            return json5.loads(cleaned)
        except Exception:
            pass

    # 3) Python literal_eval as last resort
    try:
        return ast.literal_eval(cleaned)
    except Exception as e:
        raise ValueError(f"Cannot parse evaluator output:\n{raw}") from e