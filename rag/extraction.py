"""Deterministic extraction: never ask a model to invent a missing code."""

import re
import unicodedata

from .contracts import RagError

CODE = re.compile(r"(?:[0-9]{1,12}|0x[0-9a-f]{1,16})", re.I)
TOKEN = re.compile(r"(?<![a-zA-Z0-9_])(?:0x[0-9a-f]{1,16}|[0-9]{6,12})(?![a-zA-Z0-9_])", re.I)
CODE_VALUE = r"(?:0x[0-9a-f]{1,16}|[0-9]{1,12})(?![a-zA-Z0-9_])"
CONTEXT = re.compile(
    r"(?:错误码|故障码|告警码|error\s*codes?)\s*(?:分别)?\s*(?:为|是)?\s*[:=]?\s*"
    r"(?P<codes>" + CODE_VALUE + r"(?:\s*(?:以及|或者|和|及|与|或|、|[,;/])\s*" + CODE_VALUE + r")*)", re.I,
)
CONTEXT_TOKEN = re.compile(CODE_VALUE, re.I)
SERIAL = re.compile(
    r"(?:(?<![a-zA-Z0-9_])SN|serial\s*(?:number|no\.?)|序列号|设备编号)"
    r"\s*(?:为|是)?\s*[:=]?\s*(?P<value>[a-zA-Z0-9_-]+)", re.I,
)


def normalize_code(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip()
    if not CODE.fullmatch(value):
        raise ValueError("错误码必须是最多12位数字或0x开头的十六进制码")
    return value.lower()


def extract_codes(question: str) -> list[str]:
    text = unicodedata.normalize("NFKC", question).strip()
    if CODE.fullmatch(text):
        return [normalize_code(text)]
    serial_spans = [match.span("value") for match in SERIAL.finditer(text)]
    matches = [(match.start(), match.group()) for match in TOKEN.finditer(text)]
    for context in CONTEXT.finditer(text):
        matches.extend((context.start("codes") + match.start(), match.group())
                       for match in CONTEXT_TOKEN.finditer(context.group("codes")))
    matches = [(position, code) for position, code in matches
               if not any(start <= position < end for start, end in serial_spans)]
    codes = list(dict.fromkeys(normalize_code(code) for _, code in sorted(matches)))
    if len(codes) > 8:
        raise RagError(422, "too_many_codes", "一次最多查询8个错误码，请分批查询")
    return codes
