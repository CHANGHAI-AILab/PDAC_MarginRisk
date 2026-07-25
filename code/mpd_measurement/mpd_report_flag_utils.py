from __future__ import annotations

import re


CASE_ID_RE = re.compile(r"^(?P<patient_id>.+)_(?P<date>\d{8})$")


def parse_case_id(case_id: str) -> tuple[str, str]:
    m = CASE_ID_RE.match(str(case_id).strip())
    if not m:
        return str(case_id).strip(), ""
    return m.group("patient_id"), m.group("date")


def normalize_id(value: object) -> str:
    s = "" if value is None else str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def normalize_numeric_id(value: object) -> str:
    s = normalize_id(value)
    return s.lstrip("0") if s.isdigit() else s


def normalize_date(value: object) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.replace("-", "").replace("/", "")


def classify_ipmn_cystic_background(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "no_report_text"

    if "IPMN" in t.upper():
        return "ipmn"
    if re.search(r"communicat(?:e|es|ing|ion).{0,24}(?:duct|mpd|main pancreatic duct)", t, flags=re.IGNORECASE):
        return "duct_communicating_cystic"
    pancreatic_cystic_patterns = [
        r"pancrea(?:s|tic).{0,24}cyst",
        r"cyst(?:ic)?.{0,24}pancrea(?:s|tic)",
        r"pancrea(?:s|tic).{0,24}cystaden",
        r"pancrea(?:s|tic).{0,24}cystic lesion",
        r"mixed[- ]type.{0,8}IPMN",
    ]
    for pattern in pancreatic_cystic_patterns:
        if re.search(pattern, t, flags=re.IGNORECASE):
            return "pancreatic_cystic"
    return "non_cystic_or_unspecified"
