"""把 data/*.yaml 轉成 App 用的 JSON（docs/data/），並把規則條件從 Python 語法轉成 JavaScript。

執行：python tools/build_app_data.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from simulator import generate_cases, load_yaml  # noqa: E402

OUT = ROOT / "docs" / "data"


def py_to_js(expr: str) -> str:
    """把規則條件轉成 JS。數值比較包上 C()：值為 null 時丟出例外 → 整條規則不成立，
    與 Python 端「None 比較 → TypeError → 視為不成立」的行為一致。"""
    e = expr
    e = re.sub(r"(\b[a-z_][a-z_0-9]*\b)\s+not in\s+(\[[^\]]*\])", r"!(\2.includes(\1))", e)
    e = re.sub(r"(\b[a-z_][a-z_0-9]*\b)\s+in\s+(\[[^\]]*\])", r"\2.includes(\1)", e)
    e = re.sub(r"\bis not None\b", "!= null", e)
    e = re.sub(r"\bis None\b", "== null", e)
    e = re.sub(r"\band\b", "&&", e)
    e = re.sub(r"\bor\b", "||", e)
    e = re.sub(r"\bnot\s+", "!", e)
    e = re.sub(r"(\b[a-z_][a-z_0-9]*\b)\s*(<=|>=|<|>)", r"C(\1) \2", e)
    e = e.replace("==", "===").replace("!===", "!==").replace("!= null", "!= null")
    return e


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ab = load_yaml("answer_bank.yaml")
    answers = [{**x, "category": c} for c, v in ab["answers"].items() for x in v]
    rules = load_yaml("clinical_rules.yaml")["rules"]
    for r in rules:
        r["when_js"] = py_to_js(r["when"])
    qb = load_yaml("question_bank.yaml")
    cases = generate_cases(200)
    for c in cases:
        c.pop("events", None)
    templates = {t["id"]: {"events": t["events"]} for t in load_yaml("case_templates.yaml")["templates"]}
    for c in cases:
        c["likely_events"] = templates[c["template"]]["events"]
    files = {
        "answers.json": {"categories": ab["categories"], "answers": answers},
        "rules.json": rules,
        "cases.json": cases,
        "patient_buttons.json": qb["patient_initiated"],
        "body_sense.json": next(i for i in qb["caregiver_intents"] if i["id"] == "fu_body_sense")["body_prior"],
    }
    for name, obj in files.items():
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        print(name, len(json.dumps(obj, ensure_ascii=False)) // 1024, "KB")


if __name__ == "__main__":
    main()
