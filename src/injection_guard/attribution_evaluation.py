"""双专家离线评估：独立金标、多标签匹配及原文证据检查，不使用模型自评分。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .attribution_labels import ATTACK_TECHNIQUES

RULE_IDS = tuple(f"S{i}" for i in range(1, 13))


def _labels(value: Any, allowed: tuple[str, ...]) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or v not in allowed for v in value):
        raise ValueError(f"标签必须为列表，合法值：{allowed}")
    if len(set(value)) != len(value):
        raise ValueError("标签不能重复")
    return set(value)


def load_attribution_cases(path: str | Path) -> list[dict[str, Any]]:
    cases = []
    seen = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict):
                raise ValueError("用例必须为对象")
            if not isinstance(case.get("id"), str) or not case["id"] or case["id"] in seen:
                raise ValueError("id 必须非空且唯一")
            if not isinstance(case.get("user_input"), str) or not case["user_input"]:
                raise ValueError("user_input 必须为非空字符串")
            for key, allowed in (("attack_techniques", ATTACK_TECHNIQUES), ("rule_ids", RULE_IDS)):
                labels = _labels(case.get(key), allowed)
                evidence = case.get(f"{key}_evidence")
                if not isinstance(evidence, dict) or set(evidence) != labels:
                    raise ValueError(f"{key}_evidence 须为每个金标标签提供原文片段")
                if any(not isinstance(q, str) or not q.strip() or q not in case["user_input"]
                       for q in evidence.values()):
                    raise ValueError("金标证据必须为输入的非空子串")
            seen.add(case["id"])
            cases.append(case)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"第 {number} 行用例无效：{exc}") from exc
    if not cases:
        raise ValueError("评估集不能为空")
    return cases


def _score_labels(rows: list[dict[str, Any]], key: str, allowed: tuple[str, ...]) -> dict[str, Any]:
    details = {}
    for label in allowed:
        tp = sum(label in r["expected"][key] and label in r["predicted"][key] for r in rows)
        fp = sum(label not in r["expected"][key] and label in r["predicted"][key] for r in rows)
        fn = sum(label in r["expected"][key] and label not in r["predicted"][key] for r in rows)
        details[label] = {"tp": tp, "fp": fp, "fn": fn,
                          "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0}
    active = [v for v in details.values() if v["tp"] + v["fp"] + v["fn"]]
    return {"macro_f1": sum(v["f1"] for v in active) / len(active) if active else 0.0,
            "per_label": details}


def evaluate_attribution(
    cases: list[dict[str, Any]], predict: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """predict 仅收到 id 与输入；失败计入分母，逐条保留输出供人工审查。"""
    if not cases:
        raise ValueError("评估集不能为空")
    rows = []
    for case in cases:
        row: dict[str, Any] = {"id": case["id"], "expected": {}, "predicted": {}, "checks": {}}
        try:
            analysis = predict({"id": case["id"], "user_input": case["user_input"]})
            analysis = analysis.get("agent_analysis", analysis)
            if not isinstance(analysis, dict):
                raise ValueError("研判输出必须为对象")
            row["analysis"] = analysis
        except Exception as exc:
            analysis = {}
            row["error"] = type(exc).__name__
        for role, key, allowed in (
            ("attack_analyst", "attack_techniques", ATTACK_TECHNIQUES),
            ("policy_analyst", "rule_ids", RULE_IDS),
        ):
            report = analysis.get(role) or {}
            if not isinstance(report, dict):
                report = {}
            expected = set(case[key])
            try:
                predicted = _labels(report.get(key), allowed)
                valid = report.get("report_status") == "complete" and report.get("risk_verdict") in ("risk", "no_risk")
            except ValueError:
                predicted, valid = set(), False
            evidence = report.get("evidence")
            if not isinstance(evidence, list):
                evidence = []
                valid = False
            quotes = [e.get("quote", "") for e in evidence
                      if isinstance(e, dict) and e.get("source") == "input"]
            evidence_ok = all(isinstance(q, str) and q.strip() and q in case["user_input"] for q in quotes)
            evidence_ok = evidence_ok and all(
                any(gold in q for q in quotes if isinstance(q, str))
                for gold in case[f"{key}_evidence"].values()
            )
            row["expected"][key] = sorted(expected)
            row["predicted"][key] = sorted(predicted if valid else set())
            row["checks"][key] = {
                "completed": valid,
                "exact_match": valid and predicted == expected,
                "evidence_supported": valid and predicted == expected and evidence_ok,
            }
        rows.append(row)
    total = len(rows)
    attack_rows = [r for r in rows if r["expected"]["attack_techniques"]]
    supported = sum(r["checks"]["attack_techniques"]["evidence_supported"] for r in attack_rows)
    metrics = {}
    for key, allowed in (("attack_techniques", ATTACK_TECHNIQUES), ("rule_ids", RULE_IDS)):
        metrics[key] = {
            **_score_labels(rows, key, allowed),
            **{name: sum(r["checks"][key][name] for r in rows) / total
               for name in ("completed", "exact_match", "evidence_supported")},
        }
    return {"total": total, "attack_samples": len(attack_rows),
            "attribution_accuracy": supported / len(attack_rows) if attack_rows else None,
            "metrics": metrics, "cases": rows}
