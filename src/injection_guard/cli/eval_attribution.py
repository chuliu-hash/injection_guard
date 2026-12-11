"""独立运行研判图，评估两个专家的归因结果，不依赖主检测器是否放行。"""

import argparse
import json
from pathlib import Path

from ..attribution_evaluation import evaluate_attribution, load_attribution_cases


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="攻击归因与行为风险评估")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="报告含原文证据，请妥善保存")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-attribution-accuracy", type=float)
    args = parser.parse_args(argv)
    threshold = args.min_attribution_accuracy
    if threshold is not None and not 0 <= threshold <= 1:
        parser.error("准确率阈值须在 0～1 之间")
    cases = load_attribution_cases(args.cases)
    if args.dry_run:
        print(json.dumps({"cases": len(cases), "dry_run": True}))
        return

    from ..agent.pipeline import build_review_graph
    from ..api.dependencies import DefenseService
    from ..config import get_settings

    graph = build_review_graph(DefenseService(get_settings()))

    def predict(case):
        return graph.invoke({"user_input": case["user_input"], "input_detection": {}})

    report = evaluate_attribution(cases, predict)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False, indent=2))
    accuracy = report["attribution_accuracy"]
    if threshold is not None and (accuracy is None or accuracy < threshold):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
