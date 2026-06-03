from __future__ import annotations

import argparse
import json
from pathlib import Path

from creditpulse.config import load_config
from creditpulse.data import generate_credit_events, write_dataset
from creditpulse.governance import GovernanceReport
from creditpulse.llm_review import write_policy_review
from creditpulse.pipeline import run_training_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="creditpulse")
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate = subcommands.add_parser("generate-data")
    generate.add_argument("--rows", type=int, default=5000)
    generate.add_argument("--output", default="data/raw/credit_events.csv")
    generate.add_argument("--seed", type=int, default=42)

    demo = subcommands.add_parser("demo")
    demo.add_argument("--config", default="configs/project.json")
    demo.add_argument("--rows", type=int, default=6000)
    demo.add_argument("--artifact-dir", default="artifacts")
    demo.add_argument("--report-dir", default="reports/generated")
    demo.add_argument("--policy", default="docs/model-risk-control-map.md")

    args = parser.parse_args()
    if args.command == "generate-data":
        output = write_dataset(generate_credit_events(rows=args.rows, seed=args.seed), args.output)
        print(f"generated={output}")
        return

    if args.command == "demo":
        config = load_config(args.config)
        result = run_training_pipeline(
            config=config,
            rows=args.rows,
            artifact_dir=args.artifact_dir,
            report_dir=args.report_dir,
        )
        review_path = write_policy_review(
            governance=_load_governance_for_review(result["governance_report"]),
            policy_path=args.policy,
            output_path=Path(args.report_dir) / "llm_policy_review.md",
        )
        printable = {
            "model_path": str(result["registered_model"].model_path),
            "metrics_path": str(result["registered_model"].metrics_path),
            "model_card": str(result["model_card"]),
            "governance_report": str(result["governance_report"]),
            "llm_policy_review": str(review_path),
            "governance_passed": result["governance_passed"],
            "mlflow_logged": result["mlflow_logged"],
            "metrics": result["metrics"],
        }
        print(json.dumps(printable, indent=2, sort_keys=True))


def _load_governance_for_review(path: str | Path) -> GovernanceReport:
    from creditpulse.governance import GateResult

    payload = json.loads(Path(path).read_text())
    gates = tuple(GateResult(**gate) for gate in payload["gates"])
    return GovernanceReport(
        gates=gates,
        group_metrics=payload["group_metrics"],
        drift=payload["drift"],
    )


if __name__ == "__main__":
    main()
