from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from creditpulse.governance import GovernanceReport


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str:
        """Return a completion from an approved provider."""


@dataclass(frozen=True)
class DeterministicGovernanceClient:
    """A test-safe stand-in for an Azure OpenAI client used by the same adapter contract."""

    def complete(self, prompt: str) -> str:
        failed = [line for line in prompt.splitlines() if "FAIL" in line]
        if failed:
            return (
                "Deployment review: hold. Failed controls require owner remediation before release."
            )
        return (
            "Deployment review: proceed to stakeholder sign-off. "
            "Controls passed with audit evidence."
        )


def build_policy_prompt(governance: GovernanceReport, policy_text: str) -> str:
    gates = "\n".join(
        f"- {gate.name}: {'PASS' if gate.passed else 'FAIL'}; observed={gate.observed}; "
        f"threshold={gate.threshold}; detail={gate.detail}"
        for gate in governance.gates
    )
    return f"""You are reviewing a regulated banking ML release.

Policy excerpt:
{policy_text}

Governance evidence:
{gates}

Produce a concise deployment recommendation with required follow-ups.
"""


def write_policy_review(
    governance: GovernanceReport,
    policy_path: str | Path,
    output_path: str | Path,
    client: LLMClient | None = None,
) -> Path:
    policy_text = Path(policy_path).read_text()
    prompt = build_policy_prompt(governance, policy_text)
    provider = client or DeterministicGovernanceClient()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(provider.complete(prompt) + "\n")
    return output
