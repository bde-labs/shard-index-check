"""Findings and counters for one run."""
from dataclasses import dataclass, field
from typing import Dict, List

COUNT_KEYS = (
    "folders",
    "no_index",
    "indexes",
    "unreadable",
    "shards_read",
    "tensors_read",
    "totals_compared",
)


@dataclass(frozen=True)
class Finding:
    folder: str
    item: str
    check: str
    severity: str
    message: str


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=lambda: {key: 0 for key in COUNT_KEYS})

    def add(self, folder: str, item: str, check: str, severity: str, message: str) -> None:
        self.findings.append(Finding(folder, item, check, severity, message))

    def total(self, severity: str) -> int:
        return sum(1 for finding in self.findings if finding.severity == severity)
