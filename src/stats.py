"""
Lightweight running stats for the simulation. Cheap per-tick updates;
final report serializable to JSON for diffing runs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class SimStats:
    sim_time: int = 0
    dispatched: int = 0
    in_network: int = 0
    arrived: int = 0
    stuck: int = 0
    total_delay: int = 0
    arrived_delay: int = 0
    avg_delay_arrived: float = 0.0
    # top congested edges (eid -> ratio) updated periodically
    top_congested: List[List[float]] = field(default_factory=list)

    def update_top_congested(self, occ, cap, k: int = 5) -> None:
        # occ, cap are arrays of len M
        ratios = []
        for i in range(len(occ)):
            if cap[i] > 0:
                ratios.append((occ[i] / cap[i], i))
        ratios.sort(reverse=True)
        self.top_congested = [[float(r), int(i)] for r, i in ratios[:k]]

    def finalize(self) -> Dict:
        if self.arrived > 0:
            self.avg_delay_arrived = self.arrived_delay / self.arrived
        return asdict(self)

    def dump(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.finalize(), f, indent=2)
