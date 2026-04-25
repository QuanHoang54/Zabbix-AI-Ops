"""Per-host baseline offset registry.

Loose-coupled module: the runner calls ``HostBaselineRegistry.get_offset(hostname)``
to retrieve a learned "normal" reconstruction-error offset that is subtracted
from the LSTM score before severity classification. This compensates for
distribution drift between training data and a deployed host (e.g. extra
desktop processes, different default services).

Baselines are stored as small JSON files under ``models/baselines/<host>.json``:

    {
      "hostname": "Ubuntu-quannh",
      "offset": 3.41,
      "method": "median",
      "n_samples": 30,
      "computed_at": "2026-04-25T01:30:00",
      "raw_min": 3.21, "raw_max": 3.78, "raw_mean": 3.46
    }

Missing file → offset 0.0 (no behaviour change). The runner only imports
``HostBaselineRegistry`` from this module, so removing baselines is a
no-op deployment-wise.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(os.getenv(
    'BASELINE_DIR',
    Path(__file__).resolve().parents[2] / 'models' / 'baselines',
))


class HostBaselineRegistry:
    """Cache-backed registry of per-host score offsets."""

    def __init__(self, baseline_dir: Optional[Path] = None) -> None:
        self.dir = Path(baseline_dir or DEFAULT_DIR)
        self._cache: Dict[str, float] = {}

    def get_offset(self, hostname: str) -> float:
        """Return offset for ``hostname`` (0.0 if no baseline file)."""
        if hostname in self._cache:
            return self._cache[hostname]
        path = self.dir / f"{hostname}.json"
        offset = 0.0
        if path.is_file():
            try:
                data = json.loads(path.read_text())
                offset = float(data.get('offset', 0.0))
                logger.info("baseline: %s offset=%.4f (from %s)",
                            hostname, offset, path.name)
            except Exception as exc:
                logger.warning("baseline: failed to load %s: %s", path, exc)
        self._cache[hostname] = offset
        return offset

    def save(self, hostname: str, offset: float, **meta: object) -> Path:
        """Persist a freshly-computed baseline. Invalidates the cache."""
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'hostname': hostname,
            'offset': float(offset),
            'computed_at': datetime.now().isoformat(timespec='seconds'),
            **meta,
        }
        path = self.dir / f"{hostname}.json"
        path.write_text(json.dumps(payload, indent=2))
        self._cache[hostname] = float(offset)
        return path

    def known_hosts(self) -> list:
        if not self.dir.is_dir():
            return []
        return sorted(p.stem for p in self.dir.glob('*.json'))
