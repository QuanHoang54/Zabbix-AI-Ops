"""
Lightweight JSONL logger for the AI-Ops middleware runtime.

Writes three append-only logs under ``logs/runtime/`` (one file per UTC day):

  * ``features-YYYY-MM-DD.jsonl``     - last fetched feature row per iteration
  * ``predictions-YYYY-MM-DD.jsonl``  - model prediction per iteration
  * ``emails-YYYY-MM-DD.jsonl``       - every email-notifier attempt + outcome

These files are the data source for ``generate_report.py``.

The logger is intentionally dependency-free (no pandas/numpy import at module
level) and tolerant of malformed inputs - any logging failure is swallowed
with a single warning so it can never break the prediction loop.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

# ── Resolve project root: <repo>/src/middleware/report_logger.py -> <repo> ──
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_DIR = Path(os.getenv("AIOPS_RUNTIME_LOG_DIR", str(_PROJECT_ROOT / "logs" / "runtime")))

_lock = threading.Lock()


def _log_path(kind: str, when: Optional[datetime] = None) -> Path:
    when = when or datetime.now(timezone.utc)
    return LOG_DIR / f"{kind}-{when.strftime('%Y-%m-%d')}.jsonl"


def _safe(value: Any) -> Any:
    """Coerce values to JSON-serialisable form (handles numpy / NaN / dt)."""
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v) for v in value]
    # numpy / pandas scalars expose .item()
    if hasattr(value, "item"):
        try:
            return _safe(value.item())
        except Exception:  # pragma: no cover - defensive
            pass
    try:
        return str(value)
    except Exception:  # pragma: no cover - defensive
        return None


def _append(kind: str, record: Dict[str, Any]) -> None:
    record.setdefault("ts", datetime.now(timezone.utc).isoformat())
    try:
        with _lock:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            path = _log_path(kind)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(_safe(record), ensure_ascii=False) + "\n")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("report_logger: failed to write %s log: %s", kind, exc)


# ══════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════

def log_features(
    *,
    hostname: str,
    display_name: str,
    iteration: int,
    source: str,
    feature_row: Mapping[str, Any],
    feature_ts: Optional[Any] = None,
) -> None:
    """Log the latest fetched feature row for one host."""
    payload: Dict[str, Any] = {
        "hostname": hostname,
        "display_name": display_name,
        "iteration": iteration,
        "source": source,
        "feature_ts": _safe(feature_ts),
        "features": dict(feature_row),
    }
    _append("features", payload)


def log_prediction(
    *,
    hostname: str,
    display_name: str,
    iteration: int,
    source: str,
    severity: str,
    raw_severity: str,
    score: float,
    attack_type: str,
    attack_confidence: float,
    is_anomaly: bool,
    emergency_bypass: bool,
    send_msg: Optional[str] = None,
    probabilities: Optional[Mapping[str, float]] = None,
    phase_label: Optional[str] = None,
) -> None:
    """Log one prediction result (one host, one iteration)."""
    payload: Dict[str, Any] = {
        "hostname": hostname,
        "display_name": display_name,
        "iteration": iteration,
        "source": source,
        "phase_label": phase_label,
        "severity": severity,
        "raw_severity": raw_severity,
        "score": score,
        "attack_type": attack_type,
        "attack_confidence": attack_confidence,
        "is_anomaly": bool(is_anomaly),
        "emergency_bypass": bool(emergency_bypass),
        "send_msg": send_msg,
        "probabilities": dict(probabilities) if probabilities else {},
    }
    _append("predictions", payload)


def log_email(
    *,
    hostname: str,
    display_name: str,
    severity: str,
    attack_type: str,
    score: float,
    notified: bool,
    message: str,
    recipients: Optional[Iterable[str]] = None,
    source: Optional[str] = None,
) -> None:
    """Log an email-notifier outcome (sent, throttled, suppressed, failed...)."""
    payload: Dict[str, Any] = {
        "hostname": hostname,
        "display_name": display_name,
        "severity": severity,
        "attack_type": attack_type,
        "score": score,
        "notified": bool(notified),
        "message": message,
        "recipients": list(recipients) if recipients else [],
        "source": source,
    }
    _append("emails", payload)


# ══════════════════════════════════════════════════════════════════
# Reader helpers (used by generate_report.py)
# ══════════════════════════════════════════════════════════════════

def iter_records(kind: str, start: datetime, end: datetime) -> Iterable[Dict[str, Any]]:
    """Yield JSONL records of ``kind`` whose ``ts`` falls in [start, end]."""
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    # Iterate by day to limit files opened; 2 days of slack on each side
    # would be overkill - the cron windows we generate are <=24h.
    day = start
    seen: set = set()
    while day.date() <= end.date():
        path = _log_path(kind, day)
        if path.exists() and path not in seen:
            seen.add(path)
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ts_raw = rec.get("ts")
                    if not ts_raw:
                        continue
                    try:
                        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if start <= ts <= end:
                        rec["_ts"] = ts
                        yield rec
        # advance one day
        day = day.replace(hour=0, minute=0, second=0, microsecond=0)
        day = day.fromordinal(day.toordinal() + 1).replace(tzinfo=timezone.utc)
