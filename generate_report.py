#!/usr/bin/env python3
"""
ZabbixAIOps - Report Generator
==============================

Builds a self-contained report bundle from the runtime JSONL logs written by
``src/middleware/report_logger.py``. The bundle contains:

  * ``report.html``        - human-friendly report with charts + tables
  * ``summary.json``       - machine-readable summary
  * ``features.csv``       - all logged feature rows in the window
  * ``predictions.csv``    - all logged predictions in the window
  * ``emails.csv``         - email-notifier timeline in the window
  * ``README.txt``         - quick description + window range

Output is saved under ``reports/YYYY-MM-DD/<kind>_<UTCstamp>/`` and (optionally)
emailed as attachments to ``ALERT_RECIPIENTS`` from the ``.env`` file.

Usage
-----
  # Daily report covering the previous 24h, save only
  python generate_report.py --kind daily

  # Short window report covering the last 2h, save + email
  python generate_report.py --kind short --hours 2 --email

  # Arbitrary custom window (UTC ISO timestamps)
  python generate_report.py --since 2026-04-27T00:00:00 --until 2026-04-27T06:00:00
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import smtplib
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
from html import escape
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware import report_logger  # noqa: E402
from src.middleware.config import (  # noqa: E402
    ALERT_EMAIL_ENABLED,
    ALERT_RECIPIENTS,
    ALERT_SENDER,
    ALERT_SMTP_HOST,
    ALERT_SMTP_PASSWORD,
    ALERT_SMTP_PORT,
    ALERT_SMTP_USER,
)

REPORTS_ROOT = Path(os.getenv("AIOPS_REPORTS_DIR", str(PROJECT_ROOT / "reports")))


# ══════════════════════════════════════════════════════════════════
# CSV writers
# ══════════════════════════════════════════════════════════════════

def _flatten_features(rec: Dict) -> Dict:
    base = {k: rec.get(k) for k in ("ts", "hostname", "display_name",
                                    "iteration", "source", "feature_ts")}
    feats = rec.get("features") or {}
    for k, v in feats.items():
        base[f"feat::{k}"] = v
    return base


def _write_csv(rows: Sequence[Dict], path: Path) -> int:
    if not rows:
        path.write_text("", encoding="utf-8")
        return 0
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen and not k.startswith("_"):
                seen.add(k)
                keys.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})
    return len(rows)


# ══════════════════════════════════════════════════════════════════
# Aggregations
# ══════════════════════════════════════════════════════════════════

def _summarise(predictions: Sequence[Dict],
               features: Sequence[Dict],
               emails: Sequence[Dict]) -> Dict:
    by_host_sev: Dict[str, Counter] = defaultdict(Counter)
    by_host_attack: Dict[str, Counter] = defaultdict(Counter)
    score_by_host: Dict[str, List[float]] = defaultdict(list)
    for r in predictions:
        host = r.get("display_name") or r.get("hostname") or "unknown"
        by_host_sev[host][r.get("severity", "Normal")] += 1
        atk = r.get("attack_type", "normal")
        if atk and atk not in ("normal", "unknown", "uncertain"):
            by_host_attack[host][atk] += 1
        try:
            score_by_host[host].append(float(r.get("score", 0.0)))
        except (TypeError, ValueError):
            pass

    email_stats: Counter = Counter()
    emails_sent = 0
    for e in emails:
        email_stats[e.get("message", "?")] += 1
        if e.get("notified"):
            emails_sent += 1

    hosts_summary = []
    for host in sorted(set(list(by_host_sev) + list(by_host_attack) + list(score_by_host))):
        scores = score_by_host.get(host, [])
        hosts_summary.append({
            "host": host,
            "predictions": sum(by_host_sev.get(host, Counter()).values()),
            "severities": dict(by_host_sev.get(host, {})),
            "top_attacks": dict(by_host_attack.get(host, {})),
            "score_avg": round(sum(scores) / len(scores), 6) if scores else None,
            "score_max": round(max(scores), 6) if scores else None,
        })

    return {
        "predictions_total": len(predictions),
        "features_total": len(features),
        "emails_total": len(emails),
        "emails_sent": emails_sent,
        "email_outcomes": dict(email_stats),
        "per_host": hosts_summary,
    }


# ══════════════════════════════════════════════════════════════════
# HTML rendering (no external deps - pure inline CSS + SVG sparklines)
# ══════════════════════════════════════════════════════════════════

_SEV_COLOR = {
    "Normal": "#3fa34d",
    "Warning": "#f0a500",
    "High": "#e8514c",
    "Disaster": "#a836bd",
}


def _sparkline(values: Sequence[float], *, width: int = 200, height: int = 32,
               stroke: str = "#3a6df0") -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    pts = []
    n = len(values)
    for i, v in enumerate(values):
        x = (i / max(1, n - 1)) * width
        y = height - ((v - lo) / span) * height
        pts.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.5" '
        f'points="{" ".join(pts)}"/></svg>'
    )


def _render_html(*,
                 kind: str,
                 start: datetime,
                 end: datetime,
                 summary: Dict,
                 predictions: Sequence[Dict],
                 emails: Sequence[Dict],
                 features: Sequence[Dict]) -> str:
    rng = f"{start.strftime('%Y-%m-%d %H:%M')} -> {end.strftime('%Y-%m-%d %H:%M')} UTC"
    css = """
    body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
         color:#222;background:#f6f7fb;margin:0;padding:24px}
    h1{margin:0 0 6px 0;font-size:22px}
    h2{margin:24px 0 8px 0;font-size:16px;border-bottom:1px solid #ddd;padding-bottom:4px}
    .meta{color:#666;font-size:13px}
    table{border-collapse:collapse;width:100%;background:#fff;
          box-shadow:0 1px 2px rgba(0,0,0,.05);border-radius:6px;overflow:hidden}
    th,td{padding:6px 10px;text-align:left;font-size:13px;border-bottom:1px solid #eef}
    th{background:#eef1f8;font-weight:600}
    tr:last-child td{border-bottom:none}
    .pill{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-size:11px}
    .kpis{display:flex;gap:12px;margin:12px 0;flex-wrap:wrap}
    .kpi{background:#fff;border-radius:6px;padding:10px 14px;min-width:140px;
         box-shadow:0 1px 2px rgba(0,0,0,.05)}
    .kpi b{font-size:20px;display:block}
    .kpi span{color:#666;font-size:12px}
    .row{display:flex;gap:10px;align-items:center}
    code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;
         background:#eef1f8;padding:1px 5px;border-radius:3px}
    """

    # KPIs
    kpis = [
        ("Predictions", summary["predictions_total"]),
        ("Feature snapshots", summary["features_total"]),
        ("Email events", summary["emails_total"]),
        ("Emails sent", summary["emails_sent"]),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><b>{v}</b><span>{escape(k)}</span></div>'
        for k, v in kpis
    )

    # Per-host summary
    host_rows = []
    score_series: Dict[str, List[float]] = defaultdict(list)
    for p in predictions:
        try:
            score_series[p.get("display_name") or p.get("hostname") or "?"].append(
                float(p.get("score", 0.0))
            )
        except (TypeError, ValueError):
            pass

    for h in summary["per_host"]:
        sev_html = " ".join(
            f'<span class="pill" style="background:{_SEV_COLOR.get(s, "#888")}">'
            f'{escape(s)}: {n}</span>'
            for s, n in sorted(h["severities"].items(),
                               key=lambda x: -x[1])
        )
        attacks = ", ".join(f"{escape(a)} ({n})" for a, n in h["top_attacks"].items()) or "-"
        spark = _sparkline(score_series.get(h["host"], [])[-200:])
        host_rows.append(
            f"<tr><td>{escape(h['host'])}</td>"
            f"<td>{h['predictions']}</td>"
            f"<td>{sev_html}</td>"
            f"<td>{escape(attacks)}</td>"
            f"<td>{h['score_avg'] if h['score_avg'] is not None else '-'}</td>"
            f"<td>{h['score_max'] if h['score_max'] is not None else '-'}</td>"
            f"<td>{spark}</td></tr>"
        )
    hosts_table = (
        "<table><tr><th>Host</th><th>#Pred</th><th>Severities</th>"
        "<th>Attacks</th><th>Avg score</th><th>Max score</th>"
        "<th>Score sparkline</th></tr>" + "".join(host_rows) + "</table>"
    ) if host_rows else "<p><i>No predictions in window.</i></p>"

    # Email timeline (most recent first, capped)
    email_rows = []
    for e in sorted(emails, key=lambda r: r.get("ts", ""), reverse=True)[:200]:
        sev = e.get("severity", "?")
        notified = "YES" if e.get("notified") else "no"
        email_rows.append(
            f"<tr><td>{escape(str(e.get('ts', '')))}</td>"
            f"<td>{escape(str(e.get('display_name') or e.get('hostname') or '?'))}</td>"
            f'<td><span class="pill" style="background:{_SEV_COLOR.get(sev, "#888")}">'
            f"{escape(sev)}</span></td>"
            f"<td>{escape(str(e.get('attack_type', '?')))}</td>"
            f"<td>{escape(notified)}</td>"
            f"<td><code>{escape(str(e.get('message', '')))}</code></td>"
            f"<td>{escape(', '.join(e.get('recipients') or []))}</td></tr>"
        )
    emails_table = (
        "<table><tr><th>Time (UTC)</th><th>Host</th><th>Severity</th>"
        "<th>Attack</th><th>Notified</th><th>Outcome</th><th>Recipients</th></tr>"
        + "".join(email_rows) + "</table>"
    ) if email_rows else "<p><i>No email events in window.</i></p>"

    # Recent predictions (cap)
    pred_rows = []
    for p in sorted(predictions, key=lambda r: r.get("ts", ""), reverse=True)[:300]:
        sev = p.get("severity", "?")
        pred_rows.append(
            f"<tr><td>{escape(str(p.get('ts', '')))}</td>"
            f"<td>{escape(str(p.get('display_name') or p.get('hostname') or '?'))}</td>"
            f'<td><span class="pill" style="background:{_SEV_COLOR.get(sev, "#888")}">'
            f"{escape(sev)}</span></td>"
            f"<td>{p.get('score', '-')}</td>"
            f"<td>{escape(str(p.get('attack_type', '?')))}</td>"
            f"<td>{p.get('attack_confidence', '-')}</td>"
            f"<td>{escape(str(p.get('source', '')))}</td></tr>"
        )
    pred_table = (
        "<table><tr><th>Time (UTC)</th><th>Host</th><th>Severity</th>"
        "<th>Score</th><th>Attack</th><th>Conf</th><th>Source</th></tr>"
        + "".join(pred_rows) + "</table>"
    ) if pred_rows else "<p><i>No predictions in window.</i></p>"

    # Feature snapshots (last per host shown inline; full data in CSV)
    last_features_per_host: Dict[str, Dict] = {}
    for f in features:
        host = f.get("display_name") or f.get("hostname") or "?"
        prev = last_features_per_host.get(host)
        if prev is None or (f.get("ts", "") > prev.get("ts", "")):
            last_features_per_host[host] = f
    feat_rows = []
    for host, f in sorted(last_features_per_host.items()):
        feats = f.get("features") or {}
        items = "<br>".join(
            f"<code>{escape(str(k))}</code>={escape(str(v))}"
            for k, v in list(feats.items())[:24]
        )
        more = "" if len(feats) <= 24 else f"<br><i>... +{len(feats)-24} more (see features.csv)</i>"
        feat_rows.append(
            f"<tr><td>{escape(host)}</td>"
            f"<td>{escape(str(f.get('ts', '')))}</td>"
            f"<td>{items}{more}</td></tr>"
        )
    feat_table = (
        "<table><tr><th>Host</th><th>Last sample (UTC)</th><th>Features</th></tr>"
        + "".join(feat_rows) + "</table>"
    ) if feat_rows else "<p><i>No feature snapshots in window.</i></p>"

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>AI-Ops {escape(kind)} report</title>
<style>{css}</style></head>
<body>
  <h1>ZabbixAIOps - {escape(kind.capitalize())} report</h1>
  <div class="meta">Window: <code>{escape(rng)}</code>
    &middot; generated <code>{escape(datetime.now(timezone.utc).isoformat(timespec='seconds'))}</code></div>
  <div class="kpis">{kpi_html}</div>

  <h2>Per-host overview</h2>{hosts_table}

  <h2>Email-alert timeline (most recent 200)</h2>{emails_table}

  <h2>Predictions (most recent 300)</h2>{pred_table}

  <h2>Latest feature snapshot per host</h2>{feat_table}

  <p class="meta" style="margin-top:24px">
    Full data exported alongside this file: <code>predictions.csv</code>,
    <code>features.csv</code>, <code>emails.csv</code>, <code>summary.json</code>.
  </p>
</body></html>
"""


# ══════════════════════════════════════════════════════════════════
# Email delivery
# ══════════════════════════════════════════════════════════════════

def _send_email_with_attachments(*, subject: str, html_body: str,
                                 attachments: Iterable[Path]) -> bool:
    if not ALERT_RECIPIENTS:
        print("[email] no ALERT_RECIPIENTS in .env - skipping send")
        return False
    if not (ALERT_SMTP_HOST and ALERT_SENDER):
        print("[email] SMTP not configured - skipping send")
        return False

    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = ALERT_SENDER
    msg["To"] = ", ".join(ALERT_RECIPIENTS)
    msg.attach(MIMEText(html_body, "html"))

    for path in attachments:
        if not path.exists():
            continue
        part = MIMEBase("application", "octet-stream")
        with path.open("rb") as fh:
            part.set_payload(fh.read())
        encoders.encode_base64(part)
        part.add_header("Content-Disposition",
                        f'attachment; filename="{path.name}"')
        msg.attach(part)

    # Try password as-is first (Google Workspace / FPT accounts accept spaces),
    # then fall back to stripped version for standard Gmail app passwords.
    smtp_password = ALERT_SMTP_PASSWORD or ""
    try:
        with smtplib.SMTP(ALERT_SMTP_HOST, ALERT_SMTP_PORT, timeout=20) as srv:
            if ALERT_SMTP_PORT == 587:
                srv.starttls()
            if ALERT_SMTP_USER and smtp_password:
                srv.login(ALERT_SMTP_USER, smtp_password)
            srv.sendmail(ALERT_SENDER, ALERT_RECIPIENTS, msg.as_string())
        print(f"[email] sent to {len(ALERT_RECIPIENTS)} recipient(s)")
        return True
    except Exception as exc:
        print(f"[email] FAILED: {exc}")
        return False


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def _parse_iso(s: str) -> datetime:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _resolve_window(args) -> tuple[datetime, datetime, str]:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    if args.since or args.until:
        end = _parse_iso(args.until) if args.until else now
        start = _parse_iso(args.since) if args.since else end - timedelta(hours=args.hours or 1)
        return start, end, args.kind or "custom"
    if args.kind == "daily":
        end = now
        start = end - timedelta(days=1)
        return start, end, "daily"
    # short
    return now - timedelta(hours=args.hours), now, args.kind or "short"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate AIOps runtime report")
    ap.add_argument("--kind", choices=("daily", "short", "custom"), default="short",
                    help="Report kind (affects file naming + default window)")
    ap.add_argument("--hours", type=float, default=2.0,
                    help="Short-window length in hours (default 2)")
    ap.add_argument("--since", help="UTC ISO start (overrides --hours/--kind)")
    ap.add_argument("--until", help="UTC ISO end (default: now)")
    ap.add_argument("--email", action="store_true",
                    help="Email the bundle to ALERT_RECIPIENTS in .env")
    ap.add_argument("--out-dir", help="Override output directory")
    args = ap.parse_args(argv)

    start, end, kind = _resolve_window(args)
    stamp = end.strftime("%Y%m%dT%H%M%SZ")
    base = Path(args.out_dir) if args.out_dir else (
        REPORTS_ROOT / end.strftime("%Y-%m-%d") / f"{kind}_{stamp}"
    )
    base.mkdir(parents=True, exist_ok=True)

    predictions = list(report_logger.iter_records("predictions", start, end))
    features = list(report_logger.iter_records("features", start, end))
    emails = list(report_logger.iter_records("emails", start, end))

    summary = _summarise(predictions, features, emails)
    summary["window"] = {"start": start.isoformat(), "end": end.isoformat(),
                         "kind": kind}

    # Persist artifacts
    (base / "summary.json").write_text(json.dumps(summary, indent=2,
                                                  ensure_ascii=False),
                                       encoding="utf-8")
    n_p = _write_csv(predictions, base / "predictions.csv")
    n_f = _write_csv([_flatten_features(r) for r in features],
                     base / "features.csv")
    n_e = _write_csv(emails, base / "emails.csv")

    html = _render_html(kind=kind, start=start, end=end, summary=summary,
                        predictions=predictions, emails=emails, features=features)
    (base / "report.html").write_text(html, encoding="utf-8")

    (base / "README.txt").write_text(
        "ZabbixAIOps report bundle\n"
        f"Kind     : {kind}\n"
        f"Window   : {start.isoformat()} -> {end.isoformat()} (UTC)\n"
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
        f"Counts   : predictions={n_p}, features={n_f}, emails={n_e}\n"
        "Files    : report.html, summary.json, predictions.csv, features.csv, emails.csv\n",
        encoding="utf-8",
    )

    print(f"[report] wrote {base}")
    print(f"         predictions={n_p}  features={n_f}  emails={n_e}")

    if args.email:
        if not ALERT_EMAIL_ENABLED:
            print("[email] ALERT_EMAIL_ENABLED=false - skipping send")
        else:
            subject = (
                f"[ZabbixAIOps] {kind} report "
                f"{start.strftime('%Y-%m-%d %H:%M')}-{end.strftime('%H:%M')} UTC"
            )
            _send_email_with_attachments(
                subject=subject,
                html_body=html,
                attachments=[
                    base / "report.html",
                    base / "summary.json",
                    base / "predictions.csv",
                    base / "features.csv",
                    base / "emails.csv",
                ],
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
