"""
Loosely-coupled email alert module for consecutive anomaly detection.

Tracks anomaly events in a sliding time-window and sends an SMTP email
when the count of High/Disaster severity hits reaches a configurable
threshold.  Completely self-contained — the runner only needs to call
``notifier.record(prediction)`` each iteration.

Usage:
    from src.middleware.email_notifier import AnomalyEmailNotifier

    notifier = AnomalyEmailNotifier()         # reads config on init
    notifier.record(prediction_dict)           # call every loop iteration
"""

import logging
import smtplib
import time
from collections import deque
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# Sliding-window consecutive-hit tracker
# ══════════════════════════════════════════════════════════════════

class _HitTracker:
    """Counts severity hits within a sliding time-window (seconds)."""

    def __init__(self, window_sec: int, required_hits: int):
        self.window_sec = window_sec
        self.required_hits = required_hits
        self._hits: deque = deque()          # timestamps of qualifying hits

    def add(self, ts: float) -> bool:
        """Record a hit and return True if threshold is met."""
        self._hits.append(ts)
        self._prune(ts)
        return len(self._hits) >= self.required_hits

    def _prune(self, now: float):
        cutoff = now - self.window_sec
        while self._hits and self._hits[0] < cutoff:
            self._hits.popleft()

    def reset(self):
        self._hits.clear()

    @property
    def count(self) -> int:
        self._prune(time.time())
        return len(self._hits)


# ══════════════════════════════════════════════════════════════════
# Email formatter
# ══════════════════════════════════════════════════════════════════

def _build_email_body(predictions: List[Dict], source: str) -> str:
    """Build a plain-text + HTML email body from recent anomaly predictions."""
    latest = predictions[-1]
    score = latest['anomaly_score']
    severity = latest['severity']
    attack_type = latest.get('attack_type', 'unknown')
    confidence = latest.get('attack_confidence', 0.0)
    probabilities = latest.get('probabilities', {})

    # Sort attack probabilities descending
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

    lines = [
        "═══════════════════════════════════════════════════",
        "  ZabbixAIOps — ANOMALY ALERT",
        "═══════════════════════════════════════════════════",
        "",
        f"  Severity       : {severity}",
        f"  Anomaly Score  : {score:.6f}",
        f"  Source         : {source}",
        f"  Consecutive    : {len(predictions)} hits in window",
        "",
        "─── Attack Classification ─────────────────────────",
        f"  Top Predicted  : {attack_type}  (confidence: {confidence:.2%})",
        "",
    ]

    if sorted_probs:
        lines.append("  All Attack Type Scores:")
        for atype, prob in sorted_probs:
            bar = "█" * int(prob * 20)
            marker = " ◄── TOP" if atype == attack_type else ""
            lines.append(f"    {atype:<25s} {prob:>7.2%}  {bar}{marker}")
        lines.append("")

    lines += [
        "─── Recent Event History ──────────────────────────",
    ]
    for i, p in enumerate(predictions[-5:], 1):
        ts = p.get('timestamp', '?')
        lines.append(
            f"  [{i}] score={p['anomaly_score']:.6f}  "
            f"sev={p['severity']:<10s} "
            f"attack={p.get('attack_type', '?')}"
        )

    lines += [
        "",
        "═══════════════════════════════════════════════════",
        "  This is an automated alert from ZabbixAIOps ML middleware.",
        "  Adjust thresholds via ALERT_* variables in .env",
        "═══════════════════════════════════════════════════",
    ]
    return "\n".join(lines)


def _build_html_body(predictions: List[Dict], source: str) -> str:
    """Build an HTML version of the alert email."""
    latest = predictions[-1]
    score = latest['anomaly_score']
    severity = latest['severity']
    attack_type = latest.get('attack_type', 'unknown')
    confidence = latest.get('attack_confidence', 0.0)
    probabilities = latest.get('probabilities', {})

    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

    sev_colors = {
        'Warning': '#FFA500',
        'High': '#FF4444',
        'Disaster': '#CC00CC',
    }
    sev_color = sev_colors.get(severity, '#888888')

    prob_rows = ""
    for atype, prob in sorted_probs:
        bar_width = int(prob * 100)
        is_top = " ★" if atype == attack_type else ""
        bg = "#FF4444" if atype == attack_type else "#4488CC"
        prob_rows += (
            f"<tr><td>{atype}{is_top}</td>"
            f"<td>{prob:.2%}</td>"
            f'<td><div style="background:{bg};width:{bar_width}%;height:14px;'
            f'border-radius:3px"></div></td></tr>'
        )

    history_rows = ""
    for p in predictions[-5:]:
        history_rows += (
            f"<tr><td>{p.get('timestamp', '?')}</td>"
            f"<td>{p['anomaly_score']:.6f}</td>"
            f"<td>{p['severity']}</td>"
            f"<td>{p.get('attack_type', '?')}</td></tr>"
        )

    html = f"""
    <div style="font-family:monospace;max-width:700px;margin:auto">
      <h2 style="color:{sev_color}">⚠ ZabbixAIOps Anomaly Alert — {severity}</h2>
      <table style="border-collapse:collapse;width:100%">
        <tr><td><b>Anomaly Score</b></td><td>{score:.6f}</td></tr>
        <tr><td><b>Severity</b></td>
            <td style="color:{sev_color};font-weight:bold">{severity}</td></tr>
        <tr><td><b>Top Attack</b></td><td>{attack_type} ({confidence:.2%})</td></tr>
        <tr><td><b>Source</b></td><td>{source}</td></tr>
        <tr><td><b>Consecutive Hits</b></td><td>{len(predictions)}</td></tr>
      </table>

      <h3>Attack Classification Scores</h3>
      <table style="border-collapse:collapse;width:100%">
        <tr><th style="text-align:left">Attack Type</th>
            <th>Score</th><th style="width:50%">Confidence</th></tr>
        {prob_rows}
      </table>

      <h3>Recent Event History</h3>
      <table style="border-collapse:collapse;width:100%">
        <tr><th>Time</th><th>Score</th><th>Severity</th><th>Attack</th></tr>
        {history_rows}
      </table>

      <p style="color:#888;font-size:11px;margin-top:20px">
        Automated alert from ZabbixAIOps ML middleware.
        Adjust ALERT_* vars in .env to tune thresholds.
      </p>
    </div>
    """
    return html


# ══════════════════════════════════════════════════════════════════
# SMTP sender (standalone, no Zabbix dependency)
# ══════════════════════════════════════════════════════════════════

def _send_smtp_email(
    subject: str,
    text_body: str,
    html_body: str,
    *,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_password: str,
    sender: str,
    recipients: List[str],
    use_tls: bool = True,
) -> bool:
    """Send an email via SMTP. Returns True on success."""
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            if use_tls:
                server.starttls()
            if smtp_user and smtp_password:
                server.login(smtp_user, smtp_password)
            server.sendmail(sender, recipients, msg.as_string())
        logger.info(f"Alert email sent to {recipients}")
        return True
    except Exception as e:
        logger.error(f"Failed to send alert email: {e}")
        return False


# ══════════════════════════════════════════════════════════════════
# Public interface — the notifier
# ══════════════════════════════════════════════════════════════════

class AnomalyEmailNotifier:
    """
    Loosely-coupled anomaly email notifier.

    Call ``record(prediction, source)`` every loop iteration.
    The notifier internally tracks hits and sends an email when
    the threshold is met inside the time-window.

    All configuration is read from ``src.middleware.config`` at
    construction time so the caller doesn't need to pass SMTP details.
    """

    def __init__(
        self,
        *,
        # Override any config value for testing / loose coupling
        smtp_host: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        sender: Optional[str] = None,
        recipients: Optional[List[str]] = None,
        min_severity: Optional[str] = None,
        consecutive_hits: Optional[int] = None,
        time_window_sec: Optional[int] = None,
        email_cooldown_sec: Optional[int] = None,
        enabled: Optional[bool] = None,
    ):
        from src.middleware.config import (
            ALERT_SMTP_HOST, ALERT_SMTP_PORT,
            ALERT_SMTP_USER, ALERT_SMTP_PASSWORD,
            ALERT_SENDER, ALERT_RECIPIENTS,
            ALERT_MIN_SEVERITY, ALERT_CONSECUTIVE_HITS,
            ALERT_TIME_WINDOW_SEC, ALERT_EMAIL_COOLDOWN_SEC,
            ALERT_EMAIL_ENABLED,
        )

        self.smtp_host = smtp_host or ALERT_SMTP_HOST
        self.smtp_port = smtp_port or ALERT_SMTP_PORT
        self.smtp_user = smtp_user or ALERT_SMTP_USER
        self.smtp_password = smtp_password or ALERT_SMTP_PASSWORD
        self.sender = sender or ALERT_SENDER
        self.recipients = recipients or ALERT_RECIPIENTS
        self.min_severity = min_severity or ALERT_MIN_SEVERITY
        self.email_cooldown_sec = email_cooldown_sec or ALERT_EMAIL_COOLDOWN_SEC
        self.enabled = enabled if enabled is not None else ALERT_EMAIL_ENABLED

        _hits = consecutive_hits or ALERT_CONSECUTIVE_HITS
        _window = time_window_sec or ALERT_TIME_WINDOW_SEC
        self._tracker = _HitTracker(window_sec=_window, required_hits=_hits)

        self._recent_preds: deque = deque(maxlen=_hits + 5)
        self._last_email_ts: float = 0.0

        self._SEV_ORDER = {'Normal': 0, 'Warning': 1, 'High': 2, 'Disaster': 3}
        self._min_sev_code = self._SEV_ORDER.get(self.min_severity, 2)

    # ── Public API ────────────────────────────────────────────────

    def record(self, prediction: Dict, source: str = "") -> Dict:
        """
        Record one prediction. Sends email if consecutive threshold
        is met inside the time-window.

        Parameters
        ----------
        prediction : dict from predictor (anomaly_score, severity, attack_type, …)
        source : data source label (e.g. 'zabbix_api', 'sim:cpu_spike')

        Returns
        -------
        dict with 'notified' (bool), 'message' (str)
        """
        if not self.enabled:
            return {'notified': False, 'message': 'Email alerts disabled'}

        if not self.recipients:
            return {'notified': False, 'message': 'No recipients configured'}

        sev = prediction.get('severity', 'Normal')
        sev_code = self._SEV_ORDER.get(sev, 0)

        # Attach timestamp for history display
        import datetime as _dt
        prediction.setdefault('timestamp', _dt.datetime.now().strftime('%H:%M:%S'))

        if sev_code < self._min_sev_code:
            return {'notified': False, 'message': f'Below min severity ({sev})'}

        # Require a *classified* attack — don't email on uncertain/unknown/normal.
        # XGBoost-gated predictions land in {normal, uncertain, unknown} and
        # carry no actionable class for the recipient.
        attack = str(prediction.get('attack_type', 'normal')).lower()
        if attack in ('normal', 'uncertain', 'unknown', '', 'none'):
            return {
                'notified': False,
                'message': f'No classified attack ({attack}) — alert suppressed',
            }

        now = time.time()
        self._recent_preds.append(prediction)
        threshold_met = self._tracker.add(now)

        if not threshold_met:
            remaining = self._tracker.required_hits - self._tracker.count
            return {
                'notified': False,
                'message': f'Tracking ({self._tracker.count}/{self._tracker.required_hits}, need {remaining} more)',
            }

        # Cooldown check
        if (now - self._last_email_ts) < self.email_cooldown_sec:
            wait = self.email_cooldown_sec - (now - self._last_email_ts)
            return {
                'notified': False,
                'message': f'Email cooldown ({wait:.0f}s remaining)',
            }

        # ── Send email ────────────────────────────────────────────
        recent = list(self._recent_preds)
        subject = f"[ZabbixAIOps] {sev} — {prediction.get('attack_type', 'anomaly')} detected"
        text_body = _build_email_body(recent, source)
        html_body = _build_html_body(recent, source)

        sent = _send_smtp_email(
            subject=subject,
            text_body=text_body,
            html_body=html_body,
            smtp_host=self.smtp_host,
            smtp_port=self.smtp_port,
            smtp_user=self.smtp_user,
            smtp_password=self.smtp_password,
            sender=self.sender,
            recipients=self.recipients,
            use_tls=self.smtp_port in (587, 465),
        )

        if sent:
            self._last_email_ts = now
            # Full fresh-start so the next alert is evaluated from a clean
            # window: drop hit-tracker timestamps AND the recent-prediction
            # history that feeds the next email body.
            self._tracker.reset()
            self._recent_preds.clear()
            return {'notified': True, 'message': f'Email sent to {len(self.recipients)} recipient(s) [fresh start]'}
        else:
            return {'notified': False, 'message': 'Email send failed (check SMTP config)'}

    def reset(self):
        """Reset all internal state (useful for testing)."""
        self._tracker.reset()
        self._recent_preds.clear()
        self._last_email_ts = 0.0
