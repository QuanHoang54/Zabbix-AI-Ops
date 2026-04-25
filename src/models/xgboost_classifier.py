"""
XGBoost Attack Classifier — independent module for loading and inference.

Provides a self-contained classifier that:
1. Loads the trained XGBoost model + scaler + artifacts
2. Extracts features from LSTM (latent vector, reconstruction errors, window stats)
3. Predicts attack type with confidence score

Usage:
    from src.models.xgboost_classifier import AttackClassifier

    classifier = AttackClassifier.load(model_dir="Users/tonydinh/models/xgboost")
    result = classifier.classify(lstm_model, X_window, device)
    # result = {'attack_type': 'ddos_flood', 'confidence': 0.98, 'probabilities': {...}}
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import xgboost as xgb


# ══════════════════════════════════════════════════════════════════
# Baseline-aware gating
# ══════════════════════════════════════════════════════════════════
# Mirrors `_EXTENDED_BASELINE` from attack_dataset_seed.py — used at
# inference to verify the predicted class's signature features are
# actually elevated above normal baseline before trusting the label.
# If the signature isn't present, we downgrade the prediction (the
# window is anomalous per LSTM but doesn't match the claimed pattern).

_BASELINE_REF: Dict[str, tuple] = {
    # (mean, std)
    'tcp_established':         ( 75.0,  45.0),
    'tcp_syn_recv':            (110.0, 200.0),
    'tcp_time_wait':           (190.0, 175.0),
    'auth_fail_count':         (  1.5,   4.5),
    'http_sqli_pattern_count': (  0.3,   0.8),
    'http_5xx_count':          (  0.5,   1.5),
    'http_4xx_count':          (  2.0,   4.0),
    'http_req_rate':           ( 12.0,  15.0),
    'net_in_bytes':            (3500.0, 3000.0),
    'net_out_bytes':           (3500.0, 2000.0),
    'disk_read_rate':          (  0.5,   2.0),
    'ctx_switches':            (2950.0, 2250.0),
    'proc_num':                (470.0,  80.0),
    'mem_used_pct':            ( 52.0,  10.0),
    'swap_used_pct':           (  3.0,   4.0),
}

# For each predicted class, gating rules. Each entry is a dict:
#   'require'  : list of groups; each group = list of (feature, min_z).
#                ALL groups must pass; within a group ANY feature passing
#                is enough (OR semantics).
#   'forbid'   : list of (feature, max_z). If ANY of these features
#                exceeds max_z, the signature does NOT match. Used to
#                discriminate classes that share a feature (e.g.
#                data_exfiltration must have LOW tcp_syn_recv to
#                distinguish from reflected ddos_flood).
_CLASS_SIGNATURES: Dict[str, dict] = {
    # ddos_flood (post-gate, soft): require tcp_syn_recv elevated AND
    # (net_in OR net_out OR tcp_established elevated). The second group
    # now also accepts elevated tcp_established so pure SYN floods that
    # leak some half-completed handshakes still pass without needing the
    # net_in/out features (which are tiny under hping3 -S --flood since
    # SYN packets are only 64 bytes).
    # Pure SYN floods with tcp_syn_recv >= 2.0σ are caught earlier by
    # _HARD_OVERRIDES (priority 3 below) and never reach this gate.
    'ddos_flood': {
        'require': [
            [('tcp_syn_recv', 1.5)],
            [('net_in_bytes', 1.5),
             ('net_out_bytes', 2.0),
             ('tcp_established', 2.0)],
        ],
        'forbid': [],
    },
    # data_exfiltration: high net_out and disk_read, but tcp_syn_recv
    # MUST be near baseline (true exfil uses one persistent C2 conn,
    # not many half-open SYNs — this is what distinguishes it from
    # reflected/RST-amplified DDoS).
    'data_exfiltration': {
        'require': [
            [('net_out_bytes', 2.0)],
        ],
        'forbid': [('tcp_syn_recv', 1.0)],
    },
    'brute_force': {
        'require': [[('auth_fail_count', 2.0)]],
        'forbid':  [],
    },
    'sql_injection': {
        'require': [[('http_sqli_pattern_count', 2.0)]],
        'forbid':  [],
    },
    'slow_http': {
        # Many established conns but tcp_syn_recv stays NORMAL
        'require': [[('tcp_established', 3.0)]],
        'forbid':  [('tcp_syn_recv', 1.5)],
    },
    'fork_bomb': {
        'require': [[('proc_num', 2.0)]],
        'forbid':  [],
    },
    'memory_leak': {
        'require': [[('mem_used_pct', 2.0)], [('swap_used_pct', 2.0)]],
        'forbid':  [],
    },
    'heavy_transfer': {
        'require': [[('net_in_bytes', 2.0)]],
        'forbid':  [('tcp_syn_recv', 1.5)],  # not a flood
    },
    'cryptominer':  {'require': [], 'forbid': []},
    'ransomware':   {'require': [], 'forbid': []},
    'disk_failure': {'require': [], 'forbid': []},
}


# Each rule is evaluated with OR semantics across the listed groups,
# AND semantics within a group. Higher priority = checked first.
_HARD_OVERRIDES = [
    # Priority 1 — SQL injection (HTTP-layer signature is unique)
    {
        'attack': 'sql_injection',
        'groups': [
            [('http_sqli_pattern_count', 4.0)],  # >> baseline
        ],
    },
    # Priority 2 — Brute force (auth-layer signature is unique)
    # Forbid tcp_syn_recv from also being extreme — when BOTH auth_fail
    # and a SYN flood are present (real attackers often combine), the
    # DDoS rule below should win because its magnitude is far larger.
    {
        'attack': 'brute_force',
        'groups': [
            [('auth_fail_count', 4.0)],
        ],
        'forbid': [('tcp_syn_recv', 1.5)],
    },
    # Priority 3 — DDoS flood: SYN flood OR connection flood OR L7/HTTP flood
    # Three variants:
    #   (a) classic SYN flood        — tcp_syn_recv extreme
    #   (b) reflected/amplified      — tcp_established + net (in OR out) extreme
    #   (c) HTTP / L7 flood          — tcp_established + http_req_rate extreme
    #                                   (net_in/out can stay near baseline,
    #                                    syn_recv stays low — calibrated
    #                                    against real `ab`/`wrk` captures)
    # forbid auth_fail to avoid stealing brute_force windows
    {
        'attack': 'ddos_flood',
        'groups': [
            [('tcp_syn_recv', 2.0)],                                 # (a) SYN-flood (hping3 -S --flood)
            [('tcp_established', 3.0), ('net_in_bytes', 3.0)],       # (b) net_in flood
            [('tcp_established', 3.0), ('net_out_bytes', 3.0)],      # (b) reflected
            [('tcp_established', 3.5), ('http_req_rate', 4.0)],      # (c) L7/HTTP flood
        ],
        'forbid': [('auth_fail_count', 3.0)],
    },
]


def _hard_override(
    win_max_raw: np.ndarray,
    feature_cols: List[str],
) -> Optional[str]:
    """Check hard-override rules; return forced attack name or None."""

    def z_of(feat: str) -> Optional[float]:
        if feat not in feature_cols or feat not in _BASELINE_REF:
            return None
        bl_mean, bl_std = _BASELINE_REF[feat]
        if bl_std <= 0:
            return None
        idx = feature_cols.index(feat)
        return (float(win_max_raw[idx]) - bl_mean) / bl_std

    for rule in _HARD_OVERRIDES:
        # forbid: any forbid feature exceeding its z disqualifies the rule
        forbidden = False
        for feat, max_z in rule.get('forbid', []):
            z = z_of(feat)
            if z is not None and z > max_z:
                forbidden = True
                break
        if forbidden:
            continue
        # groups: OR semantics. ANY group fully passing fires the rule.
        for group in rule['groups']:
            group_pass = True
            for feat, min_z in group:
                z = z_of(feat)
                if z is None or z < min_z:
                    group_pass = False
                    break
            if group_pass:
                return rule['attack']
    return None


def _baseline_gate(
    attack_type: str,
    win_max_raw: np.ndarray,
    feature_cols: List[str],
) -> Dict:
    """Verify the predicted class's signature features.

    Two-part check:
      'require' — list of groups; ALL groups must pass; within each group
                  ANY listed feature meeting its z-threshold passes.
      'forbid'  — list of (feature, max_z); if ANY exceed max_z, fail.

    Returns dict with:
        signature_match : bool
        max_z           : float — strongest signature z-score found
        notes           : str  — diagnostic detail
    """
    rules = _CLASS_SIGNATURES.get(attack_type)
    if not rules or (not rules.get('require') and not rules.get('forbid')):
        return {'signature_match': True, 'max_z': float('nan'),
                'notes': 'no_signature_check'}

    def z_of(feat: str) -> Optional[float]:
        if feat not in feature_cols or feat not in _BASELINE_REF:
            return None
        bl_mean, bl_std = _BASELINE_REF[feat]
        if bl_std <= 0:
            return None
        idx = feature_cols.index(feat)
        return (float(win_max_raw[idx]) - bl_mean) / bl_std

    all_z: List[float] = []
    failed = []

    # require: every group must pass
    for grp_idx, group in enumerate(rules.get('require', [])):
        group_pass = False
        details = []
        for feat, min_z in group:
            z = z_of(feat)
            if z is None:
                continue
            all_z.append(z)
            details.append(f'{feat}={z:.2f}/{min_z:.2f}')
            if z >= min_z:
                group_pass = True
        if not group_pass:
            failed.append(f'req_g{grp_idx}[{",".join(details) or "no_features"}]')

    # forbid: none may exceed max_z
    for feat, max_z in rules.get('forbid', []):
        z = z_of(feat)
        if z is None:
            continue
        all_z.append(z)
        if z > max_z:
            failed.append(f'forbid {feat}={z:.2f}>{max_z:.2f}')

    if not all_z:
        return {'signature_match': True, 'max_z': float('nan'),
                'notes': 'no_overlap'}

    max_z = max(all_z)
    match = len(failed) == 0
    notes = 'ok' if match else 'failed: ' + '; '.join(failed)
    return {'signature_match': match, 'max_z': max_z, 'notes': notes}


class AttackClassifier:
    """
    Two-stage attack classifier using LSTM features + XGBoost.

    Independently scoped — only requires a trained LSTM model at inference time.
    """

    def __init__(
        self,
        model: xgb.XGBClassifier,
        scaler,
        attack_types: List[str],
        feature_names: List[str],
        feature_config: Dict,
    ):
        self.model = model
        self.scaler = scaler
        self.attack_types = attack_types
        self.feature_names = feature_names
        self.feature_config = feature_config

    @classmethod
    def load(cls, model_dir: str) -> 'AttackClassifier':
        """Load a trained classifier from a directory containing model, scaler, and artifacts."""
        model_dir = Path(model_dir)

        # Load XGBoost model
        model = xgb.XGBClassifier()
        model.load_model(str(model_dir / "xgboost_classifier.json"))

        # Load scaler
        with open(model_dir / "xgboost_scaler.pkl", 'rb') as f:
            scaler = pickle.load(f)

        # Load artifacts
        with open(model_dir / "xgboost_artifacts.json", 'r') as f:
            artifacts = json.load(f)

        return cls(
            model=model,
            scaler=scaler,
            attack_types=artifacts['attack_types'],
            feature_names=artifacts['feature_names'],
            feature_config=artifacts.get('feature_extraction', {}),
        )

    def extract_features(
        self,
        lstm_model: torch.nn.Module,
        X_windows: np.ndarray,
        device: torch.device,
        feature_cols: List[str],
    ) -> np.ndarray:
        """
        Extract XGBoost input features from LSTM Autoencoder.

        Parameters
        ----------
        lstm_model : trained LSTM Autoencoder (must have .encode() and .forward())
        X_windows : np.ndarray, shape (n, window_size, n_features)
        device : torch device
        feature_cols : list of metric feature column names

        Returns
        -------
        np.ndarray, shape (n, n_xgb_features)
        """
        lstm_model.eval()
        X_t = torch.FloatTensor(X_windows).to(device)
        batch_size = 256

        all_latent = []
        all_recon = []

        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                batch = X_t[i:i + batch_size]
                latent = lstm_model.encode(batch)
                recon = lstm_model(batch)
                all_latent.append(latent.cpu().numpy())
                all_recon.append(recon.cpu().numpy())

        latent_arr = np.concatenate(all_latent, axis=0)
        recon_arr = np.concatenate(all_recon, axis=0)

        # Per-feature MSE (averaged over timesteps)
        per_feat_err = ((X_windows - recon_arr) ** 2).mean(axis=1)

        # Window statistics
        win_mean = X_windows.mean(axis=1)
        win_std = X_windows.std(axis=1)
        win_max = X_windows.max(axis=1)

        use_latent = self.feature_config.get('use_latent', True)
        use_errors = self.feature_config.get('use_errors', True)
        use_stats = self.feature_config.get('use_stats', True)

        parts = []
        if use_latent:
            parts.append(latent_arr)
        if use_errors:
            parts.append(per_feat_err)
        if use_stats:
            parts.append(win_mean)
            parts.append(win_std)
            parts.append(win_max)

        return np.concatenate(parts, axis=1)

    def classify(
        self,
        lstm_model: torch.nn.Module,
        X_windows: np.ndarray,
        device: torch.device,
        feature_cols: List[str],
        X_windows_raw: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """
        Classify attack type for each window.

        Parameters
        ----------
        lstm_model : trained LSTM Autoencoder
        X_windows : np.ndarray, shape (n, window_size, n_features)
        device : torch device
        feature_cols : list of metric feature column names

        Returns
        -------
        list of dicts, each with:
            attack_type : str
            attack_type_idx : int
            confidence : float
            probabilities : dict[str, float]
        """
        features = self.extract_features(lstm_model, X_windows, device, feature_cols)
        features_sc = self.scaler.transform(features)

        preds = self.model.predict(features_sc)
        probas = self.model.predict_proba(features_sc)

        # Per-window raw max for baseline gating (feature_cols is the
        # 21-feature metric order — same as X_windows[..., :n_feat]).
        # If raw windows not supplied, skip gating (X_windows are scaled
        # values for the LSTM and have no meaning vs raw baseline).
        gating_enabled = X_windows_raw is not None
        if gating_enabled:
            win_max_raw = X_windows_raw.max(axis=1)  # shape (n, n_feat)

        results = []
        for i, (pred, proba) in enumerate(zip(preds, probas)):
            pred_idx = int(pred)
            attack_type = self.attack_types[pred_idx]
            confidence = float(proba[pred_idx])

            # ── Hard-override (Apr 2026) ─────────────────────────────
            # If raw signature features unmistakably match one of the
            # priority attacks (ddos_flood / brute_force / sql_injection),
            # FORCE that class regardless of XGBoost argmax. Bypasses
            # the soft gating logic below.
            hard_forced = None
            if gating_enabled:
                hard_forced = _hard_override(win_max_raw[i], feature_cols)
            if hard_forced is not None:
                forced_idx = (self.attack_types.index(hard_forced)
                              if hard_forced in self.attack_types else pred_idx)
                forced_p = float(proba[forced_idx]) if forced_idx < len(proba) else 0.0
                results.append({
                    'attack_type': hard_forced,
                    'raw_attack_type': attack_type,
                    'attack_type_idx': forced_idx,
                    'confidence': max(0.90, forced_p),  # high — signature is unmistakable
                    'raw_confidence': confidence,
                    'signature_match': True,
                    'signature_max_z': float('nan'),
                    'gate_notes': f'hard_override:{hard_forced}',
                    'rerouted_from': attack_type if attack_type != hard_forced else None,
                    'probabilities': {
                        self.attack_types[k]: float(p) for k, p in enumerate(proba)
                    },
                })
                continue

            if gating_enabled:
                gate = _baseline_gate(attack_type, win_max_raw[i], feature_cols)
            else:
                gate = {'signature_match': True, 'max_z': float('nan'),
                        'notes': 'gating_disabled'}

            gated_attack_type = attack_type
            gated_confidence = confidence
            rerouted_from = None

            # ── High-confidence bypass for priority attacks (v8) ─────
            # Once XGBoost has been fine-tuned on real captured windows,
            # high-confidence predictions for the 3 priority attacks
            # (brute_force / ddos_flood / sql_injection) are accepted
            # without the soft-gate require check. Real attacks often
            # have intermittent signature features within a window
            # (e.g. sporadic SQLi pings) that the synthetic-calibrated
            # gate rejects, even when the model is confidently right.
            # A forbid-only check still runs to prevent obvious mismatch.
            _PRIORITY = {'brute_force', 'ddos_flood', 'sql_injection'}
            if (gating_enabled and not gate['signature_match']
                    and confidence >= 0.85 and attack_type in _PRIORITY):
                # Run only the forbid checks; skip require thresholds.
                rules = _CLASS_SIGNATURES.get(attack_type, {})
                forbid_violated = False
                for feat, max_z in rules.get('forbid', []):
                    if feat in feature_cols and feat in _BASELINE_REF:
                        bl_mean, bl_std = _BASELINE_REF[feat]
                        if bl_std > 0:
                            z = (float(win_max_raw[i][feature_cols.index(feat)])
                                 - bl_mean) / bl_std
                            if z > max_z:
                                forbid_violated = True
                                break
                if not forbid_violated:
                    gate = {'signature_match': True, 'max_z': gate['max_z'],
                            'notes': f'priority_high_conf_bypass:{attack_type}'}

            if gating_enabled and not gate['signature_match']:
                # Fallback: among ALL classes whose signature matches,
                # pick the one with the STRONGEST signature (highest
                # max_z), regardless of XGBoost probability. This
                # rescues real-world attacks whose synthetic-trained
                # XGBoost probability is near zero but whose raw
                # signature features are unmistakably elevated.
                candidates = []
                for alt_idx in range(len(self.attack_types)):
                    if alt_idx == pred_idx:
                        continue
                    alt_type = self.attack_types[alt_idx]
                    if alt_type == 'normal':
                        continue
                    # Only consider classes with a real signature defined
                    # — empty-signature classes (cryptominer, ransomware,
                    # disk_failure) auto-pass the gate but provide no
                    # evidence they actually match this window.
                    rules = _CLASS_SIGNATURES.get(alt_type, {})
                    if not rules.get('require') and not rules.get('forbid'):
                        continue
                    alt_gate = _baseline_gate(
                        alt_type, win_max_raw[i], feature_cols)
                    if alt_gate['signature_match']:
                        candidates.append((
                            alt_gate['max_z'],
                            float(proba[alt_idx]),
                            alt_idx,
                            alt_type,
                        ))

                if candidates:
                    # Sort by signature strength (max_z desc), tiebreak
                    # by XGBoost probability (desc).
                    candidates.sort(key=lambda c: (-c[0], -c[1]))
                    _maxz, alt_p, alt_idx, alt_type = candidates[0]
                    rerouted_from = attack_type
                    gated_attack_type = alt_type
                    # Confidence: combine probability with signature
                    # strength so callers see something meaningful.
                    # cap at 0.85 since we overrode the model's argmax.
                    gated_confidence = min(0.85, max(alt_p, 0.5))
                else:
                    gated_attack_type = 'uncertain'
                    gated_confidence = confidence * 0.4

            results.append({
                'attack_type': gated_attack_type,
                'raw_attack_type': attack_type,
                'attack_type_idx': pred_idx,
                'confidence': gated_confidence,
                'raw_confidence': confidence,
                'signature_match': gate['signature_match'],
                'signature_max_z': gate['max_z'],
                'gate_notes': gate['notes'],
                'rerouted_from': rerouted_from,
                'probabilities': {
                    self.attack_types[i]: float(p) for i, p in enumerate(proba)
                },
            })
        return results
