#!/usr/bin/env python3
"""
Replicate template dashboard 369 ('AIOpsTest', bound to Windows-quannh) for
each Ubuntu client, rebinding to its Linux items, plus appending AI prediction
widgets.

Output dashboards:
  AIOpsTest — Ubuntu-quannh
  AIOpsTest — Ubuntu-quannh4

Idempotent: existing dashboards with the target name are deleted first.
"""
import json
import sys
import urllib.request
from typing import Dict, List

URL = "http://192.168.10.10/zabbix/api_jsonrpc.php"
USER, PASS = "Admin", "zabbix"

# Hosts to build dashboards for
TARGETS = ["Ubuntu-quannh", "Ubuntu-quannh4"]

# Linux item key set we need
WANT_KEYS = [
    "system.cpu.util",
    "vm.memory.size[available]",
    "system.uptime",
    "vfs.fs.size[/,used]",
    "zabbix[host,agent,available]",
    'net.if.in["ens33"]',
    'net.if.out["ens33"]',
]
AI_KEYS = [
    "ai.anomaly.score",
    "ai.anomaly.severity",
    "ai.anomaly.severity_code",
    "ai.anomaly.details",
    "ai.anomaly.attack_type",
    "ai.anomaly.attack_confidence",
]


# ── Zabbix JSON-RPC helper ────────────────────────────────────────
_rid = [0]
_TOKEN = [None]   # populated by login()
def call(method, params, auth=None):
    _rid[0] += 1
    payload = {"jsonrpc": "2.0", "method": method, "params": params, "id": _rid[0]}
    tok = auth if auth is not None else _TOKEN[0]
    if tok and method not in ("user.login", "apiinfo.version"):
        payload["auth"] = tok
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json-rpc"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=10).read())
    if "error" in resp:
        raise RuntimeError(f"{method}: {resp['error']}")
    return resp["result"]


def get_items_map(hostid: str, keys: List[str]) -> Dict[str, str]:
    items = call("item.get", {
        "hostids": hostid,
        "filter": {"key_": keys},
        "output": ["itemid", "key_"],
    })
    return {i["key_"]: i["itemid"] for i in items}


# ── Dashboard widget builders ─────────────────────────────────────
# Helpers to build widget field arrays. Field types per Zabbix 6.0 API:
#   0 = integer, 1 = string, 4 = item, 5 = graph (prototype), 6 = graph,
#   7 = host group, 8 = host, ... (see API docs)

def f_int(name, value):    return {"type": 0, "name": name, "value": str(value)}
def f_str(name, value):    return {"type": 1, "name": name, "value": str(value)}
def f_item(name, value):   return {"type": 4, "name": name, "value": str(value)}


def w_graph_classic(name, x, y, w, h, itemid):
    """Simple 'graph' widget rendering one item as a graph (source_type=1)."""
    return {
        "type": "graph", "name": name,
        "x": x, "y": y, "width": w, "height": h,
        "fields": [
            f_int("source_type", 1),
            f_item("itemid", itemid),
        ],
    }


def w_problems(name, x, y, w, h):
    return {
        "type": "problems", "name": name,
        "x": x, "y": y, "width": w, "height": h,
        "fields": [
            f_int("severities", 0), f_int("severities", 1), f_int("severities", 2),
            f_int("severities", 3), f_int("severities", 4), f_int("severities", 5),
            f_int("show_opdata", 1), f_int("show_suppressed", 1),
            f_int("unacknowledged", 1),
        ],
    }


def w_item_value(name, x, y, w, h, itemid):
    return {
        "type": "item", "name": name,
        "x": x, "y": y, "width": w, "height": h,
        "fields": [
            f_item("itemid", itemid),
            # show: 1=description, 2=value, 3=time, 4=change indicator
            f_int("show", 1), f_int("show", 2), f_int("show", 3),
        ],
    }


def w_plaintext(name, x, y, w, h, itemid, lines=10, html=0):
    return {
        "type": "plaintext", "name": name,
        "x": x, "y": y, "width": w, "height": h,
        "fields": [
            f_item("itemids", itemid),
            f_int("show_lines", lines),
            f_int("show_as_html", html),
        ],
    }


def w_svggraph(name, x, y, w, h, itemid, hostname, color="FF465C", graph_type=0):
    """SVG graph widget rendering an item time-series."""
    return {
        "type": "svggraph", "name": name,
        "x": x, "y": y, "width": w, "height": h,
        "fields": [
            f_item("ds.0.itemids.0", itemid),
            f_str("ds.0.hosts.0", hostname),
            f_int("ds.0.type", graph_type),    # 0=line, 1=staircase
            f_str("ds.0.color", color),
            f_int("ds.0.fill", 3),
            f_str("time_period.from", "now-1h"),
            f_str("time_period.to", "now"),
        ],
    }


# ── Build full per-host widget set ────────────────────────────────
def build_widgets(hostname: str, mon: Dict[str, str], ai: Dict[str, str]) -> List[dict]:
    widgets = []

    # ── Section 1: System monitoring (clone of template 369) ──────
    if "system.cpu.util" in mon:
        widgets.append(w_graph_classic("CPU Utilization",      0, 0, 12, 5, mon["system.cpu.util"]))
    widgets.append(w_problems("Active Problems", 12, 0, 12, 5))

    if "system.uptime" in mon:
        widgets.append(w_plaintext("System Uptime", 0, 5, 12, 4, mon["system.uptime"], lines=1, html=1))
    if "vm.memory.size[available]" in mon:
        widgets.append(w_graph_classic("Available Memory",     12, 5, 12, 4, mon["vm.memory.size[available]"]))

    if "vfs.fs.size[/,used]" in mon:
        widgets.append(w_graph_classic("Disk / Used",          0, 9, 12, 5, mon["vfs.fs.size[/,used]"]))
    if 'net.if.in["ens33"]' in mon:
        widgets.append(w_graph_classic("Network In (ens33)",   12, 9, 12, 5, mon['net.if.in["ens33"]']))

    if 'net.if.out["ens33"]' in mon:
        widgets.append(w_graph_classic("Network Out (ens33)",  0, 14, 12, 5, mon['net.if.out["ens33"]']))
    if "zabbix[host,agent,available]" in mon:
        widgets.append(w_graph_classic("Zabbix Agent Available", 12, 14, 12, 5,
                                       mon["zabbix[host,agent,available]"]))

    # ── Section 2: AI prediction (appended) ───────────────────────
    if "ai.anomaly.severity" in ai:
        widgets.append(w_item_value("AI: Current Severity",  0, 19, 8, 4, ai["ai.anomaly.severity"]))
    if "ai.anomaly.attack_type" in ai:
        widgets.append(w_item_value("AI: Detected Attack",   8, 19, 8, 4, ai["ai.anomaly.attack_type"]))
    if "ai.anomaly.attack_confidence" in ai:
        widgets.append(w_item_value("AI: Attack Confidence", 16, 19, 8, 4,
                                    ai["ai.anomaly.attack_confidence"]))

    if "ai.anomaly.score" in ai:
        widgets.append(w_svggraph("AI: Anomaly Score",       0, 23, 12, 5,
                                  ai["ai.anomaly.score"], hostname, color="FF465C"))
    if "ai.anomaly.severity_code" in ai:
        widgets.append(w_svggraph("AI: Severity Code",       12, 23, 12, 5,
                                  ai["ai.anomaly.severity_code"], hostname,
                                  color="FFB347", graph_type=1))

    if "ai.anomaly.details" in ai:
        widgets.append(w_plaintext("AI: Detection Details (JSON)",
                                   0, 28, 24, 5, ai["ai.anomaly.details"], lines=20))

    return widgets


# ── Main ──────────────────────────────────────────────────────────
def main():
    _TOKEN[0] = call("user.login", {"username": USER, "password": PASS})
    print(f"Logged in to {URL} (Zabbix {call('apiinfo.version', {})})\n")

    for hostname in TARGETS:
        print(f"========== {hostname} ==========")
        h = call("host.get", {"filter": {"host": [hostname]}, "output": ["hostid"]})
        if not h:
            print(f"  SKIP — host '{hostname}' not found")
            continue
        hostid = h[0]["hostid"]

        mon = get_items_map(hostid, WANT_KEYS)
        ai = get_items_map(hostid, AI_KEYS)
        missing_mon = [k for k in WANT_KEYS if k not in mon]
        missing_ai = [k for k in AI_KEYS if k not in ai]
        print(f"  Resolved {len(mon)}/{len(WANT_KEYS)} mon items, "
              f"{len(ai)}/{len(AI_KEYS)} AI items")
        if missing_mon:
            print(f"  WARN: missing mon items: {missing_mon}")
        if missing_ai:
            print(f"  WARN: missing AI items: {missing_ai}")

        dash_name = f"AIOpsTest — {hostname}"

        # Delete existing dashboard with same name (idempotency)
        existing = call("dashboard.get", {
            "filter": {"name": [dash_name]}, "output": ["dashboardid"],
        })
        if existing:
            ids = [d["dashboardid"] for d in existing]
            call("dashboard.delete", ids)
            print(f"  Deleted existing dashboard(s): {ids}")

        widgets = build_widgets(hostname, mon, ai)
        result = call("dashboard.create", {
            "name": dash_name,
            "display_period": 60,
            "auto_start": 1,
            "private": 0,
            "pages": [{"name": "AIOps", "widgets": widgets}],
        })
        new_id = result["dashboardids"][0]
        print(f"  Created dashboard '{dash_name}' (id={new_id}) with {len(widgets)} widgets")
        print(f"  → http://192.168.10.10/zabbix/zabbix.php?action=dashboard.view&dashboardid={new_id}\n")

    call("user.logout", [])
    print("Done.")


if __name__ == "__main__":
    sys.exit(main() or 0)
