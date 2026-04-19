#!/usr/bin/env python3
"""
Zabbix AI Anomaly Detection — Host & Item/Trigger Setup Script
Connects to the local Zabbix API and creates:
  - Host: Ubuntu-quannh (with Linux OS template for the 14 monitored items)
  - 4 Trapper items for AI output
  - 3 Triggers based on ai.anomaly.severity_code
"""
import json
import os
import sys
import urllib.request
import urllib.error
from getpass import getpass

# ── Configuration ─────────────────────────────────────────────────
ZABBIX_URL    = "http://localhost/zabbix/api_jsonrpc.php"
ZABBIX_USER   = "Admin"
ZABBIX_PASS   = os.getenv("ZABBIX_PASS", "")
TARGET_HOST   = "Ubuntu-quannh"   # Zabbix hostname for the monitored machine
AGENT_IP      = "127.0.0.1"       # IP of the Zabbix agent on Ubuntu-quannh
                                    # Change to actual host IP if different machine

# Template name used in Zabbix 7.x for Linux monitoring
LINUX_TEMPLATE = "Linux by Zabbix agent"

# ── API helper ────────────────────────────────────────────────────
def zapi(method, params, token=None):
    payload = {"jsonrpc": "2.0", "method": method, "params": params, "id": 1}
    if token:
        payload["auth"] = token
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        ZABBIX_URL, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=15).read())
    except urllib.error.URLError as e:
        print(f"  [ERROR] API request failed: {e}")
        sys.exit(1)
    if "error" in resp:
        print(f"  [API ERROR] {method}: {resp['error']}")
        return None
    return resp["result"]


def ok(msg):   print(f"  \033[32m[OK]\033[0m   {msg}")
def info(msg): print(f"  \033[34m[INFO]\033[0m {msg}")
def warn(msg): print(f"  \033[33m[WARN]\033[0m {msg}")
def fail(msg): print(f"  \033[31m[FAIL]\033[0m {msg}"); sys.exit(1)


# ── Main ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print(" Zabbix AI Anomaly Detection — Setup")
    print("=" * 60)

    password = ZABBIX_PASS or getpass("Enter Zabbix password for Admin: ")

    # 1. Login
    info("Logging into Zabbix API...")
    token = zapi("user.login", {"username": ZABBIX_USER, "password": password})
    if not token:
        fail("Login failed. Check ZABBIX_USER and provided ZABBIX_PASS.")
    ok(f"Logged in (token: {token[:16]}...)")

    # 2. Get host group: "Linux servers" or create "AI Monitoring"
    info("Resolving host groups...")
    groups = zapi("hostgroup.get", {"output": ["groupid", "name"], "filter": {"name": ["Linux servers"]}}, token)
    if groups:
        group_id = groups[0]["groupid"]
        ok(f"Using host group 'Linux servers' (id={group_id})")
    else:
        # Create a group
        created = zapi("hostgroup.create", {"name": "Linux servers"}, token)
        if not created:
            fail("Could not create host group 'Linux servers'")
        group_id = created["groupids"][0]
        ok(f"Created host group 'Linux servers' (id={group_id})")

    # 3. Get template
    info(f"Looking for template: '{LINUX_TEMPLATE}'...")
    templates = zapi("template.get", {
        "output": ["templateid", "host"],
        "filter": {"host": [LINUX_TEMPLATE]}
    }, token)

    template_id = None
    if templates:
        template_id = templates[0]["templateid"]
        ok(f"Found template (id={template_id})")
    else:
        warn(f"Template '{LINUX_TEMPLATE}' not found. The 14 agent items won't be auto-provisioned.")
        warn("You can import it in: Zabbix UI → Configuration → Templates → Import")

    # 4. Check if host already exists
    info(f"Checking if host '{TARGET_HOST}' exists...")
    existing = zapi("host.get", {
        "output": ["hostid", "host"],
        "filter": {"host": [TARGET_HOST]}
    }, token)

    if existing:
        host_id = existing[0]["hostid"]
        ok(f"Host '{TARGET_HOST}' already exists (id={host_id})")
    else:
        # Create the host
        info(f"Creating host '{TARGET_HOST}'...")
        host_params = {
            "host": TARGET_HOST,
            "name": TARGET_HOST,
            "interfaces": [{
                "type": 1,          # Agent type
                "main": 1,
                "useip": 1,
                "ip": AGENT_IP,
                "dns": "",
                "port": "10050"
            }],
            "groups": [{"groupid": group_id}],
        }
        if template_id:
            host_params["templates"] = [{"templateid": template_id}]

        created = zapi("host.create", host_params, token)
        if not created:
            fail(f"Failed to create host '{TARGET_HOST}'")
        host_id = created["hostids"][0]
        ok(f"Host '{TARGET_HOST}' created (id={host_id})")

    # 5. Define the 4 trapper items to create
    trapper_items = [
        {
            "name": "AI Anomaly Score",
            "key_": "ai.anomaly.score",
            "value_type": 0,      # Numeric float
            "type": 2,            # Zabbix trapper
            "description": "LSTM reconstruction error score (higher = more anomalous)",
            "tags": [{"tag": "AI"}, {"tag": "Anomaly Detection"}],
        },
        {
            "name": "AI Anomaly Severity",
            "key_": "ai.anomaly.severity",
            "value_type": 1,      # Character string
            "type": 2,
            "description": "Severity label: Normal, Warning, High, or Disaster",
            "tags": [{"tag": "AI"}, {"tag": "Anomaly Detection"}],
        },
        {
            "name": "AI Anomaly Severity Code",
            "key_": "ai.anomaly.severity_code",
            "value_type": 3,      # Numeric unsigned
            "type": 2,
            "description": "Numeric severity: 0=Normal, 2=Warning, 4=High, 5=Disaster",
            "tags": [{"tag": "AI"}, {"tag": "Anomaly Detection"}],
        },
        {
            "name": "AI Anomaly Details",
            "key_": "ai.anomaly.details",
            "value_type": 4,      # Text
            "type": 2,
            "description": "JSON payload with score, severity, action, source, timestamp",
            "tags": [{"tag": "AI"}, {"tag": "Anomaly Detection"}],
        },
    ]

    # 6. Get existing items on this host to avoid duplicates
    info("Fetching existing items on host...")
    existing_items = zapi("item.get", {
        "output": ["itemid", "key_"],
        "hostids": host_id
    }, token) or []
    existing_keys = {i["key_"]: i["itemid"] for i in existing_items}

    item_ids = {}
    print()
    info("Creating/verifying trapper items...")
    for item in trapper_items:
        key = item["key_"]
        if key in existing_keys:
            warn(f"Item '{key}' already exists (id={existing_keys[key]}). Skipping.")
            item_ids[key] = existing_keys[key]
            continue

        item["hostid"] = host_id
        result = zapi("item.create", item, token)
        if result:
            item_ids[key] = result["itemids"][0]
            ok(f"Created item '{item['name']}' → key: {key}")
        else:
            warn(f"Failed to create item '{key}'")

    # 7. Create triggers
    triggers = [
        {
            "description": "AI: Anomaly detected (Warning)",
            "expression": f"last(/{TARGET_HOST}/ai.anomaly.severity_code)=2",
            "priority": 2,   # Warning
            "comments": "AI model detected a Warning-level anomaly. Monitor closely.",
        },
        {
            "description": "AI: Anomaly detected (High)",
            "expression": f"last(/{TARGET_HOST}/ai.anomaly.severity_code)=4",
            "priority": 3,   # High (Zabbix: 3=High, 4=Disaster)
            "comments": "AI model detected a High-level anomaly. Immediate investigation required.",
        },
        {
            "description": "AI: Anomaly detected (Disaster)",
            "expression": f"last(/{TARGET_HOST}/ai.anomaly.severity_code)=5",
            "priority": 5,   # Disaster
            "comments": "AI model detected a Disaster-level anomaly. Critical — escalate immediately.",
        },
    ]

    # Get existing triggers on this host
    existing_triggers = zapi("trigger.get", {
        "output": ["triggerid", "description"],
        "hostids": host_id
    }, token) or []
    existing_trigger_descs = {t["description"] for t in existing_triggers}

    print()
    info("Creating/verifying triggers...")
    for trig in triggers:
        if trig["description"] in existing_trigger_descs:
            warn(f"Trigger '{trig['description']}' already exists. Skipping.")
            continue
        result = zapi("trigger.create", trig, token)
        if result:
            ok(f"Created trigger: '{trig['description']}'")
        else:
            warn(f"Failed to create trigger: '{trig['description']}'")

    # 8. Summary
    print()
    print("=" * 60)
    print(" SETUP COMPLETE")
    print("=" * 60)
    print(f"  Host:          {TARGET_HOST}")
    print(f"  Host ID:       {host_id}")
    print(f"  Trapper items: {len(item_ids)} configured")
    print()
    print("  Items created:")
    print("    ai.anomaly.score          → Numeric (float)")
    print("    ai.anomaly.severity       → Character")
    print("    ai.anomaly.severity_code  → Numeric (unsigned)")
    print("    ai.anomaly.details        → Text")
    print()
    print("  Triggers created:")
    print("    severity_code=2 → Warning")
    print("    severity_code=4 → High")
    print("    severity_code=5 → Disaster")
    print()
    print("  Zabbix Frontend: http://localhost/zabbix")
    print("  Username: Admin")
    print()
    if not template_id:
        print("  NOTE: Import 'Linux by Zabbix agent' template manually to")
        print("  enable the 14 standard monitoring items for Ubuntu-quannh.")
    print("=" * 60)

    # 9. Logout
    zapi("user.logout", {}, token)


if __name__ == "__main__":
    main()
