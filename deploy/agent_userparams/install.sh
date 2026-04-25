#!/bin/bash
# install.sh — one-shot installer for the AI-middleware Zabbix
#              agent UserParameters on a target host.
#
# Run on the TARGET host (e.g. Ubuntu-quannh4) as root:
#     sudo bash install.sh
#
# After this finishes, run setup_apache_log_items.py on the workstation
# to register the 4 items on the Zabbix server, OR (simpler) clone
# the host template that already references apache.sqli.count etc.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

echo "[1/5] Installing scripts to /usr/local/bin/"
install -m 0755 -o root -g root "$HERE/apache_log_count.py" /usr/local/bin/apache_log_count.py
install -m 0755 -o root -g root "$HERE/auth_fail_count.sh"  /usr/local/bin/auth_fail_count.sh

echo "[2/5] Installing UserParameter file"
install -m 0644 -o root -g root \
    "$HERE/zabbix_apache_userparams.conf" \
    /etc/zabbix/zabbix_agentd.d/zabbix_apache_userparams.conf

echo "[3/5] Granting zabbix user read access to log files"
usermod -aG adm zabbix || true   # /var/log/apache2/* and /var/log/auth.log are mode 640 root:adm

echo "[4/5] Verifying scripts work standalone"
echo -n "    apache.sqli.count -> "
sudo -u zabbix /usr/local/bin/apache_log_count.py sqli || echo "FAILED"
echo -n "    apache.4xx.count  -> "
sudo -u zabbix /usr/local/bin/apache_log_count.py 4xx  || echo "FAILED"
echo -n "    apache.5xx.count  -> "
sudo -u zabbix /usr/local/bin/apache_log_count.py 5xx  || echo "FAILED"
echo -n "    apache.req.rate   -> "
sudo -u zabbix /usr/local/bin/apache_log_count.py req_rate || echo "FAILED"
echo -n "    auth.fail.count   -> "
sudo -u zabbix /usr/local/bin/auth_fail_count.sh || echo "FAILED"

echo "[5/5] Restarting zabbix-agent"
if systemctl list-unit-files | grep -q '^zabbix-agent2\.service'; then
    systemctl restart zabbix-agent2
    AGENT="zabbix-agent2"
else
    systemctl restart zabbix-agent
    AGENT="zabbix-agent"
fi
sleep 1
echo
echo "Final agent self-test (must NOT show ZBX_NOTSUPPORTED):"
zabbix_agentd -t apache.sqli.count || true
zabbix_agentd -t apache.4xx.count  || true
zabbix_agentd -t apache.5xx.count  || true
zabbix_agentd -t apache.req.rate   || true
zabbix_agentd -t auth.fail.count   || true

echo
echo "Done. Agent: $AGENT restarted."
echo "Next: on the workstation run:"
echo "    python setup_apache_log_items.py --apply --host <this-hostname-in-zabbix>"
