#!/usr/bin/env bash
# =============================================================================
# Zabbix 7.0 Setup & Fix Script for Ubuntu 24.04
# Run with: sudo bash setup_zabbix.sh
# =============================================================================
set -e

ZABBIX_DB_NAME="zabbix"
ZABBIX_DB_USER="zabbix"
ZABBIX_DB_PASS="zabbix"
ZABBIX_WEB_PASS="zabbix"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
info() { echo -e "${BLUE}[INFO]${NC} $*"; }
fail() { echo -e "${RED}[FAIL]${NC} $*"; exit 1; }

if [[ $EUID -ne 0 ]]; then
  fail "This script must be run as root: sudo bash $0"
fi

echo "============================================================"
echo " Zabbix 7.0 Setup & Fix — $(date)"
echo "============================================================"

# ── 1. Service pre-checks ─────────────────────────────────────────
info "Checking required services..."
systemctl is-active --quiet mysql || fail "MySQL is not running. Start it first: sudo systemctl start mysql"
ok "MySQL is running"
systemctl is-active --quiet apache2 || { warn "Apache not running, starting..."; systemctl start apache2; }
ok "Apache is running"

# ── 2. Show current Zabbix server log tail ────────────────────────
info "Last 20 lines of zabbix_server.log:"
echo "------------------------------------------------------------"
tail -20 /var/log/zabbix/zabbix_server.log 2>/dev/null || echo "(log empty or not found)"
echo "------------------------------------------------------------"

# ── 3. Read current DB password from config ───────────────────────
info "Reading DB credentials from zabbix_server.conf..."
CONF_DB_PASS=$(grep -m1 "^DBPassword" /etc/zabbix/zabbix_server.conf | awk -F'=' '{print $2}' | tr -d ' \t\r\n')
CONF_DB_USER=$(grep -m1 "^DBUser[^a-zA-Z]" /etc/zabbix/zabbix_server.conf | awk -F'=' '{print $2}' | tr -d ' \t\r\n')
CONF_DB_NAME=$(grep -m1 "^DBName[^a-zA-Z]" /etc/zabbix/zabbix_server.conf | awk -F'=' '{print $2}' | tr -d ' \t\r\n')
CONF_DB_HOST=$(grep -m1 "^DBHost[^a-zA-Z]" /etc/zabbix/zabbix_server.conf | awk -F'=' '{print $2}' | tr -d ' \t\r\n')

CONF_DB_USER="${CONF_DB_USER:-zabbix}"
CONF_DB_NAME="${CONF_DB_NAME:-zabbix}"
CONF_DB_HOST="${CONF_DB_HOST:-localhost}"

info "  DBUser: ${CONF_DB_USER}"
info "  DBName: ${CONF_DB_NAME}"
info "  DBHost: ${CONF_DB_HOST}"
info "  DBPassword: ${CONF_DB_PASS:-(not set in config)}"

# ── 4. MySQL root access ──────────────────────────────────────────
info "Testing MySQL root access..."
if mysql -u root -e "SELECT 1;" &>/dev/null; then
  MYSQL_CMD="mysql -u root"
  ok "MySQL root access via socket auth"
elif mysql -u root -proot -e "SELECT 1;" &>/dev/null 2>&1; then
  MYSQL_CMD="mysql -u root -proot"
  ok "MySQL root access with password 'root'"
else
  warn "Cannot access MySQL as root. Attempting to reset root auth..."
  # Try auth_socket workaround
  mysql -u root <<'MYSQL_RESET'
ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY 'root';
FLUSH PRIVILEGES;
MYSQL_RESET
  MYSQL_CMD="mysql -u root -proot"
fi

# ── 5. Check / Create Zabbix database ────────────────────────────
info "Checking Zabbix database..."
DB_EXISTS=$($MYSQL_CMD -sN -e "SELECT SCHEMA_NAME FROM information_schema.SCHEMATA WHERE SCHEMA_NAME='${CONF_DB_NAME}';" 2>/dev/null)

if [[ -z "$DB_EXISTS" ]]; then
  warn "Database '${CONF_DB_NAME}' not found. Creating..."
  $MYSQL_CMD -e "
    CREATE DATABASE ${CONF_DB_NAME} CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
  "
  ok "Database '${CONF_DB_NAME}' created"
else
  ok "Database '${CONF_DB_NAME}' exists"
fi

# ── 6. Check / Create Zabbix MySQL user ──────────────────────────
info "Checking Zabbix MySQL user..."
USER_EXISTS=$($MYSQL_CMD -sN -e "SELECT User FROM mysql.user WHERE User='${CONF_DB_USER}' AND Host='localhost';" 2>/dev/null)

USE_PASS="${CONF_DB_PASS:-${ZABBIX_DB_PASS}}"

if [[ -z "$USER_EXISTS" ]]; then
  warn "User '${CONF_DB_USER}'@'localhost' not found. Creating..."
  $MYSQL_CMD -e "
    CREATE USER '${CONF_DB_USER}'@'localhost' IDENTIFIED BY '${USE_PASS}';
    GRANT ALL PRIVILEGES ON ${CONF_DB_NAME}.* TO '${CONF_DB_USER}'@'localhost';
    FLUSH PRIVILEGES;
  "
  ok "User '${CONF_DB_USER}'@'localhost' created with password '${USE_PASS}'"
else
  ok "User '${CONF_DB_USER}'@'localhost' exists"
  info "Updating password and grants..."
  $MYSQL_CMD -e "
    ALTER USER '${CONF_DB_USER}'@'localhost' IDENTIFIED BY '${USE_PASS}';
    GRANT ALL PRIVILEGES ON ${CONF_DB_NAME}.* TO '${CONF_DB_USER}'@'localhost';
    FLUSH PRIVILEGES;
  "
fi

# ── 7. Check / Import Zabbix schema ──────────────────────────────
info "Checking if Zabbix schema is initialized..."
TABLE_COUNT=$($MYSQL_CMD -sN -e "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='${CONF_DB_NAME}';" 2>/dev/null)

if [[ "$TABLE_COUNT" -lt 10 ]]; then
  warn "Schema not initialized (only ${TABLE_COUNT} tables). Importing..."
  SQL_SCRIPT="/usr/share/zabbix-sql-scripts/mysql/server.sql.gz"
  if [[ -f "$SQL_SCRIPT" ]]; then
    zcat "$SQL_SCRIPT" | mysql --default-character-set=utf8mb4 \
      -u"${CONF_DB_USER}" -p"${USE_PASS}" "${CONF_DB_NAME}"
    ok "Schema imported successfully"
  else
    fail "Schema file not found at: $SQL_SCRIPT"
  fi
else
  ok "Schema already initialized (${TABLE_COUNT} tables found)"
fi

# ── 8. Ensure DBPassword is set in config ─────────────────────────
if [[ -z "$CONF_DB_PASS" ]]; then
  warn "DBPassword not set in config. Adding it..."
  sed -i "s/^# DBPassword=/DBPassword=${USE_PASS}/" /etc/zabbix/zabbix_server.conf 2>/dev/null || true
  # If still not set, append it
  if ! grep -q "^DBPassword=" /etc/zabbix/zabbix_server.conf; then
    echo "DBPassword=${USE_PASS}" >> /etc/zabbix/zabbix_server.conf
  fi
  ok "DBPassword set to '${USE_PASS}'"
elif [[ "$CONF_DB_PASS" != "$USE_PASS" ]]; then
  warn "DBPassword in config ('${CONF_DB_PASS}') differs. Updating MySQL user to match..."
  $MYSQL_CMD -e "
    ALTER USER '${CONF_DB_USER}'@'localhost' IDENTIFIED BY '${CONF_DB_PASS}';
    FLUSH PRIVILEGES;
  "
  USE_PASS="$CONF_DB_PASS"
  ok "MySQL user password updated to match config"
fi

# ── 9. Fix PID file / socket remnants ────────────────────────────
info "Cleaning up stale PID/socket files..."
rm -f /run/zabbix/zabbix_server.pid 2>/dev/null || true
rm -f /run/zabbix/zabbix_server_rtc.sock 2>/dev/null || true
ok "Cleanup done"

# ── 10. Fix log file ownership ────────────────────────────────────
info "Fixing log directory ownership..."
chown -R zabbix:zabbix /var/log/zabbix/
ok "Log directory ownership fixed"

# ── 11. (Re)start Zabbix server ──────────────────────────────────
info "Restarting Zabbix server..."
systemctl stop zabbix-server 2>/dev/null || true
sleep 2
systemctl start zabbix-server
sleep 5

# Check if it started
if systemctl is-active --quiet zabbix-server; then
  ok "Zabbix server is running!"
else
  warn "Zabbix server still not running. Last 30 log lines:"
  echo "------------------------------------------------------------"
  tail -30 /var/log/zabbix/zabbix_server.log
  echo "------------------------------------------------------------"
  fail "Zabbix server failed to start. Check log above."
fi

# ── 12. Ensure all services enabled + running ─────────────────────
info "Ensuring all services are enabled and running..."
systemctl enable zabbix-server zabbix-agent apache2 mysql 2>/dev/null
systemctl start zabbix-agent 2>/dev/null || true
ok "All services configured"

# ── 13. Print status summary ─────────────────────────────────────
echo ""
echo "============================================================"
echo " SERVICE STATUS SUMMARY"
echo "============================================================"
for svc in zabbix-server zabbix-agent apache2 mysql; do
  STATUS=$(systemctl is-active "$svc" 2>/dev/null)
  if [[ "$STATUS" == "active" ]]; then
    echo -e "  ${GREEN}✓${NC} $svc: running"
  else
    echo -e "  ${RED}✗${NC} $svc: $STATUS"
  fi
done

IP=$(hostname -I | awk '{print $1}')
echo ""
echo "============================================================"
echo " NETWORK / PORT STATUS"
echo "============================================================"
ss -tlnp | grep -E "10050|10051|80|3306" | awk '{print "  Listening: "$4}' | sort -u

echo ""
echo "============================================================"
echo " ZABBIX FRONTEND"
echo "============================================================"
echo "  URL:      http://${IP}/zabbix"
echo "  Username: Admin"
echo "  Password: zabbix (default — change after first login)"
echo ""
echo "  Trapper/Sender target: ${IP}:10051"
echo ""
echo " Update your .env with:"
echo "  ZABBIX_SERVER_URL=http://${IP}"
echo "  ZABBIX_SENDER_IP=${IP}"
echo "============================================================"
echo " Setup complete! $(date)"
echo "============================================================"
