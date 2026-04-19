# Zabbix Server Installation Guide for ZabbixAIOps Middleware

This guide walks you through installing and configuring a **Zabbix 7.x** server on an Ubuntu machine so that the ZabbixAIOps middleware can:

1. **Read** real-time monitoring metrics via the Zabbix JSON-RPC API (`history.get`)
2. **Push** AI anomaly detection results back via `zabbix_sender` (trapper items)
3. **Create** dashboards, triggers, and trapper items via the API

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Install Zabbix 7.0 LTS Server](#2-install-zabbix-70-lts-server)
3. [Install and Configure the Database (MySQL)](#3-install-and-configure-the-database-mysql)
4. [Configure Zabbix Server](#4-configure-zabbix-server)
5. [Install Zabbix Web Frontend (Apache)](#5-install-zabbix-web-frontend-apache)
6. [Start Services](#6-start-services)
7. [Complete Web Frontend Setup](#7-complete-web-frontend-setup)
8. [Install Zabbix Agent 2 on the Monitored Host](#8-install-zabbix-agent-2-on-the-monitored-host)
9. [Configure the Monitored Host in Zabbix](#9-configure-the-monitored-host-in-zabbix)
10. [Verify Required Monitoring Items](#10-verify-required-monitoring-items)
11. [Install zabbix_sender on the Middleware Machine](#11-install-zabbix_sender-on-the-middleware-machine)
12. [Run the Middleware Setup Scripts](#12-run-the-middleware-setup-scripts)
13. [Configure the .env File](#13-configure-the-env-file)
14. [Verify the Full Pipeline](#14-verify-the-full-pipeline)
15. [Troubleshooting](#15-troubleshooting)
16. [Network Diagram](#16-network-diagram)

---

## 1. Prerequisites

| Component              | Requirement                                         |
|------------------------|-----------------------------------------------------|
| **Zabbix Server OS**   | Ubuntu 22.04 LTS or 24.04 LTS (64-bit)             |
| **RAM**                | Minimum 2 GB (4 GB recommended)                     |
| **Disk**               | Minimum 10 GB free                                  |
| **Network**            | Static IP, reachable from the middleware machine     |
| **Ports (inbound)**    | 80/443 (web UI), 10051 (trapper), 10050 (agent)     |
| **Zabbix Version**     | **7.0 LTS** (uses `username` param in `user.login`) |

> **Important:** The middleware uses the Zabbix 7.x API authentication format (`username`/`password` instead of deprecated `user`/`password`). Zabbix 7.0 LTS is the recommended version.

---

## 2. Install Zabbix 7.0 LTS Server

```bash
# Install the Zabbix repository
wget https://repo.zabbix.com/zabbix/7.0/ubuntu/pool/main/z/zabbix-release/zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo dpkg -i zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo apt update

# Install Zabbix server, frontend, and agent
sudo apt install -y zabbix-server-mysql zabbix-frontend-php zabbix-apache-conf zabbix-sql-scripts zabbix-agent2
```

---

## 3. Install and Configure the Database (MySQL)

```bash
# Install MySQL (if not already installed)
sudo apt install -y mysql-server

# Secure the installation
sudo mysql_secure_installation

# Create the Zabbix database and user
sudo mysql -uroot -p <<'EOF'
CREATE DATABASE zabbix CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
CREATE USER 'zabbix'@'localhost' IDENTIFIED BY 'YourStrongPassword123!';
GRANT ALL PRIVILEGES ON zabbix.* TO 'zabbix'@'localhost';
SET GLOBAL log_bin_trust_function_creators = 1;
FLUSH PRIVILEGES;
EOF

# Import the initial Zabbix schema and data
zcat /usr/share/zabbix-sql-scripts/mysql/server.sql.gz | mysql --default-character-set=utf8mb4 -uzabbix -p'YourStrongPassword123!' zabbix

# Disable log_bin_trust_function_creators after import
sudo mysql -uroot -p -e "SET GLOBAL log_bin_trust_function_creators = 0;"
```

> **Alternative: PostgreSQL** — If you prefer PostgreSQL, install `zabbix-server-pgsql` instead and use the corresponding SQL scripts. The middleware doesn't directly access the database, so either works.

---

## 4. Configure Zabbix Server

Edit the Zabbix server config:

```bash
sudo nano /etc/zabbix/zabbix_server.conf
```

Set these key parameters:

```ini
DBPassword=YourStrongPassword123!

# Trapper settings (the middleware sends data via port 10051)
StartTrappers=5

# Optional: increase for better performance
StartPollers=10
CacheSize=128M
HistoryCacheSize=64M
```

---

## 5. Install Zabbix Web Frontend (Apache)

The frontend was installed in Step 2. Configure the PHP timezone:

```bash
sudo nano /etc/zabbix/apache.conf
```

Uncomment and set:

```apache
php_value date.timezone Asia/Ho_Chi_Minh
```

*(Replace with your timezone, e.g. `America/New_York`, `Europe/London`, etc.)*

---

## 6. Start Services

```bash
# Enable and start all services
sudo systemctl restart zabbix-server zabbix-agent2 apache2
sudo systemctl enable zabbix-server zabbix-agent2 apache2

# Verify services are running
sudo systemctl status zabbix-server
sudo systemctl status zabbix-agent2
```

Verify the trapper port is listening:

```bash
ss -tlnp | grep 10051
# Expected: LISTEN 0 128 *:10051 *:*
```

---

## 7. Complete Web Frontend Setup

1. Open `http://<ZABBIX_SERVER_IP>/zabbix` in your browser
2. Follow the setup wizard:
   - **Database type:** MySQL
   - **Database host:** localhost
   - **Database name:** zabbix
   - **Database user:** zabbix
   - **Database password:** YourStrongPassword123!
   - **Zabbix server name:** (give it a display name)
3. Default login: **Admin** / **zabbix**

> **Security:** Change the default Admin password after first login. Update the `.env` file accordingly.

---

## 8. Install Zabbix Agent 2 on the Monitored Host

The middleware monitors a host named **`Ubuntu-quannh`** (configurable via `ZABBIX_HOSTNAME`). Install the agent on that machine:

```bash
# On the MONITORED host (e.g. Ubuntu-quannh)
wget https://repo.zabbix.com/zabbix/7.0/ubuntu/pool/main/z/zabbix-release/zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo dpkg -i zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo apt update
sudo apt install -y zabbix-agent2
```

Configure the agent:

```bash
sudo nano /etc/zabbix/zabbix_agent2.conf
```

```ini
Server=<ZABBIX_SERVER_IP>
ServerActive=<ZABBIX_SERVER_IP>
Hostname=Ubuntu-quannh
```

> **Critical:** The `Hostname` value **must exactly match** the `ZABBIX_HOSTNAME` in your `.env` file. This is the identity used for both API queries and `zabbix_sender`.

Start the agent:

```bash
sudo systemctl restart zabbix-agent2
sudo systemctl enable zabbix-agent2
```

---

## 9. Configure the Monitored Host in Zabbix

### 9a. Add the Host

1. Go to **Data collection → Hosts → Create host**
2. Set:
   - **Host name:** `Ubuntu-quannh` (must match `ZABBIX_HOSTNAME`)
   - **Groups:** `Linux servers`
   - **Interfaces:** Add an **Agent** interface with the monitored host's IP, port `10050`

### 9b. Link the Linux Template

1. On the same host configuration page, go to the **Templates** tab
2. Link: **`Linux by Zabbix agent`** (or `Linux by Zabbix agent active` for active checks)
3. Click **Update**

This template provides all 14 monitoring item keys that the middleware requires (listed in the next section).

---

## 10. Verify Required Monitoring Items

The middleware fetches these **14 item keys** from the Zabbix API. All must be active and collecting data:

| # | Item Key | Description | Template |
|---|----------|-------------|----------|
| 1 | `system.cpu.util[,user]` | CPU user time % | Linux by Zabbix agent |
| 2 | `system.cpu.util[,system]` | CPU system time % | Linux by Zabbix agent |
| 3 | `system.cpu.util[,iowait]` | CPU I/O wait % | Linux by Zabbix agent |
| 4 | `system.cpu.util[,idle]` | CPU idle % | Linux by Zabbix agent |
| 5 | `vm.memory.size[available]` | Available memory (bytes) | Linux by Zabbix agent |
| 6 | `vm.memory.size[total]` | Total memory (bytes) | Linux by Zabbix agent |
| 7 | `system.swap.size[,free]` | Free swap (bytes) | Linux by Zabbix agent |
| 8 | `system.swap.size[,total]` | Total swap (bytes) | Linux by Zabbix agent |
| 9 | `vfs.fs.size[/,pused]` | Root FS used % | Linux by Zabbix agent |
| 10 | `vfs.fs.size[/,used]` | Root FS used (bytes) | Linux by Zabbix agent |
| 11 | `vfs.dev.read.rate[sda]` | Disk read rate (ops/s) | **Manual / custom** |
| 12 | `vfs.dev.write.rate[sda]` | Disk write rate (ops/s) | **Manual / custom** |
| 13 | `net.if.in["ens33"]` | Network inbound (bytes/s) | **Check interface name** |
| 14 | `net.if.out["ens33"]` | Network outbound (bytes/s) | **Check interface name** |

### Items Requiring Manual Attention

**Disk I/O items (`sda`):**
The device name `sda` may differ on your system (e.g., `vda`, `nvme0n1`). Check with:

```bash
lsblk
# or
ls /dev/sd* /dev/vd* /dev/nvme* 2>/dev/null
```

If your disk is not `sda`, you need to either:
- Create custom items with the correct device name, **or**
- Update the `ZABBIX_MONITOR_ITEM_KEYS` list in `Users/tonydinh/src/utils/zabbix_api.py`

To create the disk items manually in Zabbix:
1. Go to **Data collection → Hosts → (your host) → Items → Create item**
2. Create two items:

   | Field | Value (read) | Value (write) |
   |-------|-------------|---------------|
   | Name | Disk read rate | Disk write rate |
   | Type | Zabbix agent | Zabbix agent |
   | Key | `vfs.dev.read.rate[sda]` | `vfs.dev.write.rate[sda]` |
   | Type of info | Numeric (float) | Numeric (float) |
   | Units | ops | ops |
   | Update interval | 60s | 60s |

**Network interface items (`ens33`):**
The interface name `ens33` may differ. Check with:

```bash
ip link show
# Common names: ens33, eth0, ens160, enp0s3
```

The `Linux by Zabbix agent` template uses **network interface discovery**, which auto-creates items like `net.if.in["ens33"]`. Verify the discovered interface name matches. If it differs, update `ZABBIX_MONITOR_ITEM_KEYS` accordingly.

### Verify Items Are Collecting Data

In the Zabbix web UI:
1. Go to **Monitoring → Latest data**
2. Filter by host = `Ubuntu-quannh`
3. Confirm all 14 keys show recent values

Or use the API test script:

```bash
cd /path/to/ZabbixOpsML
python tests/test_zabbix_api.py
```

---

## 11. Install zabbix_sender on the Middleware Machine

The middleware uses the `zabbix_sender` command-line tool to push AI results back to Zabbix trapper items.

### On Ubuntu/Debian (middleware machine):

```bash
wget https://repo.zabbix.com/zabbix/7.0/ubuntu/pool/main/z/zabbix-release/zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo dpkg -i zabbix-release_latest_7.0+ubuntu$(lsb_release -rs)_all.deb
sudo apt update
sudo apt install -y zabbix-sender
```

### On Windows (middleware machine):

1. Download the Zabbix agent MSI/ZIP from https://www.zabbix.com/download_agents
2. Extract and add the folder containing `zabbix_sender.exe` to your `PATH`
3. Verify: `zabbix_sender --version`

### Test connectivity:

```bash
zabbix_sender -z <ZABBIX_SERVER_IP> -p 10051 -s "Ubuntu-quannh" -k ai.anomaly.score -o 0.001
```

---

## 12. Run the Middleware Setup Scripts

After the Zabbix server is running and the host is configured, use the provided scripts to create trapper items, triggers, and the dashboard.

### Create Trapper Items + Triggers + Dashboard (all at once):

```bash
cd /path/to/ZabbixOpsML
python setup_zabbix_dashboard.py --all
```

This creates:

| Component | Details |
|-----------|---------|
| **6 Trapper Items** | `ai.anomaly.score`, `ai.anomaly.severity`, `ai.anomaly.severity_code`, `ai.anomaly.details`, `ai.anomaly.attack_type`, `ai.anomaly.attack_confidence` |
| **3 Triggers** | Disaster (severity_code ≥ 5), High (≥ 4), Warning (≥ 2) |
| **1 Dashboard** | "AIOps — Anomaly Detection" with score graph, severity timeline, attack details |

### Or create components individually:

```bash
python setup_zabbix_dashboard.py --items      # Trapper items only
python setup_zabbix_dashboard.py --triggers    # Triggers only
python setup_zabbix_dashboard.py --dashboard   # Dashboard only
```

### To clean up and recreate:

```bash
python setup_zabbix_dashboard.py --cleanup
python setup_zabbix_dashboard.py --all
```

---

## 13. Configure the .env File

Copy and edit the environment file on the middleware machine:

```bash
cp .env.example .env
nano .env
```

Update these values to match your Zabbix server:

```ini
# ── Zabbix Server Connection ──────────────────────────────────────
ZABBIX_SERVER_URL=http://<ZABBIX_SERVER_IP>/zabbix
ZABBIX_API_USER=Admin
ZABBIX_API_PASSWORD=<your-password>
ZABBIX_HOSTNAME=Ubuntu-quannh

# ── Zabbix Sender (trapper) ──────────────────────────────────────
ZABBIX_SENDER_IP=<ZABBIX_SERVER_IP>
ZABBIX_SENDER_PORT=10051
```

| Variable | What to Set |
|----------|-------------|
| `ZABBIX_SERVER_URL` | Full URL to your Zabbix web frontend (include `/zabbix` if applicable) |
| `ZABBIX_API_USER` | Zabbix user with API access (default: `Admin`) |
| `ZABBIX_API_PASSWORD` | Password for the API user |
| `ZABBIX_HOSTNAME` | Must **exactly match** the host name in Zabbix AND the agent config |
| `ZABBIX_SENDER_IP` | IP of the Zabbix server (where trapper port 10051 listens) |
| `ZABBIX_SENDER_PORT` | Trapper port (default: `10051`) |

---

## 14. Verify the Full Pipeline

### Step 1: Test API connectivity

```bash
python tests/test_zabbix_api.py
```

Expected: connects, finds 14 items, fetches history data.

### Step 2: Test dry-run (no real zabbix_sender)

```bash
python run_middleware.py --interval 10 --max-iter 3
```

This runs 3 iterations using **simulated data** and **dry-run** sender (prints what would be sent).

### Step 3: Test with real Zabbix API + real sender

```bash
python run_middleware.py --live --send --interval 60 --max-iter 5
```

This:
- Fetches real metrics from the Zabbix API
- Runs them through the LSTM autoencoder + XGBoost classifier
- Sends AI results to Zabbix trapper items
- Check: **Monitoring → Latest data** → filter `ai.anomaly.*` items

### Step 4: View the dashboard

Navigate to: `http://<ZABBIX_SERVER_IP>/zabbix` → **Dashboards → AIOps — Anomaly Detection**

---

## 15. Troubleshooting

### API Connection Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `Connection refused` | Zabbix web server not running | `sudo systemctl restart apache2` |
| `401 / Login failed` | Wrong credentials | Check `ZABBIX_API_USER` and `ZABBIX_API_PASSWORD` |
| `Host not found` | Hostname mismatch | Ensure `ZABBIX_HOSTNAME` exactly matches the host in Zabbix UI |
| `No matching items` | Template not linked or items disabled | Link `Linux by Zabbix agent` template, enable items |
| `No history data` | Agent not sending data | Check agent status: `sudo systemctl status zabbix-agent2` |

### zabbix_sender Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `Connection refused on port 10051` | Trapper not running | Check `StartTrappers` in `zabbix_server.conf`, restart server |
| `command not found: zabbix_sender` | Not installed | Install `zabbix-sender` package (see Step 11) |
| `host not found` | Hostname doesn't match | The `-s` hostname must match the Zabbix host exactly |
| `item not found` | Trapper items not created | Run `python setup_zabbix_dashboard.py --items` |

### Firewall Rules

If the middleware machine and Zabbix server are on different networks:

```bash
# On the Zabbix server — allow inbound connections
sudo ufw allow 10051/tcp   # zabbix_sender (trapper)
sudo ufw allow 10050/tcp   # zabbix agent
sudo ufw allow 80/tcp      # web frontend (HTTP)
sudo ufw allow 443/tcp     # web frontend (HTTPS, if configured)
```

### Check Zabbix Server Logs

```bash
sudo tail -f /var/log/zabbix/zabbix_server.log
```

### Check Agent Logs

```bash
sudo tail -f /var/log/zabbix/zabbix_agent2.log
```

---

## 16. Network Diagram

```
┌────────────────────────────────────┐
│   Middleware Machine (Windows/Linux)│
│                                    │
│   ZabbixOpsML/                     │
│   ├── run_middleware.py            │
│   ├── src/middleware/              │
│   │   ├── runner.py  (fetch loop)  │
│   │   ├── predictor.py (AI model)  │
│   │   └── sender.py (push results) │
│   └── .env (configuration)         │
│                                    │
│   Outbound connections:            │
│   → HTTP :80  (Zabbix JSON-RPC API)│
│   → TCP :10051 (zabbix_sender)     │
└──────────────┬─────────────────────┘
               │
               │  Network
               │
┌──────────────▼─────────────────────┐
│   Zabbix Server (Ubuntu)           │
│   IP: e.g. 192.168.8.147          │
│                                    │
│   Services:                        │
│   ├── zabbix-server  (:10051)      │
│   ├── apache2        (:80)         │
│   └── mysql          (:3306 local) │
│                                    │
│   API Endpoints Used:              │
│   ├── user.login                   │
│   ├── apiinfo.version              │
│   ├── host.get                     │
│   ├── item.get / item.create       │
│   ├── history.get                  │
│   ├── trigger.create / trigger.get │
│   └── dashboard.create / .get      │
└──────────────┬─────────────────────┘
               │
               │  Agent connection (:10050)
               │
┌──────────────▼─────────────────────┐
│   Monitored Host (Ubuntu)          │
│   Hostname: Ubuntu-quannh          │
│                                    │
│   zabbix-agent2                    │
│   ├── Collects 14 system metrics   │
│   └── Sends to server every 60s   │
│                                    │
│   (Can be same machine as server)  │
└────────────────────────────────────┘
```

---

## Quick Start Checklist

- [ ] Zabbix 7.0 LTS server installed and running
- [ ] MySQL database created and schema imported
- [ ] Web frontend accessible at `http://<IP>/zabbix`
- [ ] Zabbix Agent 2 installed on monitored host
- [ ] Host `Ubuntu-quannh` created in Zabbix with agent interface
- [ ] `Linux by Zabbix agent` template linked
- [ ] All 14 monitoring items active and collecting data (check Latest data)
- [ ] Disk device name correct (`sda` or adjusted)
- [ ] Network interface name correct (`ens33` or adjusted)
- [ ] `zabbix_sender` installed on the middleware machine
- [ ] Port 10051 reachable from middleware to Zabbix server
- [ ] `.env` file configured with correct IP, credentials, hostname
- [ ] `python setup_zabbix_dashboard.py --all` ran successfully
- [ ] `python tests/test_zabbix_api.py` passes
- [ ] `python run_middleware.py --live --send --interval 60` works
- [ ] Dashboard visible in Zabbix UI
