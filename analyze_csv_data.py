"""Analyze raw data trends row by row to verify prediction correctness."""
import pandas as pd

df = pd.read_csv('tests/sample_data/zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv')
df['ts'] = pd.to_datetime(df['ts'])
cols = list(df.columns)
net_in_col = [c for c in cols if 'net.if.in' in c][0]
net_out_col = [c for c in cols if 'net.if.out' in c][0]

print("=" * 150)
print("  DATA ANALYSIS: zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv")
print("=" * 150)
print(f"{'Row':>3} | {'Time':>5} | {'CPU_usr':>7} | {'CPU_sys':>7} | {'IOwait':>6} | {'Idle':>6} | {'MemAvail':>8} | {'SwapFree%':>9} | {'Disk%':>6} | {'DskR/s':>8} | {'DskW/s':>8} | {'NetIn_MB':>9} | {'NetOut_KB':>9}")
print("-" * 150)

for i, r in df.iterrows():
    mem_avail = r['vm.memory.size[available]'] / 1e9
    swap_free_pct = r['system.swap.size[,free]'] / r['system.swap.size[,total]'] * 100
    net_in_mb = r[net_in_col] / 1e6
    net_out_kb = r[net_out_col] / 1e3
    disk_pct = r['vfs.fs.size[/,pused]']
    disk_r = r['vfs.dev.read.rate[sda]']
    disk_w = r['vfs.dev.write.rate[sda]']
    cpu_u = r['system.cpu.util[,user]']
    cpu_s = r['system.cpu.util[,system]']
    cpu_io = r['system.cpu.util[,iowait]']
    cpu_idle = r['system.cpu.util[,idle]']

    # Flag suspicious rows
    flags = []
    if net_in_mb > 10:
        flags.append(f"NET_IN={net_in_mb:.0f}MB!")
    if cpu_idle < 5:
        flags.append("CPU_SATURATED!")
    if disk_pct > 55:
        flags.append(f"DISK_FILL={disk_pct:.0f}%!")
    if cpu_io > 5:
        flags.append(f"IO_WAIT={cpu_io:.0f}%!")
    if disk_r > 50 or disk_w > 50:
        flags.append(f"DISK_IO_SPIKE!")

    flag_str = " | " + ", ".join(flags) if flags else ""
    print(f"{i+1:>3} | {r['ts'].strftime('%H:%M')} | {cpu_u:>6.1f}% | {cpu_s:>6.1f}% | {cpu_io:>5.1f}% | {cpu_idle:>5.1f}% | {mem_avail:>6.2f}GB | {swap_free_pct:>8.1f}% | {disk_pct:>5.1f}% | {disk_r:>8.1f} | {disk_w:>8.1f} | {net_in_mb:>9.1f} | {net_out_kb:>9.1f}{flag_str}")

# Summary
print("\n" + "=" * 150)
print("  KEY OBSERVATIONS")
print("=" * 150)
net_in_vals = df[net_in_col].values / 1e6
disk_vals = df['vfs.fs.size[/,pused]'].values
disk_used_bytes = df['vfs.fs.size[/,used]'].values

print(f"\n  Network inbound total:  {net_in_vals.sum():.0f} MB over 16 minutes")
print(f"  Network inbound peak:   {net_in_vals.max():.0f} MB (row {net_in_vals.argmax()+1})")
print(f"  Disk usage growth:      {disk_vals[0]:.1f}% → {disk_vals[-1]:.1f}% (+{disk_vals[-1]-disk_vals[0]:.1f}%)")
print(f"  Disk bytes growth:      {disk_used_bytes[0]/1e9:.1f}GB → {disk_used_bytes[-1]/1e9:.1f}GB (+{(disk_used_bytes[-1]-disk_used_bytes[0])/1e9:.1f}GB)")
print(f"  CPU idle < 5%:          {sum(1 for x in df['system.cpu.util[,idle]'] if x < 5)} / 16 rows")
print(f"  IO wait > 5%:           {sum(1 for x in df['system.cpu.util[,iowait]'] if x > 5)} / 16 rows")

# What does this look like?
print("\n" + "=" * 150)
print("  PREDICTION vs REALITY COMPARISON")
print("=" * 150)
print("""
  Model prediction:  ddos_flood (99.9% confidence)
  
  DDoS flood signature:         This data shows:
  ──────────────────────        ──────────────────────
  ✓ Massive net inbound         ✓ YES — 173MB peak, 470MB total
  ✓ High CPU system             ✓ YES — 52% system (kernel processing)
  ✓ Near-zero idle              ✓ YES — 0.7% idle at peak
  ✗ Disk stays FLAT             ✗ NO  — disk GROWS 48%→68% (+11GB!)
  ✗ Low iowait                  ✗ NO  — iowait spikes to 19%!
  ✗ Disk I/O stays LOW          ✗ NO  — 143 reads/s, 124 writes/s
  ✗ Outbound stays LOW          ~ MIXED — outbound is low-moderate
  
  Data exfiltration signature:  This data shows:
  ──────────────────────        ──────────────────────
  ✗ High net OUTBOUND           ✗ NO  — outbound is low (max 246KB)
  
  Ransomware signature:         This data shows:
  ──────────────────────        ──────────────────────
  ✓ High disk I/O               ✓ YES — 143R/s + 124W/s
  ✓ High CPU                    ✓ YES — encryption uses CPU
  ✗ Disk encrypts (no growth)   ✗ NO  — disk is GROWING not churning
  
  What this ACTUALLY looks like:
  ──────────────────────────────────────────────────────────
  → Large download + extraction (apt upgrade / git clone / dataset download)
  → Network data arrives → written to disk → disk fills up
  → Phase 1 (21:09-21:13): CPU-heavy processing + intermittent downloads
  → Phase 2 (21:14-21:20): Mixed activity, memory oscillation  
  → Phase 3 (21:21-21:24): Massive I/O storm — bulk write to disk
""")
