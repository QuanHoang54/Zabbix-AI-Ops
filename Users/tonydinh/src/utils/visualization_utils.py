def plot_feature_distributions(
    df,
    feature_config=None,
    figsize=(22, 8),
    bins=60,
    show_median=True,
    save_path=None,
    show_plot=True
):
    """
    Plot distribution histograms for Zabbix monitoring features.
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    axes : numpy.ndarray
        Array of axes objects
        
    Example
    -------
    >>> custom_features = {
    ...     'cpu_user_pct': ('CPU User %', 'skyblue'),
    ...     'mem_used_pct': ('Memory Used %', 'steelblue')
    ... }
    >>> fig, axes = plot_feature_distributions(zabbix_df, feature_config=custom_features)
    """
    import matplotlib.pyplot as plt
    
    # Default feature configuration
    if feature_config is None:
        feature_config = {
            'cpu_user_pct':      ('CPU User %',       'skyblue'),
            'cpu_system_pct':    ('CPU System %',     'salmon'),
            'cpu_iowait_pct':    ('CPU IOWait %',     'gold'),
            'mem_used_pct':      ('Memory Used %',    'steelblue'),
            'swap_used_pct':     ('Swap Used %',      'orange'),
            'disk_used_pct':     ('Disk Used %',      'mediumpurple'),
            'disk_read_rate':    ('Disk Read Rate',   'green'),
            'disk_write_rate':   ('Disk Write Rate',  'red'),
            'net_in_bytes':      ('Net In (bytes/s)', 'teal'),
            'net_out_bytes':     ('Net Out (bytes/s)','coral'),
        }
    
    n_features = len(feature_config)
    n_cols = 5
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    fig.suptitle('Feature Distributions — Zabbix Monitoring Data', fontsize=14, fontweight='bold')
    
    axes_flat = axes.flat if n_features > 1 else [axes]
    
    for ax, (col, (label, color)) in zip(axes_flat, feature_config.items()):
        if col not in df.columns:
            ax.axis('off')
            ax.text(0.5, 0.5, f'Column "{col}"\nnot found', 
                   ha='center', va='center', fontsize=10, color='red')
            continue
            
        data = df[col].dropna()
        ax.hist(data, bins=bins, color=color, alpha=0.75, edgecolor='white', linewidth=0.3)
        ax.set_title(label, fontsize=10, fontweight='bold')
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.2)
        
        # Add median line
        if show_median and len(data) > 0:
            median_val = data.median()
            ax.axvline(x=median_val, color='black', linestyle='--', alpha=0.6, linewidth=1)
            ax.text(0.95, 0.95, f'med={median_val:.1f}', transform=ax.transAxes,
                   fontsize=7, ha='right', va='top', 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Hide unused subplots
    for ax in axes_flat[n_features:]:
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved to: {save_path}")
    
    if show_plot:
        plt.show()
    
    return fig, axes
def plot_zabbix_timeseries(
    df,
    timestamp_col='timestamp',
    start_time=None,
    end_time=None,
    figsize=(18, 28),
    title_prefix='Zabbix Real-Time Monitoring',
    save_path=None,
    show_plot=True
):
    """

    
    Examples
    --------
    >>> # Full 7-day view
    >>> fig, axes = plot_zabbix_timeseries(zabbix_df)
    
    >>> # Zoom into a specific day
    >>> fig, axes = plot_zabbix_timeseries(zabbix_df, start_time='2026-01-28', end_time='2026-01-29')
    
    >>> # Zoom into specific hours
    >>> fig, axes = plot_zabbix_timeseries(zabbix_df, start_time='2026-01-28 10:00', end_time='2026-01-28 14:00')
    
    >>> # From a start time to the end
    >>> fig, axes = plot_zabbix_timeseries(zabbix_df, start_time='2026-01-30')
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import pandas as pd
    
    # ── Filter by time range ──
    plot_df = df.copy()
    if start_time is not None:
        plot_df = plot_df[plot_df[timestamp_col] >= pd.to_datetime(start_time)]
    if end_time is not None:
        plot_df = plot_df[plot_df[timestamp_col] <= pd.to_datetime(end_time)]
    
    if len(plot_df) == 0:
        print(f"Error: No data in range [{start_time} → {end_time}], please prompt correctly in different timeline!")
        print(f"   Available range: {df[timestamp_col].min()} → {df[timestamp_col].max()}")
        return None, None
    
    plot_df = plot_df.reset_index(drop=True)
    ts = plot_df[timestamp_col]
    
    # ── Calculate time span for smart formatting ──
    time_span = ts.max() - ts.min()
    total_hours = time_span.total_seconds() / 3600
    n_points = len(plot_df)

    ts_diff = ts.diff().dropna()
    if len(ts_diff) == 0:
        sampling_freq_seconds = 1
    else:
        median_diff = ts_diff.median()
        sampling_freq_seconds = 1 if pd.isna(median_diff) else max(int(round(median_diff.total_seconds())), 1)
    sampling_freq = f"~{sampling_freq_seconds}s intervals"
    
    # Create subplots
    fig, axes = plt.subplots(7, 1, figsize=figsize, sharex=True)
    
    # Build title with metadata
    if total_hours <= 24:
        time_label = f"{ts.min().strftime('%b %d %H:%M')} → {ts.max().strftime('%H:%M, %Y')}"
        range_label = f"{total_hours:.1f} hours"
    else:
        time_label = f"{ts.min().strftime('%b %d')} → {ts.max().strftime('%b %d, %Y')}"
        range_label = f"{total_hours / 24:.1f} days"
    
    fig.suptitle(
        f'{title_prefix} — {range_label} View\n({time_label}, {sampling_freq}, {n_points:,} points)',
        fontsize=16, fontweight='bold', y=1.01
    )
    
    # ── 1. CPU Utilization ──
    ax = axes[0]
    ax.plot(ts, plot_df['cpu_user_pct'],   alpha=0.8, linewidth=1.5, label='User %')
    ax.plot(ts, plot_df['cpu_system_pct'], alpha=0.8, linewidth=1.5, label='System %')
    ax.plot(ts, plot_df['cpu_iowait_pct'], alpha=0.8, linewidth=1.5, label='IOWait %')
    ax.plot(ts, plot_df['cpu_total_pct'],  alpha=0.6, linewidth=2.0, label='Total CPU %', color='black')
    ax.set_ylabel('CPU (%)')
    ax.set_title('CPU Utilization', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    
    # ── 2. Memory Usage ──
    ax = axes[1]
    mem_used_gb = plot_df['mem_used_bytes'] / (1024**3)
    mem_total_gb = plot_df['mem_total_bytes'].iloc[0] / (1024**3)
    ax.fill_between(ts, mem_used_gb, alpha=0.4, color='steelblue', label='Used Memory')
    ax.axhline(y=mem_total_gb, color='red', linestyle='--', alpha=0.7, label=f'Total: {mem_total_gb:.2f} GB')
    ax.set_ylabel('Memory (GB)')
    ax.set_title('Memory Usage', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── 3. Swap Usage ──
    ax = axes[2]
    swap_used_gb = plot_df['swap_used_bytes'] / (1024**3)
    ax.fill_between(ts, swap_used_gb, alpha=0.5, color='orange', label='Swap Used')
    ax.set_ylabel('Swap (GB)')
    ax.set_title('Swap Usage', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── 4. Disk Space Utilization ──
    ax = axes[3]
    ax.plot(ts, plot_df['disk_used_pct'], linewidth=0.7, color='purple')
    ax.set_ylabel('Disk Used (%)')
    ax.set_title('Disk Space Utilization (/)', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # ── 5. Disk I/O Rates ──
    ax = axes[4]
    ax.plot(ts, plot_df['disk_read_rate'],  alpha=0.7, linewidth=0.8, label='Read Rate', color='green')
    ax.plot(ts, plot_df['disk_write_rate'], alpha=0.7, linewidth=0.8, label='Write Rate', color='red')
    ax.set_ylabel('Disk I/O (ops/s)')
    ax.set_title('Disk I/O Rates (sda)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── 6. Network Traffic ──
    ax = axes[5]
    net_in_kb = plot_df['net_in_bytes'] / 1024
    net_out_kb = plot_df['net_out_bytes'] / 1024
    ax.plot(ts, net_in_kb,  alpha=0.7, linewidth=0.8, label='Inbound (KB/s)', color='teal')
    ax.plot(ts, net_out_kb, alpha=0.7, linewidth=0.8, label='Outbound (KB/s)', color='coral')
    ax.set_ylabel('Network (KB/s)')
    ax.set_title('Network Traffic (ens33)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── 7. CPU Idle (Inverse Load Indicator) ──
    ax = axes[6]
    ax.fill_between(ts, plot_df['cpu_idle_pct'], alpha=0.3, color='green', label='Idle %')
    ax.set_ylabel('CPU Idle (%)')
    ax.set_title('CPU Idle % (higher = less load)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    
    # ── Smart x-axis formatting based on time span ──
    for ax in axes:
        if total_hours <= 6:           # ≤6 hours: show every 30 min
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
        elif total_hours <= 24:        # ≤1 day: show every 2 hours
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        elif total_hours <= 72:        # ≤3 days: show every 12 hours
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d %H:%M'))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
        else:                          # >3 days: show each day
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
            ax.xaxis.set_major_locator(mdates.DayLocator())
    
    axes[-1].set_xlabel(f'Time ({ts.dt.year.iloc[0]})')
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved to: {save_path}")
    if show_plot:
        plt.show()
    
    return fig, axes
def plot_correlation_heatmap(
    df,
    columns=None,
    figsize=(12, 9),
    cmap='RdBu_r',
    mask_upper=True,
    save_path=None,
    show_plot=True
):
    """
    Plot correlation heatmap for monitoring features.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing monitoring features
    columns : list, optional
        List of column names to include in correlation matrix.
        If None, uses default Zabbix metrics.
    figsize : tuple, default=(12, 9)
        Figure size (width, height) in inches
    cmap : str, default='RdBu_r'
        Colormap for heatmap
    mask_upper : bool, default=True
        Whether to mask the upper triangle
    save_path : str, optional
        If provided, save the figure to this path
    show_plot : bool, default=True
        Whether to display the plot
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    ax : matplotlib.axes.Axes
        The axes object
    corr_matrix : pandas.DataFrame
        The correlation matrix
        
    Example
    -------
    >>> fig, ax, corr = plot_correlation_heatmap(
    ...     zabbix_df,
    ...     columns=['cpu_user_pct', 'mem_used_pct', 'disk_used_pct']
    ... )
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    
    # Default columns
    if columns is None:
        columns = [
            'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
            'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
            'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes'
        ]
    
    # Filter to available columns
    available_cols = [col for col in columns if col in df.columns]
    
    if len(available_cols) == 0:
        raise ValueError("No specified columns found in DataFrame")
    
    # Calculate correlation matrix
    corr_matrix = df[available_cols].corr()
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create mask for upper triangle if requested
    mask = None
    if mask_upper:
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Plot heatmap
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        annot=True, 
        fmt='.2f', 
        cmap=cmap,
        center=0, 
        vmin=-1, 
        vmax=1, 
        square=True, 
        linewidths=0.5,
        cbar_kws={'label': 'Pearson Correlation'}, 
        ax=ax
    )
    ax.set_title('Feature Correlation Matrix — Zabbix Metrics', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved to: {save_path}")
    
    if show_plot:
        plt.show()
    
    return fig, ax, corr_matrix
def plot_phase_overview(
    df,
    timestamp_col='timestamp',
    start_time=None,
    end_time=None,
    phase_colors=None,
    figsize=(18, 12),
    title='Normal-Behaviour Seed — User Activity Phases (Stale Rows Overridden)',
    show_summary=True,
):
    """
    Visualise phase-labelled activity over a time range with three subplots:
    CPU utilisation, Disk I/O, and a phase step chart.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with Zabbix metrics, 'phase', and 'phase_code' columns
        (as produced by seed_data_update_user_activities).
    timestamp_col : str, default='timestamp'
        Name of the datetime column.
    start_time : str or pd.Timestamp or None
        Start of the time window to plot. If None, uses the earliest timestamp.
    end_time : str or pd.Timestamp or None
        End of the time window to plot. If None, uses the latest timestamp.
    phase_colors : dict or None
        Mapping of phase name → colour string. If None, uses a default palette.
    figsize : tuple, default=(18, 12)
        Figure size.
    title : str
        Super title for the figure.
    show_summary : bool, default=True
        If True, print a short readiness summary after plotting.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : np.ndarray of matplotlib.axes.Axes

    Examples
    --------
    >>> fig, axes = plot_phase_overview(zabbix_df)
    >>> fig, axes = plot_phase_overview(zabbix_df, start_time='2026-01-29', end_time='2026-01-30')
    >>> fig, axes = plot_phase_overview(zabbix_df, phase_colors={'IDLE_BACKGROUND': 'lightgray'})
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    # ── Default phase colour palette ──────────────────────────────────
    if phase_colors is None:
        phase_colors = {
            'IDLE_BACKGROUND':  'gray',
            'USER_LOGIN':       'orange',
            'BROWSING_CODING':  'steelblue',
            'PACKAGE_UPDATE':   'red',
            'FILE_OPERATIONS':  'green',
            'LOGOUT_COOLDOWN':  'purple',
            'BACKUP_RSYNC':     'teal',
            'ZABBIX_CAPTURED':  'gold',
        }

    # ── Filter by time range ──────────────────────────────────────────
    plot_df = df.copy()
    if start_time is not None:
        plot_df = plot_df[plot_df[timestamp_col] >= pd.to_datetime(start_time)]
    if end_time is not None:
        plot_df = plot_df[plot_df[timestamp_col] <= pd.to_datetime(end_time)]

    if len(plot_df) == 0:
        print(f"⚠️  No data in range [{start_time} → {end_time}]")
        print(f"   Available: {df[timestamp_col].min()} → {df[timestamp_col].max()}")
        return None, None

    plot_df = plot_df.reset_index(drop=True)
    ts = plot_df[timestamp_col]

    # ── Create figure ─────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)

    # ── Subplot 1: CPU with phase-coloured background ─────────────────
    ax = axes[0]
    ax.plot(ts, plot_df['cpu_user_pct'],   label='User %',   linewidth=0.8)
    ax.plot(ts, plot_df['cpu_system_pct'], label='System %',  linewidth=0.8)
    ax.plot(ts, plot_df['cpu_total_pct'],  label='Total CPU', linewidth=1.2, color='black', alpha=0.5)
    for phase, color in phase_colors.items():
        mask = plot_df['phase'] == phase
        if mask.any():
            ax.fill_between(ts, 0, 100, where=mask, alpha=0.10, color=color, label=phase)
    ax.set_ylabel('CPU (%)')
    ax.set_title('CPU Utilization with Activity Phase Labels', fontweight='bold')
    ax.legend(loc='upper right', fontsize=6, ncol=3)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # ── Subplot 2: Disk I/O with phase background ─────────────────────
    ax = axes[1]
    ax.plot(ts, plot_df['disk_read_rate'],  label='Read ops/s',  linewidth=0.8, color='green')
    ax.plot(ts, plot_df['disk_write_rate'], label='Write ops/s', linewidth=0.8, color='red')
    for phase, color in phase_colors.items():
        mask = plot_df['phase'] == phase
        if mask.any():
            ax.fill_between(ts, 0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 150,
                            where=mask, alpha=0.10, color=color)
    ax.set_ylabel('Disk I/O (ops/s)')
    ax.set_title('Disk I/O with Activity Phase Labels', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── Subplot 3: Memory usage with phase background ─────────────────────────
    ax = axes[2]
    ax.plot(ts, plot_df['mem_used_pct'], label='Memory Used %', linewidth=1.0, color='blue')
    for phase, color in phase_colors.items():
        mask = plot_df['phase'] == phase
        if mask.any():
            ax.fill_between(ts, 0, 100, where=mask, alpha=0.10, color=color)
    ax.set_ylabel('Memory Used (%)')
    ax.set_title('Memory Usage with Activity Phase Labels', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # ── Subplot 4: Phase code step chart ──────────────────────────────
    ax = axes[3]
    ax.step(ts, plot_df['phase_code'], where='post', linewidth=1.5, color='darkblue')
    # Build y-tick labels from the phase map used during seeding
    phase_labels = [
        'IDLE_BACKGROUND', 'USER_LOGIN', 'BROWSING_CODING',
        'PACKAGE_UPDATE', 'FILE_OPERATIONS', 'LOGOUT_COOLDOWN',
        'BACKUP_RSYNC', 'ZABBIX_CAPTURED', 'HEAVY_COMPUTE', 'LARGE_DOWNLOAD',
    ]
    unique_codes = sorted(plot_df['phase_code'].unique())
    ax.set_yticks(unique_codes)
    ax.set_yticklabels(
        [phase_labels[c] if c < len(phase_labels) else f'PHASE_{c}' for c in unique_codes],
        fontsize=7,
    )
    ax.set_ylabel('Phase')
    ax.set_title('Detected Activity Phase Over Time', fontweight='bold')
    ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time')
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.show()

    if show_summary:
        print(f"\n✅ Phase columns present: 'phase', 'phase_code', 'is_anomaly'")
        print(f"   Plotted {len(plot_df):,} rows  ({ts.min()} → {ts.max()})")
        print(f"   Ready for downstream anomaly detection pipeline.")

    return fig, axes
def generate_feature_summary_table(df, columns=None):
    """
    Generate a comprehensive summary table for monitoring features.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing monitoring features
    columns : list, optional
        List of column names to summarize.
        If None, uses all numeric columns except timestamp.
        
    Returns
    -------
    summary_df : pandas.DataFrame
        Summary statistics table
        
    Example
    -------
    >>> summary = generate_feature_summary_table(zabbix_df)
    >>> display(summary)
    """
    import pandas as pd
    
    if columns is None:
        # Auto-detect numeric columns (exclude timestamp)
        columns = df.select_dtypes(include=['number']).columns.tolist()
    
    summary_data = []
    for col in columns:
        if col not in df.columns:
            continue
            
        data = df[col].dropna()
        summary_data.append({
            'Feature': col,
            'Count': len(data),
            'Mean': f'{data.mean():.2f}' if len(data) > 0 else 'N/A',
            'Std': f'{data.std():.2f}' if len(data) > 0 else 'N/A',
            'Min': f'{data.min():.2f}' if len(data) > 0 else 'N/A',
            'Max': f'{data.max():.2f}' if len(data) > 0 else 'N/A',
            'Missing': df[col].isnull().sum(),
            'Missing %': f'{(df[col].isnull().sum() / len(df) * 100):.1f}%'
        })
    
    summary_df = pd.DataFrame(summary_data)
    return summary_df


# ── Module Exports ──────────────────────────────────────────────────
__all__ = [
    'plot_feature_distributions',
    'plot_zabbix_timeseries',
    'plot_correlation_heatmap',
    'plot_phase_overview',
    'generate_feature_summary_table',
]

if __name__ == '__main__':
    # Only print when run directly, not when imported
    print("✅ Utility functions loaded successfully!")
    print("\nAvailable functions:")
    print("  • plot_zabbix_timeseries()       - Time-series visualization")
    print("  • plot_feature_distributions()   - Feature distribution histograms")
    print("  • plot_correlation_heatmap()     - Correlation matrix heatmap")
    print("  • plot_phase_overview()          - Phase visualization with background")
    print("  • generate_feature_summary_table() - Statistical summary table")