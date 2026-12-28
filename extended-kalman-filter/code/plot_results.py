#!/usr/bin/env python3
"""Plot the recorded EKF run: X-Y trajectories and position vs time.

Reads the long-format CSV produced by ``ekf_recorder.py``:

    t,source,x,y,yaw,v,w

and writes two figures (PNG by default; PDF if the path ends with .pdf).

Run on Windows (no ROS needed):

    python -E -P work\\plot_results.py data\\ekf_log.csv ^
        --out out\\fig_xy.png --out2 out\\fig_time.png
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = {
    'gps': 'tab:orange',
    'ref': 'tab:green',
    'kal': 'tab:blue',
    'cmd': 'tab:gray',
}

LABELS = {
    'gps': 'GPS measurement',
    'ref': 'Reference wheel odometry (/odom)',
    'kal': 'EKF estimate (/kalman/odom)',
    'cmd': 'Commanded velocity',
}


def _to_float(value):
    if value is None:
        return np.nan
    value = value.strip()
    if value == '':
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def load_csv(path):
    series = {}
    with open(path, 'r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        required = {'t', 'source', 'x', 'y'}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(
                'CSV must contain columns %s; got %s'
                % (sorted(required), reader.fieldnames)
            )
        for row in reader:
            source = (row.get('source') or '').strip()
            if not source:
                continue
            entry = series.setdefault(
                source, {'t': [], 'x': [], 'y': [], 'yaw': [], 'v': [], 'w': []}
            )
            t = _to_float(row.get('t'))
            if not np.isfinite(t):
                continue
            entry['t'].append(t)
            entry['x'].append(_to_float(row.get('x')))
            entry['y'].append(_to_float(row.get('y')))
            entry['yaw'].append(_to_float(row.get('yaw')))
            entry['v'].append(_to_float(row.get('v')))
            entry['w'].append(_to_float(row.get('w')))

    output = {}
    for source, entry in series.items():
        arrays = {key: np.asarray(values, dtype=float)
                  for key, values in entry.items()}
        order = np.argsort(arrays['t'], kind='stable')
        output[source] = {key: value[order] for key, value in arrays.items()}
    return output


def rmse_kalman_vs_ref(kal, ref):
    if kal is None or ref is None or kal['t'].size < 2 or ref['t'].size < 2:
        return float('nan'), 0
    t0 = max(kal['t'][0], ref['t'][0])
    t1 = min(kal['t'][-1], ref['t'][-1])
    mask = (kal['t'] >= t0) & (kal['t'] <= t1)
    if np.count_nonzero(mask) < 2:
        return float('nan'), 0
    tk = kal['t'][mask]
    rx = np.interp(tk, ref['t'], ref['x'])
    ry = np.interp(tk, ref['t'], ref['y'])
    err = np.sqrt((kal['x'][mask] - rx) ** 2 + (kal['y'][mask] - ry) ** 2)
    return float(np.sqrt(np.mean(err ** 2))), int(tk.size)


def plot_xy(series, out_path, title):
    kal = series.get('kal')
    ref = series.get('ref')
    gps = series.get('gps')

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    if gps is not None and gps['t'].size:
        ax.scatter(gps['x'], gps['y'], s=14, alpha=0.55,
                   color=COLORS['gps'], label=LABELS['gps'] + ' (sparse)',
                   zorder=1)
    if ref is not None and ref['t'].size:
        ax.plot(ref['x'], ref['y'], '--', lw=1.5, color=COLORS['ref'],
                label=LABELS['ref'], zorder=2)
    if kal is not None and kal['t'].size:
        ax.plot(kal['x'], kal['y'], '-', lw=1.9, color=COLORS['kal'],
                label=LABELS['kal'], zorder=3)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(title)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)

    rmse, n = rmse_kalman_vs_ref(kal, ref)
    if np.isfinite(rmse):
        ax.text(
            0.02, 0.98,
            'RMSE(EKF vs /odom) = %.3f m  (n=%d)\n'
            'Reference = simulated wheel odometry, not independent ground truth'
            % (rmse, n),
            transform=ax.transAxes, va='top', ha='left', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
        )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote %s (RMSE %.4f m)' % (out_path, rmse))
    return rmse


def plot_time(series, out_path, title):
    kal = series.get('kal')
    ref = series.get('ref')
    gps = series.get('gps')

    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.6), sharex=True)
    for ax, axis_index, ylabel in ((axes[0], 'x', 'x [m]'),
                                   (axes[1], 'y', 'y [m]')):
        if gps is not None and gps['t'].size:
            ax.scatter(gps['t'], gps[axis_index], s=12, alpha=0.55,
                       color=COLORS['gps'], label=LABELS['gps'] + ' (sparse)')
        if ref is not None and ref['t'].size:
            ax.plot(ref['t'], ref[axis_index], '--', lw=1.4,
                    color=COLORS['ref'], label=LABELS['ref'])
        if kal is not None and kal['t'].size:
            ax.plot(kal['t'], kal[axis_index], '-', lw=1.8,
                    color=COLORS['kal'], label=LABELS['kal'])
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc='best', fontsize=9)
    axes[1].set_xlabel('time [s]')
    axes[0].set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote %s' % out_path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', help='long-format CSV from ekf_recorder.py')
    parser.add_argument('--out', default='out/fig_xy.png')
    parser.add_argument('--out2', default='out/fig_time.png')
    parser.add_argument('--title', default='B31YS EKF')
    args = parser.parse_args(argv)

    series = load_csv(args.csv)
    missing = [name for name in ('kal',) if name not in series]
    if missing:
        print('WARNING: no %s series in CSV' % missing, file=sys.stderr)

    for name in ('gps', 'ref', 'kal', 'cmd'):
        if name in series:
            entry = series[name]
            print('%-4s %6d samples  t=[%.2f, %.2f]'
                  % (name, entry['t'].size, entry['t'][0], entry['t'][-1]))

    plot_xy(series, args.out, args.title + ' - X vs Y trajectory')
    plot_time(series, args.out2, args.title + ' - position vs time')
    return 0


if __name__ == '__main__':
    sys.exit(main())
