#!/usr/bin/env python3
"""Local NumPy validation for the B31YS EKF (no ROS required).

The EKF core block is extracted from the submitted ``kalman_filter_template.py``
between ``# === EKF CORE BEGIN/END ===`` markers and executed, so the code under
test is exactly the code that is submitted.

Run (Windows user-site numpy needs -E -P, not -I):

    python -E -P work\\local_ekf_sim.py --core work\\kalman_filter_template.py --plot
"""

import argparse
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)


def load_core(path):
    with open(path, 'r', encoding='utf-8') as handle:
        text = handle.read()
    # The working copy used ``# === EKF CORE BEGIN ...``; the final submitted
    # file uses ``#  EKF CORE BEGIN``. Accept both comment styles so the
    # numerical block is tested directly in the form that was submitted.
    begin_match = re.search(r'^#\s*(?:===\s*)?EKF CORE BEGIN.*$', text, re.MULTILINE)
    end_match = re.search(r'^#\s*(?:===\s*)?EKF CORE END.*$', text, re.MULTILINE)
    if begin_match is None or end_match is None:
        raise RuntimeError('EKF CORE markers not found in %s' % path)
    block = text[begin_match.end():end_match.start()]
    namespace = {'np': np}
    exec(compile(block, path, 'exec'), namespace)
    for name in ('wrap_pi', 'ekf_predict', 'ekf_correct_gps'):
        if name not in namespace:
            raise RuntimeError('missing %s in EKF core block' % name)
    return namespace


# ---------------------------------------------------------------- profiles
def prof_static(t):
    return 0.0, 0.0


def prof_straight(t):
    return (0.30, 0.0) if t < 12.0 else (0.0, 0.0)


def prof_circle(t):
    return 0.30, 0.50


def prof_multi(t):
    if t < 20.0:
        return 0.30, 0.0
    if t < 40.0:
        return 0.30, 0.50
    if t < 50.0:
        return 0.0, 0.80
    if t < 70.0:
        return 0.30, -0.50
    if t < 90.0:
        return 0.25, 0.0
    if t < 110.0:
        return 0.20, 0.60
    return 0.30, 0.0


def prof_platform(t):
    """Archived-student platform trajectory profile: phase=0, speed_scale=0.81."""
    t = t % 60.0
    if t < 12.0:
        v, w = 0.15, 0.0
    elif t < 22.0:
        v, w = 0.12, 0.35
    elif t < 37.0:
        v, w = 0.18, -0.20
    elif t < 49.0:
        v, w = 0.12, -0.40
    else:
        v, w = 0.16, 0.15
    return v * 0.81, w


# ---------------------------------------------------------------- simulator
def simulate(core, profile, duration, seed=1, sigma=0.25, gps_period=1.0,
             gps_start=1.0, gps_jitter=0.05, outage=None, nan_time=None,
             sim_dt=0.005, ekf_dt=0.02, delay=0.02,
             v_scale=1.03, w_scale=0.98, init_yaw=0.02,
             q_unit=(0.02, 0.02, 0.004), r_sigma=None):
    """Simulate truth with model mismatch, sparse GPS, EKF and baselines."""
    rng = np.random.default_rng(seed)
    wrap_pi = core['wrap_pi']
    ekf_predict = core['ekf_predict']
    ekf_correct_gps = core['ekf_correct_gps']

    n_steps = int(round(duration / sim_dt)) + 1
    ekf_every = int(round(ekf_dt / sim_dt))

    gps_times = []
    k = 0
    while True:
        t = gps_start + k * gps_period + rng.uniform(-gps_jitter, gps_jitter)
        k += 1
        if t > duration + 1e-9:
            break
        gps_times.append(t)
    gps_times = np.array(sorted(gps_times))
    gps_idx = 0

    hist = [(0.0, 0.0, 0.0)]
    applied_idx = 0
    cmd = (0.0, 0.0)

    xt = np.array([0.0, 0.0, init_yaw], dtype=float)
    xe = np.zeros(3)
    Pe = np.diag([4.0, 4.0, 0.25])
    xd = np.zeros(3)
    Q_unit = np.diag(q_unit)
    R = np.eye(2) * (float(r_sigma if r_sigma is not None else sigma) ** 2)

    xg = np.array([np.nan, np.nan])

    rec = {key: [] for key in (
        't', 'truth', 'est', 'dr', 'gps_hold', 'ptrace', 'pxy_trace',
        'peig', 'pasym', 'cmd'
    )}
    gps_xy = []
    gps_t = []
    nis_values = []

    n_gps_msgs = 0
    n_correct = 0
    last_ekf_t = None
    nan_injected = False
    inv = {'max_asym': 0.0, 'min_eig': math.inf, 'max_trace': 0.0}

    for i in range(n_steps):
        t = i * sim_dt

        if i % ekf_every == 0:
            cmd = profile(t)
            hist.append((t, cmd[0], cmd[1]))

            if last_ekf_t is not None:
                dt = t - last_ekf_t
                if 0.0 < dt <= 1.0 and np.isfinite(dt):
                    xe, Pe = ekf_predict(
                        xe, Pe, cmd[0], cmd[1], dt, Q_unit * dt
                    )
                    # dead-reckoning baseline with the nominal command
                    th = xd[2]
                    xd = np.array([
                        xd[0] + cmd[0] * math.cos(th) * dt,
                        xd[1] + cmd[0] * math.sin(th) * dt,
                        wrap_pi(th + cmd[1] * dt),
                    ])
            last_ekf_t = t

            while gps_idx < len(gps_times) and gps_times[gps_idx] <= t + 1e-9:
                gt = gps_times[gps_idx]
                gps_idx += 1
                if outage is not None and outage[0] <= gt <= outage[1]:
                    continue
                z = xt[:2] + rng.normal(0.0, sigma, size=2)
                if nan_time is not None and not nan_injected and gt >= nan_time:
                    z = np.array([np.nan, np.nan])
                    nan_injected = True
                n_gps_msgs += 1
                if np.isfinite(z).all():
                    xe, Pe, nis = ekf_correct_gps(xe, Pe, z, R)
                    n_correct += 1
                    nis_values.append(nis)
                    xg = z.copy()
                    gps_xy.append(z.copy())
                    gps_t.append(t)

            asym = float(np.max(np.abs(Pe - Pe.T)))
            eig = float(np.min(np.linalg.eigvalsh(Pe)))
            tr = float(np.trace(Pe))
            inv['max_asym'] = max(inv['max_asym'], asym)
            inv['min_eig'] = min(inv['min_eig'], eig)
            inv['max_trace'] = max(inv['max_trace'], tr)

            rec['t'].append(t)
            rec['truth'].append(xt.copy())
            rec['est'].append(xe.copy())
            rec['dr'].append(xd.copy())
            rec['gps_hold'].append(xg.copy())
            rec['ptrace'].append(tr)
            rec['pxy_trace'].append(float(Pe[0, 0] + Pe[1, 1]))
            rec['peig'].append(eig)
            rec['pasym'].append(asym)
            rec['cmd'].append(np.array(cmd, dtype=float))

        # truth integration with scaled, delayed command
        while (applied_idx + 1 < len(hist)
               and hist[applied_idx + 1][0] <= t - delay + 1e-9):
            applied_idx += 1
        _, v_app, w_app = hist[applied_idx]
        v_true = v_scale * v_app
        w_true = w_scale * w_app
        th = xt[2]
        xt = np.array([
            xt[0] + v_true * math.cos(th) * sim_dt,
            xt[1] + v_true * math.sin(th) * sim_dt,
            wrap_pi(th + w_true * sim_dt),
        ])

    out = {key: np.asarray(value) for key, value in rec.items()}
    out['gps_xy'] = np.asarray(gps_xy)
    out['gps_t'] = np.asarray(gps_t)
    out['nis'] = np.asarray(nis_values)
    out['n_gps_msgs'] = n_gps_msgs
    out['n_correct'] = n_correct
    out['inv'] = inv
    return out


# ---------------------------------------------------------------- metrics
def run_metrics(run, warmup=5.0):
    t = run['t']
    mask = t >= warmup
    est_err = np.linalg.norm(run['est'][:, :2] - run['truth'][:, :2], axis=1)
    dr_err = np.linalg.norm(run['dr'][:, :2] - run['truth'][:, :2], axis=1)
    gps_err = np.linalg.norm(run['gps_hold'] - run['truth'][:, :2], axis=1)

    def rmse(values):
        vals = values[mask]
        vals = vals[np.isfinite(vals)]
        return float(np.sqrt(np.mean(vals ** 2))) if vals.size else float('nan')

    return {
        'rmse_est': rmse(est_err),
        'rmse_dr': rmse(dr_err),
        'rmse_gps': rmse(gps_err),
        'max_est': float(np.max(est_err[mask])),
        'final_est': float(est_err[-1]),
        'final_dr': float(dr_err[-1]),
        'max_abs_theta': float(np.max(np.abs(run['est'][:, 2]))),
        'final_trace': float(run['ptrace'][-1]),
        'mean_nis': float(np.mean(run['nis'])) if run['nis'].size else float('nan'),
    }


# ---------------------------------------------------------------- plotting
def plot_run(run, out_pdf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    truth = run['truth']
    est = run['est']
    gps = run['gps_xy']
    t = run['t']

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        fig, ax = plt.subplots(figsize=(7.0, 6.0))
        ax.scatter(gps[:, 0], gps[:, 1], s=14, alpha=0.55,
                   label='GPS measurement (1 Hz)', color='tab:orange')
        ax.plot(truth[:, 0], truth[:, 1], '--', lw=1.4,
                label='Ground truth (simulated)', color='tab:green')
        ax.plot(est[:, 0], est[:, 1], '-', lw=1.8,
                label='EKF estimate', color='tab:blue')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        ax.set_title('B31YS EKF - X vs Y trajectory')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.5), sharex=True)
        for ax, idx, label in ((axes[0], 0, 'x [m]'), (axes[1], 1, 'y [m]')):
            ax.scatter(run['gps_t'], gps[:, idx], s=12, alpha=0.55,
                       label='GPS measurement', color='tab:orange')
            ax.plot(t, truth[:, idx], '--', lw=1.3,
                    label='Ground truth', color='tab:green')
            ax.plot(t, est[:, idx], '-', lw=1.6,
                    label='EKF estimate', color='tab:blue')
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
        axes[0].legend(loc='best')
        axes[1].set_xlabel('time [s]')
        axes[0].set_title('B31YS EKF - position vs time')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print('wrote %s' % out_pdf)


# ---------------------------------------------------------------- export
def export_csv(run, path):
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['t', 'source', 'x', 'y', 'yaw', 'v', 'w'])
        for i, t in enumerate(run['t']):
            truth = run['truth'][i]
            est = run['est'][i]
            cmd = run['cmd'][i]
            writer.writerow(['%.4f' % t, 'ref',
                             '%.6f' % truth[0], '%.6f' % truth[1],
                             '%.6f' % truth[2], '', ''])
            writer.writerow(['%.4f' % t, 'kal',
                             '%.6f' % est[0], '%.6f' % est[1],
                             '%.6f' % est[2],
                             '%.6f' % cmd[0], '%.6f' % cmd[1]])
        for i, t in enumerate(run['gps_t']):
            z = run['gps_xy'][i]
            writer.writerow(['%.4f' % t, 'gps',
                             '%.6f' % z[0], '%.6f' % z[1], '', '', ''])
    print('wrote %s' % path)


# ---------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--core', default=os.path.join(HERE, 'kalman_filter_template.py')
    )
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--csv', default=None,
                        help='also export the multi-segment run as CSV')
    parser.add_argument('--outdir', default=os.path.join(PARENT, 'out'))
    args = parser.parse_args(argv)

    core = load_core(args.core)
    wrap_pi = core['wrap_pi']

    results = []

    def check(name, passed, detail):
        results.append((name, bool(passed), detail))
        print('[%s] %s :: %s' % ('PASS' if passed else 'FAIL', name, detail))

    # T1 static
    r1 = simulate(core, prof_static, 60.0, seed=11)
    m1 = run_metrics(r1)
    check('T1 static: EKF bounded by GPS noise', m1['max_est'] < 1.0,
          'max=%.3f m' % m1['max_est'])
    check('T1 static: dead-reckoning no drift', m1['final_dr'] < 1e-9,
          'dr final=%.3e m' % m1['final_dr'])
    check('T1 static: position trace converges', r1['pxy_trace'][-1] < 0.2,
          'trace(P_xy)=%.3f' % r1['pxy_trace'][-1])
    check('T1 static: P SPD/symmetric', r1['inv']['min_eig'] > 0
          and r1['inv']['max_asym'] < 1e-9,
          'min eig=%.2e asym=%.2e' % (r1['inv']['min_eig'],
                                      r1['inv']['max_asym']))

    # T2 straight
    r2 = simulate(core, prof_straight, 12.0, seed=12)
    m2 = run_metrics(r2, warmup=3.0)
    check('T2 straight: final error', m2['final_est'] < 0.45,
          'final=%.3f m' % m2['final_est'])
    check('T2 straight: RMSE', m2['rmse_est'] < 0.28,
          'rmse=%.3f m' % m2['rmse_est'])

    # T3 circle, theta crosses +-pi many times
    r3 = simulate(core, prof_circle, 60.0, seed=13)
    m3 = run_metrics(r3)
    check('T3 circle: final error', m3['final_est'] < 0.40,
          'final=%.3f m' % m3['final_est'])
    check('T3 circle: RMSE', m3['rmse_est'] < 0.30,
          'rmse=%.3f m' % m3['rmse_est'])
    check('T3 circle: heading wrapped', m3['max_abs_theta'] <= math.pi + 1e-6,
          'max|theta|=%.6f' % m3['max_abs_theta'])
    check('T3 circle: finite state',
          np.isfinite(r3['est']).all() and np.isfinite(r3['ptrace']).all(),
          'no NaN/Inf')

    # T4 multi-segment
    r4 = simulate(core, prof_multi, 120.0, seed=14)
    m4 = run_metrics(r4)
    check('T4 multi: beats GPS-only', m4['rmse_est'] < 0.6 * m4['rmse_gps'],
          'ekf=%.3f gps=%.3f' % (m4['rmse_est'], m4['rmse_gps']))
    check('T4 multi: beats dead-reckoning',
          m4['rmse_est'] < 0.5 * m4['rmse_dr'],
          'ekf=%.3f dr=%.3f' % (m4['rmse_est'], m4['rmse_dr']))
    check('T4 multi: max error', m4['max_est'] < 1.0,
          'max=%.3f m' % m4['max_est'])
    check('T4 multi: final error', m4['final_est'] < 0.45,
          'final=%.3f m' % m4['final_est'])

    # T5 corrections only on new GPS messages
    check('T5 corrections == GPS messages', r4['n_correct'] == r4['n_gps_msgs'],
          'corr=%d msgs=%d' % (r4['n_correct'], r4['n_gps_msgs']))
    check('T5 enough corrections', r4['n_correct'] > 100,
          'n=%d' % r4['n_correct'])

    # T6 covariance invariants on the longest run
    check('T6 P symmetric', r4['inv']['max_asym'] < 1e-9,
          'max asym=%.2e' % r4['inv']['max_asym'])
    check('T6 P positive definite', r4['inv']['min_eig'] > 0,
          'min eig=%.2e' % r4['inv']['min_eig'])
    check('T6 P trace bounded', r4['inv']['max_trace'] < 50.0,
          'max trace=%.3f' % r4['inv']['max_trace'])

    # T7 10 s outage
    r7 = simulate(core, prof_multi, 120.0, seed=17, outage=(50.0, 60.0))
    m7 = run_metrics(r7)
    during = (r7['t'] >= 50.0) & (r7['t'] <= 60.0)
    err7 = np.linalg.norm(r7['est'][:, :2] - r7['truth'][:, :2], axis=1)
    check('T7 outage: bounded', float(np.max(err7[during])) < 2.0,
          'max during outage=%.3f m' % float(np.max(err7[during])))
    after = r7['t'] >= 63.5
    check('T7 outage: recovers', float(np.max(err7[after])) < 0.6,
          'max after recovery=%.3f m' % float(np.max(err7[after])))

    # T8 non-finite GPS sample is ignored
    r8 = simulate(core, prof_multi, 60.0, seed=18, nan_time=30.0)
    m8 = run_metrics(r8)
    check('T8 NaN GPS ignored', r8['n_correct'] == r8['n_gps_msgs'] - 1,
          'corr=%d msgs=%d' % (r8['n_correct'], r8['n_gps_msgs']))
    check('T8 state finite', np.isfinite(r8['est']).all()
          and m8['final_est'] < 0.6,
          'final=%.3f m' % m8['final_est'])

    # T9 wrap_pi
    ok9 = (abs(wrap_pi(3.5) + 2.783185307179586) < 1e-9
           and abs(wrap_pi(-3.5) - 2.783185307179586) < 1e-9
           and abs(wrap_pi(0.0)) < 1e-12
           and abs(abs(wrap_pi(math.pi)) - math.pi) < 1e-9)
    check('T9 wrap_pi boundaries', ok9,
          'wrap(3.5)=%.6f wrap(-3.5)=%.6f' % (wrap_pi(3.5), wrap_pi(-3.5)))

    # T11 platform profile: archived trajectory, 10 Hz filter, GPS 1 Hz / 0.15 m
    r12 = simulate(
        core, prof_platform, 120.0, seed=21, sigma=0.15,
        ekf_dt=0.1, delay=0.05, v_scale=1.02, w_scale=0.98,
        init_yaw=0.015, q_unit=(0.02, 0.02, 0.004), r_sigma=0.17,
    )
    m12 = run_metrics(r12, warmup=10.0)
    check('T11 platform profile: RMSE', m12['rmse_est'] < 0.20,
          'rmse=%.3f m' % m12['rmse_est'])
    check('T11 platform profile: max error', m12['max_est'] < 0.45,
          'max=%.3f m' % m12['max_est'])
    check('T11 platform profile: beats GPS-only',
          m12['rmse_est'] < 0.7 * m12['rmse_gps'],
          'ekf=%.3f gps=%.3f' % (m12['rmse_est'], m12['rmse_gps']))
    check('T11 platform profile: NIS consistency',
          0.5 <= m12['mean_nis'] <= 4.0,
          'mean NIS=%.2f' % m12['mean_nis'])
    check('T11 platform profile: heading wrapped',
          m12['max_abs_theta'] <= math.pi + 1e-6,
          'max|theta|=%.6f' % m12['max_abs_theta'])

    # summary
    print('\nSummary (multi-segment run):')
    for key in ('rmse_est', 'rmse_dr', 'rmse_gps', 'max_est',
                'final_est', 'final_trace', 'mean_nis'):
        print('  %-18s %10.4f' % (key, m4[key]))
    print('  corrections=%d gps=%d' % (r4['n_correct'], r4['n_gps_msgs']))

    if args.plot:
        plot_run(r4, os.path.join(args.outdir, 'plot_local.pdf'))
    if args.csv:
        export_csv(r4, args.csv)

    failed = [name for name, ok, _ in results if not ok]
    print('\n%d/%d checks passed' % (len(results) - len(failed), len(results)))
    if failed:
        print('FAILED: ' + ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
