# Extended Kalman Filter

## What was delivered

The task implements an EKF for a simulated ROSbot with wheel-odometry prediction and sparse GPS position corrections. The final source includes the EKF core (`wrap_pi`, `ekf_predict`, `ekf_correct_gps`) and the ROS 2 node that integrates it. The submitted report contains trajectory figures, RViz evidence and code screenshots.

## Files

| Path | Description |
|---|---|
| `report/B31YS-EKF-report-anonymized.pdf` | Public copy of the submitted 7-page report; identifying title text replaced with `Anonymous` |
| `code/kalman_filter_template.py` | Final submitted ROS 2 EKF implementation |
| `code/local_ekf_sim.py` | Stand-alone NumPy checks that extract and exercise the submitted EKF core |
| `code/plot_results.py` | Regenerates the trajectory and position-vs-time plots from an EKF CSV log |
| `data/ekf_log.csv` | Archived platform run used for the submitted trajectory figure (RMSE 0.161 m, n = 1392) |
| `figures/ekf-xy.png` | Regenerated X-Y trajectory plot with a neutral title |
| `figures/ekf-position-time.png` | Regenerated position-vs-time plot with a neutral title |

## Local numerical checks (no ROS required)

Use Python 3 with NumPy and Matplotlib:

```bash
cd extended-kalman-filter/code
python -m pip install -r ../requirements.txt
python local_ekf_sim.py --outdir ../out
python plot_results.py ../data/ekf_log.csv --out ../figures/ekf-xy.png --out2 ../figures/ekf-position-time.png --title "B31YS EKF - Anonymous"
```

`local_ekf_sim.py` loads the block between the `EKF CORE BEGIN/END` markers from `kalman_filter_template.py`, so the tests exercise the submitted numerical code rather than a separate reimplementation. It covers static, straight, circular, multi-segment and long trajectories, including covariance and heading-wrapping checks.

## Running the ROS 2 node

`kalman_filter_template.py` imports `rclpy`, `geometry_msgs` and `nav_msgs` and needs a ROS 2 environment plus the course's simulator, topic setup and launch files. Those runtime components are not included, so the full Gazebo/RViz run was not reproduced for this archive. The archived CSV and report are the record of the original platform run.

The figure generated from `data/ekf_log.csv` reports RMSE 0.1611 m (the submitted report rounds this to 0.161 m). The CSV is retained without modification to its numeric values.
