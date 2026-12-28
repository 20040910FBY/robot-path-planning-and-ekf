# B31YS — Coursework Archive

This repository is a public, anonymized archive of two coursework assignments:

| Assignment | Work | Main evidence |
|---|---|---|
| A* path planning | ROS 2 planner for a robot on a known occupancy grid | Submitted reflection, planner implementation, RViz output |
| Extended Kalman filter | EKF for a simulated ROSbot using wheel odometry and sparse GPS | Anonymized submission report, final filter code, archived run data, regenerated figures |

Each assignment directory has its own README. Start there for the file map and the commands that can be run locally.

## Publication notes

- These are **public-release derivatives**, not byte-for-byte copies of the submissions. Names, student identifiers, account-specific paths and authoring metadata were removed from the release copies.
- The original assignment briefs, lecture material, marks and unrelated working versions are not included. The large ROSject/submission archive is not included; the source needed to understand the delivered work is retained here.
- The EKF report was originally an image-only PDF. It was flattened and the name in the first figure title was replaced with `Anonymous`; plots, values and remaining pages were preserved. The EKF figures in this repository were regenerated from the archived run data with a neutral title.
- ROS-dependent code is included as delivered. The EKF numerical core is also checked by the supplied local NumPy simulation, which does not require ROS or a running simulator. See the assignment READMEs for the actual validation scope.

Unless a separate licence is provided, no permission is granted to reuse the coursework itself. Third-party names and citations remain the property of their respective owners.
