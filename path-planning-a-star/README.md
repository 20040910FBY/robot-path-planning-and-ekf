# A* Path Planning

## What was delivered

`code/a_star_planner_grid.py` is the planner source copied from the final submission folder. It implements A* on a 4-connected occupancy grid, using the Manhattan-distance heuristic and a heap-based open set. The surrounding ROS 2 nodes handle map input, goal selection, path reconstruction and publishing.

The written reflection evaluates the planner in a hospital setting and discusses environmental and societal impacts.

## Files

| Path | Description |
|---|---|
| `code/a_star_planner_grid.py` | Final submitted planner source |
| `report/part2-written-reflection.pdf` | Anonymous public copy of the submitted reflection (2 pages) |
| `evidence/planned-path-rviz.png` | RViz view of the planned path from the submitted evidence |

The original terminal screenshot contained the account-specific student name and is therefore not part of the public copy.

## Running it

The submitted code is a ROS 2 node and expects the course's `b31ys_path_planning` package, map, launch files and simulator. Those third-party/course files are not redistributed here, so a standalone run is not available from this directory alone. The Python source is included for inspection and was syntax-checked for this archive.

In the original ROS 2 environment, the evidence shows `a_star_planner.launch.py` being launched with `student_name`, followed by map receipt and publication of the planned path. The original run reported `PATH FOUND: 96 points`.

The complete original script uses the course-provided ROS 2 setup; it is not a portable stand-alone planner.
