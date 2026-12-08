# Experimental results

## End-to-end manipulation

- Scenario: red cube to green bin, MuJoCo seed 0, front RGB ArUco localization, color-based object detection, bounded arm motion, physical gripper close/open, wrist RGB verification.
- Outcome: one complete episode succeeded; the isolated evaluator reported at least one cube in the bin after the controller returned success.
- Integration test: `tests/test_aruco_manipulation_plugin.py`; latest pre-publication run: 2 passed. The test blocks object-pose oracle calls during controller execution and calls the evaluator only after the operation.
- This is one verified episode, not evidence for an 8/10 or 10/10 success rate.

## Bin-localization diagnostic

Ten reset seeds were measured with RGB-only ArUco localization and a known 98 mm bin silhouette fit. Results below report detected cases only; a missed bin is not assigned zero error.

| Seed | Detected | XY error |
|---:|:---:|---:|
| 0 | yes | 0.93 mm |
| 1 | yes | 10.26 mm |
| 2 | yes | 8.37 mm |
| 3 | yes | 6.98 mm |
| 4 | yes | 10.12 mm |
| 5 | no | — |
| 6 | no | — |
| 7 | yes | 5.17 mm |
| 8 | yes | 1.81 mm |
| 9 | yes | 11.24 mm |

Detected: 8/10. For the 8 detected cases: median 7.68 mm, P95 10.90 mm, maximum 11.24 mm. This is a perception diagnostic, not a manipulation sweep. Raw per-seed values are in [box_localization_10seeds.json](results/box_localization_10seeds.json).

A focused source regression run after the board-config and portability corrections completed with 14 passed tests. The requested 20-node public-suite run is recorded only after the remote push.

## Representative RGB frames

Successful scene-camera view after release:

![Successful front RGB frame](images/aruco_success_front.png)

Successful wrist-camera view; the cube is visible inside the bin:

![Successful wrist RGB frame](images/aruco_success_wrist.png)

Representative failed attempt from an earlier post-contact lateral-correction experiment; the cube remained outside the bin. This failure motivated moving alignment to the pregrasp clearance phase.

![Failed placement front RGB frame](images/aruco_failure_outside_container_front.png)

## Not measured or not verified

- No 10-episode pick-and-place success-rate result.
- No ArUco+IK versus ArUco+IK+IBVS comparison.
- No full multi-step sequence benchmark.
- No physical SO-101 or real-camera validation.
- No Docker simulator image was available in the source worktree; the recorded run used the existing MuJoCo/EGL environment and external scene assets.

## Post-publication 20-test run

The frozen 20-node selection in [20-tests.txt](../20-tests.txt) ran after the initial public push. Result: **20 passed, 0 failed, 0 skipped** in 4.73 seconds. Tested source commit: `66c8f84b6d0710a697745601d4a238c1689cf632`. Runtime: Python 3.12.13, NumPy 2.5.5, OpenCV contrib 4.11.0.86, MuJoCo 4.1.0, pytest 9.2.0. It used external MuJoCo assets and EGL; no physical robot was connected. Machine-readable record: [test_run_after_publish.json](results/test_run_after_publish.json).
