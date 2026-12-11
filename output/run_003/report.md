# Joint calibration reference-run report

Status: computed candidates; not production certified.
Only synthetic data has been exercised unless this report accompanies a separate real-data test.

## Sensors

| Sensor | Status | Observations | dt (ms) |
|---|---|---:|---:|
| cam_front_narrow | weak | 2584 | -13.521 |
| cam_front_wide | weak | 2702 | -17.275 |
| cam_front_left | weak | 1830 | -17.678 |
| cam_front_right | weak | 1522 | -30.596 |
| cam_rear | weak | 4222 | -19.625 |
| cam_rear_left | weak | 2631 | -19.119 |
| cam_rear_right | weak | 2501 | -12.856 |
| fisheye_front | weak | 2528 | -9.020 |
| fisheye_rear | weak | 4464 | -22.465 |
| fisheye_left | weak | 2685 | -5.456 |
| fisheye_right | weak | 3083 | -29.022 |
| lidar_top | candidate | 16320 | 1.181 |
| lidar_front | candidate | 16320 | 4.004 |
| lidar_rear | candidate | 16400 | -5.567 |
| lidar_left | candidate | 16400 | -2.177 |
| lidar_right | candidate | 16320 | 2.614 |
| lidar_front_long | candidate | 16320 | 2.154 |

## Held-out GNSS

Position RMS: 0.020854941924922932 m

## Held-out camera prediction

| Camera | RMS (px) | Median (px) | Samples |
|---|---:|---:|---:|
| cam_front_narrow | 4.021996142331891 | 1.3451920475571468 | 557 |
| cam_front_wide | 4.348930220008432 | 1.427382980393274 | 1033 |
| cam_front_left | 3.188944223169913 | 0.8802729781016652 | 1024 |
| cam_front_right | 5.762084281273529 | 0.8840726188878094 | 861 |
| cam_rear | 2.140332299830854 | 1.3652296277219178 | 1466 |
| cam_rear_left | 1.8616628527258736 | 0.9501779174445973 | 1279 |
| cam_rear_right | 2.499550374295971 | 1.079282588986424 | 1137 |
| fisheye_front | 5.190165785000516 | 1.5634872588846584 | 939 |
| fisheye_rear | 3.682773514933359 | 1.7920239254065053 | 1765 |
| fisheye_left | 6.449835236434233 | 2.1457445511527373 | 1426 |
| fisheye_right | 5.845414160014959 | 2.2949150694495 | 1312 |

New final-block tracks: depth from the first half, prediction on the remaining pixels.
Invalid depth/parallax counts are recorded in validation.json.

## Held-out LiDAR to IMU map

| LiDAR | Point-plane RMS (m) | Match fraction | Held-out scans |
|---|---:|---:|---:|
| lidar_top | 0.04055927963254355 | 0.7668 | 60 |
| lidar_front | 0.030600008657158027 | 0.8850333333333333 | 60 |
| lidar_rear | 0.03409753640124185 | 0.8124666666666667 | 60 |
| lidar_left | 0.03622540025360347 | 0.8469333333333333 | 60 |
| lidar_right | 0.03428364237879658 | 0.8497333333333333 | 60 |
| lidar_front_long | 0.036677949734422434 | 0.8251666666666667 | 60 |

## LiDAR-LiDAR overlap

| Pair | Status | Point-plane RMS (m) | Samples |
|---|---|---:|---:|
| lidar_top__lidar_front | measured | 0.05390652158919951 | 1048 |
| lidar_top__lidar_rear | measured | 0.05577745998826143 | 1094 |
| lidar_top__lidar_left | measured | 0.057063304204139985 | 1463 |
| lidar_top__lidar_right | measured | 0.06704708519572526 | 1398 |
| lidar_top__lidar_front_long | measured | 0.05461639473151522 | 930 |
| lidar_front__lidar_rear | no_data | None | 0 |
| lidar_front__lidar_left | measured | 0.057564868045215475 | 1077 |
| lidar_front__lidar_right | measured | 0.04133507098045777 | 1140 |
| lidar_front__lidar_front_long | measured | 0.05374922225322682 | 2043 |
| lidar_rear__lidar_left | measured | 0.04574904526395521 | 1047 |
| lidar_rear__lidar_right | measured | 0.03795187126238326 | 1065 |
| lidar_rear__lidar_front_long | no_data | None | 0 |
| lidar_left__lidar_right | no_data | None | 0 |
| lidar_left__lidar_front_long | measured | 0.06856080057948385 | 658 |
| lidar_right__lidar_front_long | measured | 0.03575548613133614 | 738 |

## Camera-LiDAR

| Camera | Landmark-plane RMS (m) | Match fraction |
|---|---:|---:|
| cam_front_narrow | 0.26705783434913627 | 0.5168539325842697 |
| cam_front_wide | 0.3388601018437434 | 0.48951048951048953 |
| cam_front_left | 0.28192232500822306 | 0.6351351351351351 |
| cam_front_right | 0.30760127293239026 | 0.678082191780822 |
| cam_rear | 0.4282634076362933 | 0.4791666666666667 |
| cam_rear_left | 0.2556641808862578 | 0.6266666666666667 |
| cam_rear_right | 0.23666063833356796 | 0.777027027027027 |
| fisheye_front | 0.41450136120371694 | 0.4028776978417266 |
| fisheye_rear | 0.34670216471405635 | 0.33783783783783783 |
| fisheye_left | 0.3624081793779601 | 0.3904109589041096 |
| fisheye_right | 0.30431697987975875 | 0.4827586206896552 |

These are association-conditioned diagnostics, not true extrinsic pose errors.

## Camera-camera

Full pair statuses and bearing Sampson proxy values are in validation.json.
Missing overlap or insufficient image features are unavailable checks, not passes.

## IMU simulated outage

{'duration_s': 4.9999999999999964, 'position_error_m': {'status': 'measured', 'count': 10, 'rmse': 0.019526623355690442, 'median': 0.015470292136187058, 'p95': 0.03223240364371479}, 'note': 'No GNSS updates during propagation; initial state/calibration learned from this recording. Not an independent navigation performance certification.'}

## Limitations

- One recording does not establish repeatability or cross-scene robustness.
- The covariance is a local robust/conditional approximation; correlated map errors are not fully modelled.
- Bad initial values, weak excitation, dynamic scenes and unknown intrinsics can prevent calibration.
- Online EKF/sliding-window, dual-antenna factors and C++/Ceres are not implemented in this version.
- Read validation.json for unavailable pairs; no-data is not a successful validation.
