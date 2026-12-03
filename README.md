# hopper-gnc

A 6-DOF Rocket Propulsive Landing and Guidance, Navigation, and Control (GNC) simulation engine written from scratch in C++20 with a real-time Raylib 5.5 3D visualizer. All dense linear algebra, `SO(3)` quaternion kinematics, discrete Riccati synthesis, 6-DOF rigid-body dynamics, multi-rate sensor emulation, 15-state Error-State Extended Kalman Filter (ES-EKF), and ZEM/ZEV terminal guidance run with zero external math or physics dependencies.

![Landing Approach](docs/screenshots/landing_approach.png)
![ES-EKF vs. Raw Sensor Wireframes During GPS Blackout](docs/screenshots/ekf_sensor_ghosts.png)

## Architecture

| Module | File | Responsibility |
| :--- | :--- | :--- |
| Deterministic PRNG | [`rng.hpp`](src/math/rng.hpp) | `xoshiro256**` seeded via `splitmix64`, Box-Muller normals, independent stream forking |
| Dense Linear Algebra | [`linalg.hpp`](src/math/linalg.hpp) | Stack-allocated `constexpr` `Mat<R,C>`, Cholesky, Gauss-Jordan inverse, doubling DARE solver |
| Quaternion Kinematics | [`quat.hpp`](src/math/quat.hpp) | Hamilton unit quaternions, `SO(3)` `exp`/`log`, Shepperd extraction, error injection |
| Vehicle Geometry & Mass | [`vehicle.hpp`](src/physics/vehicle.hpp) | Mass-varying CG/inertia cylinder composite, 4-leg deployment kinematics, pad contact |
| Actuator Models | [`actuators.hpp`](src/physics/actuators.hpp) | 2nd-order TVC gimbal ($\pm 15^\circ$, $22^\circ/\text{s}$), 1st-order throttle lag ($\tau=0.08\text{ s}$), RCS couple |
| Aero & Wind Environment | [`environment.hpp`](src/physics/environment.hpp) | Exponential density, axial/normal drag at CP, 3D Dryden turbulence, 1-cosine wind gusts |
| 6-DOF RK4 Dynamics | [`dynamics.hpp`](src/physics/dynamics.hpp) | $500\ \mu\text{s}$ base ticks, RK4 integration with stage-recomputed CG/inertia, IMU accumulators |
| Sensor Interfaces | [`sensor_types.hpp`](src/sensors/sensor_types.hpp) | Pure sensor structs isolated from truth physics |
| Multi-Rate Sensor Suite | [`sensor_suite.hpp`](src/sensors/sensor_suite.hpp) | Forked-stream 400 Hz IMU, 50 Hz baro & radar altimeter, 10 Hz GPS, leg contact switch |
| 15-State ES-EKF | [`es_ekf.hpp`](src/gnc/es_ekf.hpp) | Strapdown nominal state, 2nd-order $\boldsymbol{\Phi}$ propagation, Joseph updates, $\chi^2$ gating |
| ZEM/ZEV Terminal Guidance | [`guidance.hpp`](src/gnc/guidance.hpp) | Suicide-burn ignition, constrained optimal $t_{\text{go}}$, flare vertical blend, arc prediction |
| Attitude Controllers | [`controller.hpp`](src/gnc/controller.hpp) | Gain-scheduled DARE LQR (`solve_dare`) and fixed-gain PID baseline |
| Isolated Flight Computer | [`flight_computer.hpp`](src/gnc/flight_computer.hpp) | 400 Hz avionics loop consuming `SensorFrame` only (enforced compile-time barrier from `dynamics.hpp`) |
| Simulation Harness | [`simulation.hpp`](src/sim/simulation.hpp) | Closed-loop scheduler, Presets 1–4, 50 Hz telemetry extraction, touchdown evaluation |
| 3D Renderer & HUD | [`renderer3d.hpp`](src/render/renderer3d.hpp), [`hud.hpp`](src/render/hud.hpp) | ENU-to-Raylib transform, procedural booster, 7-segment plume, EKF/raw overlays, avionics HUD |
| Validation & Monte Carlo | [`gnc_validation.cpp`](src/bench/gnc_validation.cpp), [`monte_carlo.cpp`](src/bench/monte_carlo.cpp) | Deterministic unit/integration suite (`168` checks) and paired 500-run Monte Carlo driver |

## Coordinate Frames & Equations of Motion

- **Inertial Frame $I$ (ENU):** $+X$ East, $+Y$ North, $+Z$ Up; landing pad center at $(0, 0, 0)$ with gravity $\mathbf{g}_I = [0, 0, -9.80665]^T\ \text{m/s}^2$.
- **Body Frame $B$:** $+Z_b$ nose up ($z_{\text{nose}} = +7.0\text{ m}$, $z_{\text{nozzle}} = -7.0\text{ m}$), $+X_b$ pitch axis, $+Y_b$ yaw axis. A body geometric point $(x, y, z_g)$ sits in inertial space at $\mathbf{p}_I + \mathbf{R}_{IB}(\mathbf{q})[x, y, z_g - z_{\text{cg}}(m)]^T$.
- **Quaternion Kinematics & Error State:** Hamilton unit quaternion $\mathbf{q} = [w, x, y, z]$ with $\mathbf{v}_I = \mathbf{R}_{IB}(\mathbf{q})\mathbf{v}_B$, $\dot{\mathbf{q}} = \frac{1}{2}\mathbf{q} \otimes [0, \boldsymbol{\omega}_B]^T$, and right-side multiplicative error injection $\mathbf{q}_{\text{true}} = \mathbf{q}_{\text{est}} \otimes [1, \frac{1}{2}\delta\boldsymbol{\theta}]^T$.
- **TVC Thrust & Moment:** Gimbal angles $(a, b)$ rotate thrust about $+X_b$ and $+Y_b$:
  $$\mathbf{u}(a, b) = \begin{bmatrix}\sin b \cos a \\ -\sin a \\ \cos b \cos a\end{bmatrix}, \quad \mathbf{F}_B = T\,\mathbf{u}(a, b), \quad \boldsymbol{\tau}_{\text{TVC}} = \begin{bmatrix}0 \\ 0 \\ z_{\text{nozzle}} - z_{\text{cg}}(m)\end{bmatrix} \times \mathbf{F}_B$$
- **Raylib Y-Up Render Transform:**
  $$\mathbf{C} = \begin{bmatrix}1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & -1 & 0\end{bmatrix}, \quad \mathbf{p}_r = \mathbf{C}\mathbf{p}_I, \quad \mathbf{R}_r = \mathbf{C}\mathbf{R}_{IB}\mathbf{C}^T$$

## Multi-Rate Loop Schedule

| Subsystem | Rate | Period | Base Tick Divisor ($k_{\text{tick}} = 0.5\text{ ms}$) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| 6-DOF RK4 Truth Physics | 2000 Hz | 0.5 ms | `1` | Re-evaluates $z_{\text{cg}}(m)$ & $\mathbf{I}(m)$ at every RK4 stage |
| IMU & Flight Computer | 400 Hz | 2.5 ms | `tick % 5 == 0` | Consumes RK4 `dv_B`, `dtheta_B` increments; runs ES-EKF, ZEM/ZEV, LQR |
| Barometer & Radar Altimeter | 50 Hz | 20 ms | `tick % 40 == 0` | Baro $\sigma = 1.2\text{ m}$; Radar $\sigma = 0.15\text{ m}$ ($h_{\text{nozzle}} < 250\text{ m}$, tilt $< 60^\circ$) |
| 3D Telemetry Logging | 50 Hz | 20 ms | `tick % 40 == 0` | Records truth, ES-EKF state, $1\sigma$ bounds, and 15-DOF NEES |
| GPS Receiver | 10 Hz | 100 ms | `tick % 200 == 0` | $\sigma_p = (1.5, 1.5, 2.5)\text{ m}$, $\sigma_v = 0.12\text{ m/s}$; suppressed during blackout |

## Build & Run

Requires CMake $\ge 3.20$, Ninja, GCC C++20 toolchain, OpenGL/Win32 libs (bundled in MinGW), and Python 3 (NumPy + Matplotlib for chart generation).

```powershell
# Configure and build Release targets (0 compiler warnings)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -Wno-deprecated
cmake --build build

# Run full math, physics, ES-EKF, and landing validation suite
.\build\gnc_validation.exe all
ctest --test-dir build --output-on-failure

# Run 500-run paired LQR vs. PID Monte Carlo campaign & generate charts
.\build\monte_carlo.exe --runs 500
python scripts/plot.py

# Launch interactive 3D visualizer (or capture validation screenshots)
.\build\hopper_gnc.exe
.\build\hopper_gnc.exe --capture-screenshots
```

### Interactive Controls

| Key / Input | Action |
| :--- | :--- |
| `1` – `4` | Load Presets: (1) Nominal Pad Hop, (2) 60 m Divert, (3) 16 m/s Wind Shear, (4) 5 s GPS Blackout |
| `C` | Cycle camera modes: Chase / Pad Deck / Gimbal Close-Up |
| `E` | Toggle crimson raw-sensor wireframe, cyan ES-EKF wireframe, and predicted guidance arc |
| `G` | Inject a 12 m/s discrete 1-cosine wind gust (4 s) |
| `F` | Trigger a 5 s GPS blackout |
| `Space` / `R` | Pause/resume simulation / reset active preset |
| `P` | Save screenshot to `docs/screenshots/capture_NNN.png` |
| Mouse Wheel / Drag | Zoom camera / orbit view |

## Validation Results

All `168` checks in `gnc_validation all` pass with zero warnings (`ctest` total time `15.11 s`):

| Validation Suite | Measured Metrics | Result |
| :--- | :--- | :---: |
| Math & DARE (`86` checks) | `constexpr` Mat ops, $6\times 6$ inv/Chol $<10^{-12}$, `SO(3)` identities, DARE residuals $<10^{-12}$ | Pass |
| 6-DOF Physics (`37` checks) | Free-fall $<10^{-10}$, 10 s rigid-body $|\mathbf{L}|/KE/\mathbf{L}_I$ $<10^{-10}$, TVC sign/slope $<2\%$, throttle $\tau=0.08\text{ s}$ | Pass |
| 50-Seed ES-EKF (`8` checks) | $\text{NEES}_{15} = 14.155 \in [10.5, 21.0]$, $\text{NEES}_{\text{pos}} = 2.836 \in [2.1, 4.5]$, blackout RMS $= 0.252\text{ m}$, +2 s recovery RMS $= 0.240\text{ m}$ | Pass |
| Preset 1: Nominal Pad Hop | Touchdown radial $= 0.192\text{ m}$, speed $= 1.143\text{ m/s}$, tilt $= 0.811^\circ$, legs $= 100\%$, max DARE res $<10^{-10}$ | Pass |
| Preset 2: 60 m Crossrange Divert | Touchdown radial $= 0.100\text{ m}$, speed $= 1.080\text{ m/s}$, tilt $= 1.006^\circ$, legs $= 100\%$ | Pass |
| Preset 3: 16 m/s Wind Shear | Touchdown radial $= 0.724\text{ m}$, speed $= 0.828\text{ m/s}$, tilt $= 0.259^\circ$, legs $= 100\%$ | Pass |
| Preset 4: 5 s GPS Blackout | Touchdown radial $= 1.089\text{ m}$, speed $= 1.155\text{ m/s}$, tilt $= 1.010^\circ$, legs $= 100\%$ | Pass |

![3D Descent Trajectory and Timeline](docs/charts/trajectory_3d.png)
![ES-EKF Error Bounds, Gyro Bias, and NEES](docs/charts/ekf_covariance.png)

## 500-Run Paired Monte Carlo Campaign

Paired deterministic runs (`seed = 20260101`, byte-identical across repeated invocations) dispersing initial crossrange up to $60\text{ m}$, initial tilt up to $15^\circ$, entry vertical velocity $v_z \in [-55, -45]\text{ m/s}$, horizontal velocity $\pm 3\text{ m/s}$, mean wind up to $8\text{ m/s}$, discrete gusts up to $16\text{ m/s}$, turbulence scaling $0.5\text{–}1.5\times$, thrust scaling $\pm 3\%$, and a $20\%$ probability of a 5 s GPS blackout:

| Metric | Gain-Scheduled DARE LQR | Fixed-Gain PID ($K_p=2.5, K_i=0.25, K_d=1.3$) |
| :--- | :---: | :---: |
| Landed / Total Runs | **465 / 500 (93.00%)** | 153 / 500 (30.60%) |
| CEP50 (Radial Median) | **0.581 m** | 2.718 m |
| CEP90 | **1.365 m** | 4.104 m |
| CEP99 | **2.270 m** | 4.915 m |
| Mean / P95 Touchdown Speed | **1.167 / 2.028 m/s** | 2.281 / 2.895 m/s |
| Mean / P95 Touchdown Tilt | **1.434 / 3.451 deg** | 3.855 / 8.240 deg |
| Mean Propellant Used | 316.2 kg | 309.2 kg |
| Max DARE Riccati Residual | `3.77e-16` | — |

![500-Run Monte Carlo CEP Dispersion](docs/charts/monte_carlo_cep.png)
![DARE LQR vs. Fixed-Gain PID Comparison](docs/charts/lqr_vs_pid.png)

## Benchmarks (Intel Core i5-7200U, Windows 11, GCC 16.2 `-O3 -march=native`)

| Benchmark | Measured Value |
| :--- | :--- |
| `ctest` Full Validation Suite (`168` checks) | `15.03 s` test (`15.11 s` total) |
| 500 Paired Monte Carlo Runs (`1,000` flights, 4 threads) | `139.39 s` wall (`7.17 flights/s`, `24,686.2` sim-s) |
| Single-Thread Simulation Speed | `71.9x` realtime (`83.6x` on first warm run) |
| 400 Hz Flight Computer Cycle Latency | `20.24 us` / `2.5 ms` cycle (`0.81%` CPU budget) |
| Static Release Executable (`hopper_gnc.exe`) | `4,792,304` bytes (`4.57 MiB`) |
| Validation / Monte Carlo Executables | `315,401` bytes / `3,192,748` bytes |

## Engineering Limitations

- **Rigid-Body & Point-Contact Idealization:** Propellant slosh modes, structural bending flexibility, ground-effect plume impingement, and post-touchdown spring-damper leg rebound are not modeled; simulation terminates cleanly upon first leg/hull contact.
- **Pure ZEM/ZEV Sensitivity Under Extreme Dispersions:** The $7.0\%$ (`35/500`) LQR Monte Carlo anomalies occur when simultaneous $50\text{–}60\text{ m}$ crossrange offsets, $+3\%$ thrust dispersions, high entry downward speed, and severe gusts exhaust vertical-to-lateral thrust headroom before `FINAL_FLARE` blends horizontal acceleration to zero; an explicit convex MPC / slackened terminal divert trajectory planner would close the remaining $7\%$.
- **Fixed-Gain PID Rate-Limit Margin:** Because the TVC actuator is rate-limited at $22^\circ/\text{s}$, the baseline fixed PID ($K_d/K_p = 0.52\text{ s}$) loses phase margin under large off-nominal disturbances compared to gain-scheduled LQR ($K_2/K_1 \approx 1.53\text{ s}$).
- **Flat-Earth Constant Gravity & Static Atmosphere:** Suitable for suborbital hopper descents below $1\text{ km}$ AGL; orbital/high-Mach reentry requires WGS-84 gravity, Coriolis terms, and Mach-dependent aerodynamic tables.
