#pragma once

#include "gnc/controller.hpp"
#include "gnc/flight_computer.hpp"
#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"
#include "physics/dynamics.hpp"
#include "sensors/sensor_suite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hg {

struct ScenarioConfig {
    std::string name{"Nominal Pad Hop"};
    uint64_t seed{20260101ULL};
    RigidBodyState initial_state{};
    double thrust_scale{1.0};
    Vec3 mean_wind_I{0.0, 0.0, 0.0};
    double shear_ref_alt{0.0};
    double turb_sigma_u{0.4};
    double turb_sigma_v{0.4};
    double turb_sigma_w{0.2};
    std::vector<WindGust> gusts{};
    double gps_blackout_start{-1.0};
    double gps_blackout_duration{0.0};
    double max_time{45.0};
    EkfConfig ekf_cfg{};
};

struct TelemetryRow {
    double time{0.0};
    Vec3 pos_I{};
    Vec3 vel_I{};
    Quat q{Quat::identity()};
    Vec3 omega_B{};
    double mass{3000.0};
    double thrust{0.0};
    double gimbal_x{0.0};
    double gimbal_y{0.0};
    double leg_deploy{0.0};
    double rcs_impulse{0.0};

    Vec3 pos_est_I{};
    Vec3 vel_est_I{};
    Quat q_est{Quat::identity()};
    Vec3 b_a_est{};
    Vec3 b_g_est{};
    Vec3 p_std{};
    Vec3 v_std{};
    Vec3 th_std{};

    Vec3 raw_pos_I{};
    Quat raw_q{Quat::identity()};

    GuidanceMode mode{GuidanceMode::COAST_DESCENT};
    bool gps_blackout{false};
    Vec3 wind_I{};
    double pos_err{0.0};
    double att_err_deg{0.0};
    double nees_15{0.0};
    double nees_3{0.0};
};

struct SimResult {
    bool landed{false};
    bool crashed{false};
    bool timed_out{false};
    bool monotonic_phases{true};
    double flight_time{0.0};
    double radial_error{0.0};
    double touchdown_speed{0.0};
    double touchdown_vz{0.0};
    double touchdown_tilt_deg{0.0};
    double prop_used{0.0};
    double prop_remaining{0.0};
    double leg_deploy_at_end{0.0};
    double rcs_impulse{0.0};
    double max_pos_est_err{0.0};
    double max_att_est_err_deg{0.0};
    uint64_t control_cycles{0};
    GuidanceMode final_mode{GuidanceMode::COAST_DESCENT};
};

inline ScenarioConfig make_preset(int preset_id) {
    ScenarioConfig cfg{};
    cfg.initial_state.mass = 3000.0;
    cfg.initial_state.q = Quat::identity();
    cfg.initial_state.omega_B = Vec3{0.0, 0.0, 0.0};

    switch (preset_id) {
        case 1:  // Nominal Pad Hop
            cfg.name = "Preset 1: Nominal Pad Hop";
            cfg.seed = 20260101ULL;
            cfg.initial_state.pos_I = Vec3{0.0, 0.0, 560.0};
            cfg.initial_state.vel_I = Vec3{0.0, 0.0, -45.0};
            cfg.mean_wind_I = Vec3{0.0, 0.0, 0.0};
            cfg.turb_sigma_u = 0.4;
            cfg.turb_sigma_v = 0.4;
            cfg.turb_sigma_w = 0.2;
            break;

        case 2:  // 60 m Crossrange Divert
            cfg.name = "Preset 2: 60 m Crossrange Divert";
            cfg.seed = 20260202ULL;
            cfg.initial_state.pos_I = Vec3{48.0, -36.0, 620.0};  // 60.0 m radial
            cfg.initial_state.vel_I = Vec3{-3.0, 2.0, -46.0};
            cfg.initial_state.q = from_euler_zyx(0.05, -0.10, 0.08);
            cfg.mean_wind_I = Vec3{3.5, -2.0, 0.0};
            cfg.turb_sigma_u = 0.8;
            cfg.turb_sigma_v = 0.8;
            cfg.turb_sigma_w = 0.4;
            break;

        case 3:  // 16 m/s Wind Shear
            cfg.name = "Preset 3: 16 m/s Wind Shear";
            cfg.seed = 20260303ULL;
            cfg.initial_state.pos_I = Vec3{18.0, -12.0, 620.0};
            cfg.initial_state.vel_I = Vec3{-1.0, 1.0, -46.0};
            cfg.initial_state.q = from_euler_zyx(0.0, 0.05, -0.04);
            cfg.mean_wind_I = Vec3{7.5, -3.5, 0.0};
            cfg.shear_ref_alt = 120.0;
            cfg.turb_sigma_u = 1.2;
            cfg.turb_sigma_v = 1.2;
            cfg.turb_sigma_w = 0.6;
            cfg.gusts.push_back(WindGust{7.0, 5.0, Vec3{14.0, 7.74596669, 0.0}});  // 16.0 m/s peak
            break;

        case 4:  // 5 s GPS Blackout
        default:
            cfg.name = "Preset 4: 5 s GPS Blackout";
            cfg.seed = 20260404ULL;
            cfg.initial_state.pos_I = Vec3{22.0, 16.0, 620.0};
            cfg.initial_state.vel_I = Vec3{-3.0, -2.5, -46.0};
            cfg.initial_state.q = from_euler_zyx(-0.04, 0.06, -0.05);
            cfg.mean_wind_I = Vec3{4.0, -2.5, 0.0};
            cfg.turb_sigma_u = 0.8;
            cfg.turb_sigma_v = 0.8;
            cfg.turb_sigma_w = 0.4;
            cfg.gps_blackout_start = 7.0;
            cfg.gps_blackout_duration = 5.0;
            break;
    }
    return cfg;
}

/// Stateful 0.5 ms tick closed-loop simulation harness shared across validation, MC, and UI.
class SimSession {
public:
    ScenarioConfig config{};
    Dynamics dyn{};
    SensorSuite sensors{};
    FlightComputer fc{};
    SimClock clock{};
    ActuatorCmd current_cmd{};

    bool finished{false};
    bool landed{false};
    bool crashed{false};
    bool timed_out{false};
    bool monotonic_phases{true};
    GuidanceMode peak_mode{GuidanceMode::COAST_DESCENT};
    uint64_t control_cycles{0};
    double max_pos_est_err{0.0};
    double max_att_est_err_deg{0.0};

    double manual_blackout_until{-1.0};

    void reset(const ScenarioConfig& cfg, Controller& controller) noexcept {
        config = cfg;
        clock.reset();
        controller.reset();

        dyn.vehicle = VehicleParams{};
        dyn.vehicle.thrust_scale = cfg.thrust_scale;
        dyn.env = Environment{};
        dyn.env.aero_enabled = true;
        dyn.env.mean_wind_I = cfg.mean_wind_I;
        dyn.env.shear_ref_alt = cfg.shear_ref_alt;
        dyn.env.turb_sigma_u = cfg.turb_sigma_u;
        dyn.env.turb_sigma_v = cfg.turb_sigma_v;
        dyn.env.turb_sigma_w = cfg.turb_sigma_w;
        dyn.env.gusts = cfg.gusts;
        dyn.env.seed(Rng::fork(cfg.seed, 10ULL).next_u64());
        dyn.reset(cfg.initial_state);

        sensors = SensorSuite{};
        sensors.reset(Rng::fork(cfg.seed, 20ULL).next_u64());

        Rng init_rng = Rng::fork(cfg.seed, 30ULL);
        const Vec3 p0_est = cfg.initial_state.pos_I + Vec3{
            init_rng.normal(0.0, 1.5),
            init_rng.normal(0.0, 1.5),
            init_rng.normal(0.0, 1.5)
        };
        const Vec3 v0_est = cfg.initial_state.vel_I + Vec3{
            init_rng.normal(0.0, 0.12),
            init_rng.normal(0.0, 0.12),
            init_rng.normal(0.0, 0.12)
        };
        const Vec3 th0_err{
            init_rng.normal(0.0, 0.008),
            init_rng.normal(0.0, 0.008),
            init_rng.normal(0.0, 0.008)
        };
        const Quat q0_est = inject(cfg.initial_state.q, th0_err);

        fc.vehicle = VehicleParams{};  // Nominal vehicle params without truth thrust_scale perturbation
        fc.reset(p0_est, v0_est, q0_est, cfg.initial_state.mass, cfg.ekf_cfg);

        finished = false;
        landed = false;
        crashed = false;
        timed_out = false;
        monotonic_phases = true;
        peak_mode = GuidanceMode::COAST_DESCENT;
        control_cycles = 0;
        max_pos_est_err = 0.0;
        max_att_est_err_deg = 0.0;
        manual_blackout_until = -1.0;
        current_cmd = ActuatorCmd{};

        // Initial 0-tick sensor/guidance cycle
        run_gnc_if_due(controller, false);
    }

    bool is_gps_blackout() const noexcept {
        const double t = clock.time();
        const bool cfg_blackout =
            (config.gps_blackout_duration > 0.0 &&
             t >= config.gps_blackout_start &&
             t < config.gps_blackout_start + config.gps_blackout_duration);
        const bool manual_blackout = (t < manual_blackout_until);
        return cfg_blackout || manual_blackout;
    }

    void trigger_gust(double duration, const Vec3& peak_vel_I) {
        dyn.env.add_gust(clock.time(), duration, peak_vel_I);
    }

    void trigger_gps_blackout(double duration) noexcept {
        manual_blackout_until = std::max(manual_blackout_until, clock.time() + duration);
    }

    /// Advances exactly one 0.5 ms simulation tick. Returns true if a 50 Hz telemetry sample is ready.
    bool step_tick(Controller& controller) noexcept {
        if (finished) {
            return false;
        }

        dyn.step(current_cmd, kTick);
        clock.advance(1ULL);

        const bool legs_hit = dyn.vehicle.leg_contact_any(
            dyn.state.pos_I, dyn.state.q, dyn.state.mass, dyn.state.act.leg_deploy);
        const bool ground_hit = dyn.vehicle.ground_contact_any(
            dyn.state.pos_I, dyn.state.q, dyn.state.mass, dyn.state.act.leg_deploy);

        if ((clock.tick % 5ULL) == 0ULL) {
            run_gnc_if_due(controller, legs_hit);
        }

        if (legs_hit || ground_hit) {
            if (fc.guidance.mode != GuidanceMode::TOUCHDOWN) {
                if (static_cast<int>(GuidanceMode::TOUCHDOWN) < static_cast<int>(peak_mode)) {
                    monotonic_phases = false;
                }
                fc.guidance.mode = GuidanceMode::TOUCHDOWN;
                fc.last_guidance.mode = GuidanceMode::TOUCHDOWN;
                fc.last_guidance.engine_on = false;
                current_cmd.engine_on = false;
                current_cmd.throttle = 0.0;
                peak_mode = GuidanceMode::TOUCHDOWN;
            }
            evaluate_contact(legs_hit);
            finished = true;
            return true;
        }

        if (clock.time() >= config.max_time) {
            timed_out = true;
            crashed = true;
            finished = true;
            return true;
        }

        return (clock.tick % 40ULL) == 0ULL;
    }

    TelemetryRow snapshot_telemetry() const noexcept {
        TelemetryRow row{};
        row.time = clock.time();
        row.pos_I = dyn.state.pos_I;
        row.vel_I = dyn.state.vel_I;
        row.q = dyn.state.q;
        row.omega_B = dyn.state.omega_B;
        row.mass = dyn.state.mass;
        row.thrust = dyn.current_thrust(current_cmd);
        row.gimbal_x = dyn.state.act.gimbal_x;
        row.gimbal_y = dyn.state.act.gimbal_y;
        row.leg_deploy = dyn.state.act.leg_deploy;
        row.rcs_impulse = dyn.state.act.rcs_impulse;

        row.pos_est_I = fc.ekf.pos_I;
        row.vel_est_I = fc.ekf.vel_I;
        row.q_est = fc.ekf.q;
        row.b_a_est = fc.ekf.b_a;
        row.b_g_est = fc.ekf.b_g;
        for (size_t i = 0; i < 3; ++i) {
            row.p_std[i] = std::sqrt(std::max(0.0, fc.ekf.P(i, i)));
            row.v_std[i] = std::sqrt(std::max(0.0, fc.ekf.P(i + 3, i + 3)));
            row.th_std[i] = std::sqrt(std::max(0.0, fc.ekf.P(i + 6, i + 6)));
        }

        row.raw_pos_I = fc.raw_pos_I;
        row.raw_q = fc.raw_q;
        row.mode = fc.guidance.mode;
        row.gps_blackout = is_gps_blackout();
        row.wind_I = dyn.env.wind_I(dyn.state.pos_I[2], row.time);
        row.pos_err = norm(fc.ekf.pos_I - dyn.state.pos_I);
        row.att_err_deg = norm(rotation_error(fc.ekf.q, dyn.state.q)) * (180.0 / kPi);
        row.nees_15 = fc.ekf.nees_15(
            dyn.state.pos_I, dyn.state.vel_I, dyn.state.q,
            sensors.true_accel_bias, sensors.true_gyro_bias);
        row.nees_3 = fc.ekf.nees_pos(dyn.state.pos_I);
        return row;
    }

    SimResult summary() const noexcept {
        SimResult res{};
        res.landed = landed;
        res.crashed = crashed;
        res.timed_out = timed_out;
        res.monotonic_phases = monotonic_phases;
        res.flight_time = clock.time();
        res.radial_error = std::hypot(dyn.state.pos_I[0], dyn.state.pos_I[1]);
        res.touchdown_speed = norm(dyn.state.vel_I);
        res.touchdown_vz = dyn.state.vel_I[2];
        res.touchdown_tilt_deg = tilt_angle(dyn.state.q) * (180.0 / kPi);
        res.prop_used = config.initial_state.mass - dyn.state.mass;
        res.prop_remaining = std::max(0.0, dyn.state.mass - dyn.vehicle.dry_mass);
        res.leg_deploy_at_end = dyn.state.act.leg_deploy;
        res.rcs_impulse = dyn.state.act.rcs_impulse;
        res.max_pos_est_err = max_pos_est_err;
        res.max_att_est_err_deg = max_att_est_err_deg;
        res.control_cycles = control_cycles;
        res.final_mode = fc.guidance.mode;
        return res;
    }

private:
    void run_gnc_if_due(Controller& controller, bool force_leg_contact) noexcept {
        const ImuIncrements inc =
            (clock.tick == 0ULL) ? ImuIncrements{Vec3{}, Vec3{}, 0.0} : dyn.take_imu_increments();
        SensorFrame frame = sensors.sample(
            clock.tick,
            clock.time(),
            dyn.state.pos_I,
            dyn.state.vel_I,
            dyn.state.q,
            dyn.state.mass,
            dyn.state.act.leg_deploy,
            dyn.state.act.throttle,
            inc.dv_B,
            inc.dtheta_B,
            inc.dt,
            is_gps_blackout(),
            dyn.vehicle);
        if (force_leg_contact && dyn.state.act.leg_deploy > 0.5) {
            frame.leg_contact = true;
        }

        const GuidanceMode prev_mode = fc.guidance.mode;
        current_cmd = fc.step_400hz(frame, controller);
        if (static_cast<int>(fc.guidance.mode) < static_cast<int>(prev_mode) ||
            static_cast<int>(fc.guidance.mode) < static_cast<int>(peak_mode)) {
            monotonic_phases = false;
        }
        peak_mode = std::max(peak_mode, fc.guidance.mode);
        ++control_cycles;

        const double pos_err = norm(fc.ekf.pos_I - dyn.state.pos_I);
        const double att_err_deg = norm(rotation_error(fc.ekf.q, dyn.state.q)) * (180.0 / kPi);
        max_pos_est_err = std::max(max_pos_est_err, pos_err);
        max_att_est_err_deg = std::max(max_att_est_err_deg, att_err_deg);
    }

    void evaluate_contact(bool legs_hit) noexcept {
        const double radial = std::hypot(dyn.state.pos_I[0], dyn.state.pos_I[1]);
        const double speed = norm(dyn.state.vel_I);
        const double tilt_deg = tilt_angle(dyn.state.q) * (180.0 / kPi);
        const bool legs_ready = (dyn.state.act.leg_deploy > 0.99);

        landed = legs_hit && legs_ready &&
                 (radial < 5.0) &&
                 (speed < 3.0) &&
                 (std::abs(dyn.state.vel_I[2]) < 3.0) &&
                 (tilt_deg < 10.0);
        crashed = !landed;
    }
};

template <typename Callback>
inline SimResult run_simulation(
    const ScenarioConfig& cfg,
    Controller& controller,
    Callback&& on_telemetry_50hz) {
    SimSession sim;
    sim.reset(cfg, controller);
    on_telemetry_50hz(sim.snapshot_telemetry());

    while (!sim.finished) {
        if (sim.step_tick(controller)) {
            on_telemetry_50hz(sim.snapshot_telemetry());
        }
    }
    return sim.summary();
}

inline SimResult run_simulation(const ScenarioConfig& cfg, Controller& controller) {
    return run_simulation(cfg, controller, [](const TelemetryRow&) {});
}

}  // namespace hg
