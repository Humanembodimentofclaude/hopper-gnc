#pragma once

#include "gnc/controller.hpp"
#include "gnc/es_ekf.hpp"
#include "gnc/guidance.hpp"
#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "physics/actuators.hpp"
#include "physics/vehicle.hpp"
#include "sensors/sensor_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace hg {

/// Flight computer strictly running at 400 Hz on SensorFrame inputs only.
class FlightComputer {
public:
    VehicleParams vehicle{};
    EsEkf ekf{};
    Guidance guidance{};
    ActuatorCmd last_cmd{};

    double mass_est{3000.0};
    double throttle_est{0.0};
    Vec3 omega_est_B{0.0, 0.0, 0.0};
    GuidanceOutput last_guidance{};
    std::array<Vec3, 24> predicted_arc{};

    // Unfiltered raw sensor pose for visual comparison against ES-EKF
    Vec3 raw_pos_I{0.0, 0.0, 0.0};
    Quat raw_q{Quat::identity()};
    bool has_raw_gps{false};
    bool has_raw_baro{false};

    void reset(
        const Vec3& p0_est,
        const Vec3& v0_est,
        const Quat& q0_est,
        double m0_est,
        const EkfConfig& ekf_cfg = EkfConfig{}) noexcept {
        ekf.cfg = ekf_cfg;
        ekf.reset(p0_est, v0_est, q0_est);
        guidance.reset();
        last_cmd = ActuatorCmd{};
        mass_est = std::clamp(m0_est, vehicle.dry_mass, vehicle.wet_mass());
        throttle_est = 0.0;
        omega_est_B = Vec3{0.0, 0.0, 0.0};
        last_guidance = GuidanceOutput{};
        raw_pos_I = p0_est;
        raw_q = q0_est.normalized();
        has_raw_gps = false;
        has_raw_baro = false;
        predicted_arc = guidance.predict_arc<24>(
            ekf.pos_I, ekf.vel_I, mass_est, 10.0, vehicle.g0, vehicle);
    }

    ActuatorCmd step_400hz(const SensorFrame& frame, Controller& controller) noexcept {
        if (!frame.imu.valid && frame.tick != 0ULL) {
            return last_cmd;
        }
        const double dt = frame.imu.valid ? frame.imu.dt : 0.0025;

        if (frame.imu.valid && frame.imu.dt > 0.0) {
            // Track throttle lag and propellant burn internally from commanded state only
            const double u_th = last_cmd.engine_on
                                    ? std::clamp(last_cmd.throttle, vehicle.throttle_min, 1.0)
                                    : 0.0;
            throttle_est += (u_th - throttle_est) * (1.0 - std::exp(-dt / vehicle.throttle_tau));
            const double T_est =
                (last_cmd.engine_on && mass_est > vehicle.dry_mass)
                    ? (throttle_est * vehicle.thrust_max)
                    : 0.0;
            const double mdot_est = -T_est / (vehicle.isp * vehicle.g0);
            mass_est = std::max(vehicle.dry_mass, mass_est + mdot_est * dt);

            // Update raw uncompensated sensor ghost state
            raw_q = propagate(raw_q, frame.imu.gyro_B, dt);
            ekf.predict(frame.imu, vehicle.g0);
            omega_est_B = frame.imu.gyro_B - ekf.b_g;
        }

        const double T_est_cur =
            (last_cmd.engine_on && mass_est > vehicle.dry_mass)
                ? (throttle_est * vehicle.thrust_max)
                : 0.0;

        if (frame.baro.valid) {
            raw_pos_I[2] = frame.baro.altitude_z;
            has_raw_baro = true;
            ekf.update_baro(frame.baro);
        }
        if (frame.radar.valid) {
            ekf.update_radar(frame.radar, vehicle.z_nozzle - vehicle.z_cg(mass_est));
        }
        if (frame.gps.valid) {
            raw_pos_I[0] = frame.gps.pos_I[0];
            raw_pos_I[1] = frame.gps.pos_I[1];
            if (!has_raw_baro) {
                raw_pos_I[2] = frame.gps.pos_I[2];
            }
            has_raw_gps = true;
            ekf.update_gps(frame.gps);
        }

        last_guidance = guidance.update(
            ekf.pos_I, ekf.vel_I, mass_est, frame.leg_contact, vehicle);

        if (last_guidance.engine_on) {
            predicted_arc = guidance.predict_arc<24>(
                ekf.pos_I, ekf.vel_I, mass_est, last_guidance.t_go, vehicle.g0, vehicle);
        } else {
            predicted_arc = guidance.predict_arc<24>(
                ekf.pos_I, ekf.vel_I, mass_est, std::max(last_guidance.t_go, 1.0), vehicle.g0, vehicle);
        }

        ControllerContext ctx{};
        ctx.pos_est_I = ekf.pos_I;
        ctx.vel_est_I = ekf.vel_I;
        ctx.q_est = ekf.q;
        ctx.omega_est_B = omega_est_B;
        ctx.mass_est = mass_est;
        ctx.thrust_est = T_est_cur;
        ctx.a_cmd_I = last_guidance.a_cmd_I;
        ctx.engine_on = last_guidance.engine_on;
        ctx.legs_deploy = last_guidance.legs_deploy;
        ctx.dt = dt;

        last_cmd = controller.compute(ctx, vehicle);
        return last_cmd;
    }
};

}  // namespace hg
