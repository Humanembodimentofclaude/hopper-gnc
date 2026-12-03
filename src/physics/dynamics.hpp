#pragma once

#define HG_DYNAMICS_HPP 1

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "physics/actuators.hpp"
#include "physics/environment.hpp"
#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hg {

inline constexpr double kTick = 0.0005;

struct SimClock {
    uint64_t tick{0};

    double time() const noexcept {
        return static_cast<double>(tick) * kTick;
    }

    void advance(uint64_t ticks = 1) noexcept {
        tick += ticks;
    }

    void reset() noexcept {
        tick = 0;
    }
};

struct RigidBodyState {
    Vec3 pos_I{0.0, 0.0, 0.0};
    Vec3 vel_I{0.0, 0.0, 0.0};
    Quat q{Quat::identity()};
    Vec3 omega_B{0.0, 0.0, 0.0};
    double mass{3000.0};
    ActuatorState act{};
};

struct ImuIncrements {
    Vec3 dv_B{0.0, 0.0, 0.0};
    Vec3 dtheta_B{0.0, 0.0, 0.0};
    double dt{0.0};
};

namespace detail {

struct DynamicsDeriv {
    Vec3 pos_dot_I{};
    Vec3 vel_dot_I{};
    Quat q_dot{};
    Vec3 omega_dot_B{};
    double mass_dot{0.0};
    ActuatorDeriv act_dot{};
    Vec3 spec_force_B{};
    Vec3 omega_B{};
};

struct DynamicsWorkState {
    RigidBodyState rb{};
    Vec3 dv_acc{};
    Vec3 dth_acc{};
};

inline DynamicsWorkState add_scaled(
    const DynamicsWorkState& base,
    const DynamicsDeriv& k,
    double scale) noexcept {
    DynamicsWorkState out = base;
    out.rb.pos_I += k.pos_dot_I * scale;
    out.rb.vel_I += k.vel_dot_I * scale;
    out.rb.q.w += k.q_dot.w * scale;
    out.rb.q.x += k.q_dot.x * scale;
    out.rb.q.y += k.q_dot.y * scale;
    out.rb.q.z += k.q_dot.z * scale;
    out.rb.omega_B += k.omega_dot_B * scale;
    out.rb.mass += k.mass_dot * scale;
    out.rb.act.gimbal_x += k.act_dot.gimbal_x * scale;
    out.rb.act.gimbal_xdot += k.act_dot.gimbal_xdot * scale;
    out.rb.act.gimbal_y += k.act_dot.gimbal_y * scale;
    out.rb.act.gimbal_ydot += k.act_dot.gimbal_ydot * scale;
    out.rb.act.throttle += k.act_dot.throttle * scale;
    out.rb.act.leg_deploy += k.act_dot.leg_deploy * scale;
    out.dv_acc += k.spec_force_B * scale;
    out.dth_acc += k.omega_B * scale;
    return out;
}

}  // namespace detail

/// 6-DOF rigid-body rocket dynamics integrated via 4th-order Runge-Kutta.
class Dynamics {
public:
    VehicleParams vehicle{};
    Environment env{};
    RigidBodyState state{};
    double sim_time{0.0};

    void reset(const RigidBodyState& initial_state) noexcept {
        state = initial_state;
        state.q = state.q.normalized();
        state.mass = std::clamp(state.mass, vehicle.dry_mass, vehicle.wet_mass());
        clamp_actuator_state(state.act, vehicle);
        dv_acc_ = Vec3{0.0, 0.0, 0.0};
        dth_acc_ = Vec3{0.0, 0.0, 0.0};
        dt_acc_ = 0.0;
        sim_time = 0.0;
    }

    void step(const ActuatorCmd& cmd, double h) noexcept {
        if (h <= 0.0 || h > 0.001 + 1e-12) {
            return;
        }
        const double speed_hint = norm(state.vel_I) + norm(env.mean_wind_I);
        env.advance_turbulence(h, speed_hint);

        const detail::DynamicsWorkState y0{state, dv_acc_, dth_acc_};
        const detail::DynamicsDeriv k1 = eval_deriv(y0, cmd, sim_time);
        const detail::DynamicsDeriv k2 = eval_deriv(detail::add_scaled(y0, k1, 0.5 * h), cmd, sim_time + 0.5 * h);
        const detail::DynamicsDeriv k3 = eval_deriv(detail::add_scaled(y0, k2, 0.5 * h), cmd, sim_time + 0.5 * h);
        const detail::DynamicsDeriv k4 = eval_deriv(detail::add_scaled(y0, k3, h), cmd, sim_time + h);

        const double h6 = h / 6.0;
        state.pos_I += (k1.pos_dot_I + 2.0 * k2.pos_dot_I + 2.0 * k3.pos_dot_I + k4.pos_dot_I) * h6;
        state.vel_I += (k1.vel_dot_I + 2.0 * k2.vel_dot_I + 2.0 * k3.vel_dot_I + k4.vel_dot_I) * h6;
        state.q.w += (k1.q_dot.w + 2.0 * k2.q_dot.w + 2.0 * k3.q_dot.w + k4.q_dot.w) * h6;
        state.q.x += (k1.q_dot.x + 2.0 * k2.q_dot.x + 2.0 * k3.q_dot.x + k4.q_dot.x) * h6;
        state.q.y += (k1.q_dot.y + 2.0 * k2.q_dot.y + 2.0 * k3.q_dot.y + k4.q_dot.y) * h6;
        state.q.z += (k1.q_dot.z + 2.0 * k2.q_dot.z + 2.0 * k3.q_dot.z + k4.q_dot.z) * h6;
        state.q = state.q.normalized();

        state.omega_B += (k1.omega_dot_B + 2.0 * k2.omega_dot_B + 2.0 * k3.omega_dot_B + k4.omega_dot_B) * h6;
        state.mass = std::clamp(
            state.mass + (k1.mass_dot + 2.0 * k2.mass_dot + 2.0 * k3.mass_dot + k4.mass_dot) * h6,
            vehicle.dry_mass,
            vehicle.wet_mass());

        state.act.gimbal_x += (k1.act_dot.gimbal_x + 2.0 * k2.act_dot.gimbal_x + 2.0 * k3.act_dot.gimbal_x + k4.act_dot.gimbal_x) * h6;
        state.act.gimbal_xdot += (k1.act_dot.gimbal_xdot + 2.0 * k2.act_dot.gimbal_xdot + 2.0 * k3.act_dot.gimbal_xdot + k4.act_dot.gimbal_xdot) * h6;
        state.act.gimbal_y += (k1.act_dot.gimbal_y + 2.0 * k2.act_dot.gimbal_y + 2.0 * k3.act_dot.gimbal_y + k4.act_dot.gimbal_y) * h6;
        state.act.gimbal_ydot += (k1.act_dot.gimbal_ydot + 2.0 * k2.act_dot.gimbal_ydot + 2.0 * k3.act_dot.gimbal_ydot + k4.act_dot.gimbal_ydot) * h6;
        state.act.throttle += (k1.act_dot.throttle + 2.0 * k2.act_dot.throttle + 2.0 * k3.act_dot.throttle + k4.act_dot.throttle) * h6;
        state.act.leg_deploy += (k1.act_dot.leg_deploy + 2.0 * k2.act_dot.leg_deploy + 2.0 * k3.act_dot.leg_deploy + k4.act_dot.leg_deploy) * h6;
        clamp_actuator_state(state.act, vehicle);

        const Vec3 tau_rcs = clamp_rcs_torque(cmd.rcs_torque_B, vehicle);
        state.act.rcs_impulse += (std::abs(tau_rcs[0]) + std::abs(tau_rcs[1]) + std::abs(tau_rcs[2])) * h;

        dv_acc_ += (k1.spec_force_B + 2.0 * k2.spec_force_B + 2.0 * k3.spec_force_B + k4.spec_force_B) * h6;
        dth_acc_ += (k1.omega_B + 2.0 * k2.omega_B + 2.0 * k3.omega_B + k4.omega_B) * h6;
        dt_acc_ += h;
        sim_time += h;
    }

    /// Consumes and resets accumulated specific-force and gyro increments since last IMU read.
    ImuIncrements take_imu_increments() noexcept {
        const ImuIncrements out{dv_acc_, dth_acc_, dt_acc_};
        dv_acc_ = Vec3{0.0, 0.0, 0.0};
        dth_acc_ = Vec3{0.0, 0.0, 0.0};
        dt_acc_ = 0.0;
        return out;
    }

    /// Instantaneous thrust magnitude [N].
    double current_thrust(const ActuatorCmd& cmd) const noexcept {
        if (!cmd.engine_on || state.mass <= vehicle.dry_mass) {
            return 0.0;
        }
        return std::clamp(state.act.throttle, 0.0, 1.0) * vehicle.thrust_max * vehicle.thrust_scale;
    }

private:
    Vec3 dv_acc_{0.0, 0.0, 0.0};
    Vec3 dth_acc_{0.0, 0.0, 0.0};
    double dt_acc_{0.0};

    detail::DynamicsDeriv eval_deriv(
        const detail::DynamicsWorkState& ws,
        const ActuatorCmd& cmd,
        double t) const noexcept {
        detail::DynamicsDeriv d{};
        const RigidBodyState& s = ws.rb;
        const double m = std::max(s.mass, vehicle.dry_mass);
        const Quat q_unit = s.q.normalized();
        const Mat3 R = R_IB(q_unit);

        const double zcg = vehicle.z_cg(m);
        const Mat3 I_mat = vehicle.inertia(m);
        const Mat3 I_inv = diag(Vec3{1.0 / I_mat(0, 0), 1.0 / I_mat(1, 1), 1.0 / I_mat(2, 2)});

        // TVC thrust & moment
        const bool has_prop = (m > vehicle.dry_mass + 1e-9);
        const double throttle = std::clamp(s.act.throttle, 0.0, 1.0);
        const double T = (cmd.engine_on && has_prop)
                             ? (throttle * vehicle.thrust_max * vehicle.thrust_scale)
                             : 0.0;
        const double a = std::clamp(s.act.gimbal_x, -vehicle.gimbal_max, vehicle.gimbal_max);
        const double b = std::clamp(s.act.gimbal_y, -vehicle.gimbal_max, vehicle.gimbal_max);
        const Vec3 u_tvc{
            std::sin(b) * std::cos(a),
            -std::sin(a),
            std::cos(b) * std::cos(a)
        };
        const Vec3 F_tvc_B = u_tvc * T;
        const double L = vehicle.z_nozzle - zcg;
        const Vec3 r_nozzle_B{0.0, 0.0, L};
        const Vec3 tau_tvc_B = cross(r_nozzle_B, F_tvc_B);

        // Aerodynamics
        const AeroOutput aero = env.compute_aero(s.pos_I, s.vel_I, q_unit, s.omega_B, m, t, vehicle);

        // RCS
        const Vec3 tau_rcs_B = clamp_rcs_torque(cmd.rcs_torque_B, vehicle);

        // Translational equations
        const Vec3 F_total_B = F_tvc_B + aero.force_B;
        const Vec3 f_spec_B = F_total_B / m;
        d.pos_dot_I = s.vel_I;
        d.vel_dot_I = R * f_spec_B + Vec3{0.0, 0.0, -env.gravity};

        // Rotational equations
        const Quat omega_q{0.0, s.omega_B[0], s.omega_B[1], s.omega_B[2]};
        const Quat q_half = q_unit * omega_q;
        d.q_dot = Quat{0.5 * q_half.w, 0.5 * q_half.x, 0.5 * q_half.y, 0.5 * q_half.z};

        const Vec3 I_omega = I_mat * s.omega_B;
        const Vec3 tau_total_B = tau_tvc_B + aero.torque_B + tau_rcs_B;
        d.omega_dot_B = I_inv * (tau_total_B - cross(s.omega_B, I_omega));

        // Propellant mass depletion
        d.mass_dot = (T > 0.0 && has_prop) ? (-T / (vehicle.isp * vehicle.g0)) : 0.0;

        // Actuators & IMU accumulators
        d.act_dot = compute_actuator_deriv(s.act, cmd, vehicle);
        d.spec_force_B = f_spec_B;
        d.omega_B = s.omega_B;
        return d;
    }
};

}  // namespace hg
