#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "physics/actuators.hpp"
#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace hg {

struct ControllerContext {
    Vec3 pos_est_I{0.0, 0.0, 0.0};
    Vec3 vel_est_I{0.0, 0.0, 0.0};
    Quat q_est{Quat::identity()};
    Vec3 omega_est_B{0.0, 0.0, 0.0};
    double mass_est{3000.0};
    double thrust_est{0.0};
    Vec3 a_cmd_I{0.0, 0.0, 9.80665};
    bool engine_on{false};
    bool legs_deploy{false};
    double dt{0.0025};
};

/// Computes desired upright-yaw-aligned attitude quaternion whose +Z_b points along a_cmd_I.
inline Quat desired_attitude_from_accel(const Vec3& a_cmd_I) noexcept {
    const double n = norm(a_cmd_I);
    if (n < 1e-6) {
        return Quat::identity();
    }
    const Vec3 z_des = a_cmd_I / n;
    const Vec3 z_up{0.0, 0.0, 1.0};
    const Vec3 axis = cross(z_up, z_des);
    const double sin_th = norm(axis);
    const double cos_th = std::clamp(dot(z_up, z_des), -1.0, 1.0);
    if (sin_th < 1e-12) {
        if (cos_th >= 0.0) {
            return Quat::identity();
        }
        return Quat::from_axis_angle(Vec3{1.0, 0.0, 0.0}, kPi);
    }
    const double angle = std::atan2(sin_th, cos_th);
    return Quat::from_axis_angle(axis, angle);
}

class Controller {
public:
    virtual ~Controller() = default;
    virtual void reset() noexcept = 0;
    virtual ActuatorCmd compute(const ControllerContext& ctx, const VehicleParams& vp) noexcept = 0;
    virtual const char* name() const noexcept = 0;
};

/// Gain-scheduled discrete LQR attitude controller backed by DARE synthesis at 400 Hz.
class LQRController final : public Controller {
public:
    void reset() noexcept override {
        tvc_initialized_ = false;
        rcs_initialized_ = false;
        k_tvc_last_ = 0.0;
        It_last_ = 0.0;
        Izz_last_ = 0.0;
        last_tvc_res_ = 0.0;
        last_rcs_t_res_ = 0.0;
        last_rcs_roll_res_ = 0.0;
        max_dare_res_ = 0.0;
    }

    const char* name() const noexcept override {
        return "LQR";
    }

    ActuatorCmd compute(const ControllerContext& ctx, const VehicleParams& vp) noexcept override {
        ActuatorCmd cmd{};
        cmd.engine_on = ctx.engine_on;
        cmd.legs_deploy = ctx.legs_deploy;

        const Mat3 I_mat = vp.inertia(ctx.mass_est);
        const double It = I_mat(0, 0);
        const double Izz = I_mat(2, 2);
        const double L = vp.z_nozzle - vp.z_cg(ctx.mass_est);

        update_rcs_gains(It, Izz, ctx.dt);

        const Quat q_des = ctx.engine_on ? desired_attitude_from_accel(ctx.a_cmd_I) : Quat::identity();
        const Vec3 err_B = rotation_error(q_des, ctx.q_est);

        // Roll axis always regulated by RCS
        const Mat<2, 1> x_roll{err_B[2], ctx.omega_est_B[2]};
        const double u_roll = -(K_rcs_roll_ * x_roll)(0, 0);
        cmd.rcs_torque_B[2] = std::clamp(u_roll, -vp.rcs_max_torque, vp.rcs_max_torque);

        if (ctx.engine_on) {
            const double T_mag_des = ctx.mass_est * norm(ctx.a_cmd_I);
            cmd.throttle = std::clamp(T_mag_des / (vp.thrust_max * vp.thrust_scale),
                                      vp.throttle_min, 1.0);

            const double T_eff = std::max(ctx.thrust_est, vp.throttle_min * vp.thrust_max);
            const double k_tvc = (L * T_eff) / It;
            update_tvc_gain(k_tvc, ctx.dt);

            const Mat<2, 1> x_pitch{err_B[0], ctx.omega_est_B[0]};
            const Mat<2, 1> x_yaw{err_B[1], ctx.omega_est_B[1]};
            const double gx = -(K_tvc_ * x_pitch)(0, 0);
            const double gy = -(K_tvc_ * x_yaw)(0, 0);
            cmd.gimbal_x = std::clamp(gx, -vp.gimbal_max, vp.gimbal_max);
            cmd.gimbal_y = std::clamp(gy, -vp.gimbal_max, vp.gimbal_max);
        } else {
            cmd.throttle = 0.0;
            cmd.gimbal_x = 0.0;
            cmd.gimbal_y = 0.0;

            const Mat<2, 1> x_pitch{err_B[0], ctx.omega_est_B[0]};
            const Mat<2, 1> x_yaw{err_B[1], ctx.omega_est_B[1]};
            cmd.rcs_torque_B[0] = std::clamp(-(K_rcs_t_ * x_pitch)(0, 0),
                                             -vp.rcs_max_torque, vp.rcs_max_torque);
            cmd.rcs_torque_B[1] = std::clamp(-(K_rcs_t_ * x_yaw)(0, 0),
                                             -vp.rcs_max_torque, vp.rcs_max_torque);
        }

        return cmd;
    }

    double max_dare_residual() const noexcept {
        return max_dare_res_;
    }

    double last_tvc_residual() const noexcept {
        return last_tvc_res_;
    }

    Mat<1, 2> tvc_gain() const noexcept {
        return K_tvc_;
    }

private:
    bool tvc_initialized_{false};
    bool rcs_initialized_{false};
    double k_tvc_last_{0.0};
    double It_last_{0.0};
    double Izz_last_{0.0};
    Mat<1, 2> K_tvc_{};
    Mat<1, 2> K_rcs_t_{};
    Mat<1, 2> K_rcs_roll_{};
    double last_tvc_res_{0.0};
    double last_rcs_t_res_{0.0};
    double last_rcs_roll_res_{0.0};
    double max_dare_res_{0.0};

    static DareResult<2, 1> solve_double_integrator(
        double k,
        double dt,
        double q_pos,
        double q_vel,
        double r_val) noexcept {
        const Mat<2, 2> A{1.0, dt, 0.0, 1.0};
        const Mat<2, 1> B{0.5 * k * dt * dt, k * dt};
        const Mat<2, 2> Q = diag(Mat<2, 1>{q_pos, q_vel});
        const Mat<1, 1> R{r_val};
        return solve_dare(A, B, Q, R);
    }

    void update_tvc_gain(double k_tvc, double dt) noexcept {
        if (!tvc_initialized_ ||
            std::abs(k_tvc - k_tvc_last_) > 0.02 * std::max(std::abs(k_tvc_last_), 1e-6)) {
            const auto res = solve_double_integrator(k_tvc, dt, 3.8, 8.0, 1.0);
            if (res.converged) {
                K_tvc_ = res.K;
                k_tvc_last_ = k_tvc;
                tvc_initialized_ = true;
            }
            last_tvc_res_ = res.residual;
            max_dare_res_ = std::max(max_dare_res_, res.residual);
        }
    }

    void update_rcs_gains(double It, double Izz, double dt) noexcept {
        if (!rcs_initialized_ ||
            std::abs(It - It_last_) > 0.02 * std::max(It_last_, 1.0) ||
            std::abs(Izz - Izz_last_) > 0.02 * std::max(Izz_last_, 1.0)) {
            const auto res_t = solve_double_integrator(1.0 / It, dt, 3.0e7, 4.0e8, 1.0);
            const auto res_r = solve_double_integrator(1.0 / Izz, dt, 1.0e6, 2.0e5, 1.0);
            if (res_t.converged) {
                K_rcs_t_ = res_t.K;
                It_last_ = It;
            }
            if (res_r.converged) {
                K_rcs_roll_ = res_r.K;
                Izz_last_ = Izz;
            }
            if (res_t.converged && res_r.converged) {
                rcs_initialized_ = true;
            }
            last_rcs_t_res_ = res_t.residual;
            last_rcs_roll_res_ = res_r.residual;
            max_dare_res_ = std::max({max_dare_res_, res_t.residual, res_r.residual});
        }
    }
};

/// Fixed-gain PID attitude controller baseline tuned at nominal mass/thrust.
class PIDController final : public Controller {
public:
    double kp{2.5};
    double ki{0.25};
    double kd{1.3};
    double int_limit{0.20};

    void reset() noexcept override {
        err_int_ = Vec3{0.0, 0.0, 0.0};
        q_sp_ = Quat::identity();
        sp_init_ = false;
    }

    const char* name() const noexcept override {
        return "PID";
    }

    ActuatorCmd compute(const ControllerContext& ctx, const VehicleParams& vp) noexcept override {
        ActuatorCmd cmd{};
        cmd.engine_on = ctx.engine_on;
        cmd.legs_deploy = ctx.legs_deploy;

        const Quat q_target = ctx.engine_on ? desired_attitude_from_accel(ctx.a_cmd_I) : Quat::identity();
        if (!sp_init_) {
            q_sp_ = ctx.q_est;
            sp_init_ = true;
        }
        if (ctx.engine_on) {
            // Setpoint rate-limiter (10 deg/s) avoids saturating the 22 deg/s gimbal on guidance steps
            const Vec3 d_sp = rotation_error(q_sp_, q_target);
            const double d_norm = norm(d_sp);
            const double max_step = (10.0 * kPi / 180.0) * ctx.dt;
            if (d_norm > max_step && d_norm > 1e-12) {
                q_sp_ = (q_sp_ * Quat::exp(d_sp * (max_step / d_norm))).normalized();
            } else {
                q_sp_ = q_target;
            }
        } else {
            q_sp_ = Quat::identity();
        }
        const Vec3 err_B = rotation_error(q_sp_, ctx.q_est);

        // Roll axis via fixed RCS PD
        const double rcs_roll = -1200.0 * err_B[2] - 1600.0 * ctx.omega_est_B[2];
        cmd.rcs_torque_B[2] = std::clamp(rcs_roll, -vp.rcs_max_torque, vp.rcs_max_torque);

        if (ctx.engine_on) {
            const double T_mag_des = ctx.mass_est * norm(ctx.a_cmd_I);
            cmd.throttle = std::clamp(T_mag_des / (vp.thrust_max * vp.thrust_scale),
                                      vp.throttle_min, 1.0);

            // k = L*T/I_t < 0 => positive error needs positive gimbal angle
            const double gx_unsat = kp * err_B[0] + ki * err_int_[0] + kd * ctx.omega_est_B[0];
            const double gy_unsat = kp * err_B[1] + ki * err_int_[1] + kd * ctx.omega_est_B[1];
            cmd.gimbal_x = std::clamp(gx_unsat, -vp.gimbal_max, vp.gimbal_max);
            cmd.gimbal_y = std::clamp(gy_unsat, -vp.gimbal_max, vp.gimbal_max);

            // Conditional integration anti-windup
            if (std::abs(gx_unsat) <= vp.gimbal_max) {
                err_int_[0] = std::clamp(err_int_[0] + err_B[0] * ctx.dt, -int_limit, int_limit);
            }
            if (std::abs(gy_unsat) <= vp.gimbal_max) {
                err_int_[1] = std::clamp(err_int_[1] + err_B[1] * ctx.dt, -int_limit, int_limit);
            }
        } else {
            cmd.throttle = 0.0;
            cmd.gimbal_x = 0.0;
            cmd.gimbal_y = 0.0;
            err_int_ = Vec3{0.0, 0.0, 0.0};

            cmd.rcs_torque_B[0] = std::clamp(-4500.0 * err_B[0] - 18000.0 * ctx.omega_est_B[0],
                                             -vp.rcs_max_torque, vp.rcs_max_torque);
            cmd.rcs_torque_B[1] = std::clamp(-4500.0 * err_B[1] - 18000.0 * ctx.omega_est_B[1],
                                             -vp.rcs_max_torque, vp.rcs_max_torque);
        }

        return cmd;
    }

private:
    Vec3 err_int_{0.0, 0.0, 0.0};
    Quat q_sp_{Quat::identity()};
    bool sp_init_{false};
};

}  // namespace hg
