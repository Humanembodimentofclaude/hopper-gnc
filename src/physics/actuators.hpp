#pragma once

#include "math/linalg.hpp"
#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>

namespace hg {

struct ActuatorCmd {
    double gimbal_x{0.0};
    double gimbal_y{0.0};
    double throttle{0.0};
    bool engine_on{false};
    Vec3 rcs_torque_B{0.0, 0.0, 0.0};
    bool legs_deploy{false};
};

struct ActuatorState {
    double gimbal_x{0.0};
    double gimbal_xdot{0.0};
    double gimbal_y{0.0};
    double gimbal_ydot{0.0};
    double throttle{0.0};
    double leg_deploy{0.0};
    double rcs_impulse{0.0};
};

struct ActuatorDeriv {
    double gimbal_x{0.0};
    double gimbal_xdot{0.0};
    double gimbal_y{0.0};
    double gimbal_ydot{0.0};
    double throttle{0.0};
    double leg_deploy{0.0};
};

namespace detail {

inline void gimbal_axis_deriv(
    double angle,
    double rate,
    double cmd_angle,
    const VehicleParams& vp,
    double& out_angle_dot,
    double& out_rate_dot) noexcept {
    const double target = std::clamp(cmd_angle, -vp.gimbal_max, vp.gimbal_max);
    const double rate_clamped = std::clamp(rate, -vp.gimbal_rate_max, vp.gimbal_rate_max);
    double accel = vp.gimbal_wn * vp.gimbal_wn * (target - angle) -
                   2.0 * vp.gimbal_zeta * vp.gimbal_wn * rate_clamped;

    // Anti-windup at rate stops
    if ((rate_clamped >= vp.gimbal_rate_max && accel > 0.0) ||
        (rate_clamped <= -vp.gimbal_rate_max && accel < 0.0)) {
        accel = 0.0;
    }
    // Mechanical position stops
    if ((angle >= vp.gimbal_max && rate_clamped > 0.0) ||
        (angle <= -vp.gimbal_max && rate_clamped < 0.0)) {
        out_angle_dot = 0.0;
        if ((angle >= vp.gimbal_max && accel > 0.0) ||
            (angle <= -vp.gimbal_max && accel < 0.0)) {
            accel = 0.0;
        }
    } else {
        out_angle_dot = rate_clamped;
    }
    out_rate_dot = accel;
}

}  // namespace detail

inline ActuatorDeriv compute_actuator_deriv(
    const ActuatorState& st,
    const ActuatorCmd& cmd,
    const VehicleParams& vp) noexcept {
    ActuatorDeriv d{};
    detail::gimbal_axis_deriv(st.gimbal_x, st.gimbal_xdot, cmd.gimbal_x, vp,
                              d.gimbal_x, d.gimbal_xdot);
    detail::gimbal_axis_deriv(st.gimbal_y, st.gimbal_ydot, cmd.gimbal_y, vp,
                              d.gimbal_y, d.gimbal_ydot);

    const double target_throttle =
        cmd.engine_on ? std::clamp(cmd.throttle, vp.throttle_min, 1.0) : 0.0;
    d.throttle = (target_throttle - st.throttle) / vp.throttle_tau;

    if (cmd.legs_deploy && st.leg_deploy < 1.0 + 1e-12) {
        d.leg_deploy = 1.0 / vp.leg_deploy_time;
    } else {
        d.leg_deploy = 0.0;
    }
    return d;
}

inline void clamp_actuator_state(ActuatorState& st, const VehicleParams& vp) noexcept {
    st.gimbal_xdot = std::clamp(st.gimbal_xdot, -vp.gimbal_rate_max, vp.gimbal_rate_max);
    if (st.gimbal_x >= vp.gimbal_max) {
        st.gimbal_x = vp.gimbal_max;
        if (st.gimbal_xdot > 0.0) {
            st.gimbal_xdot = 0.0;
        }
    } else if (st.gimbal_x <= -vp.gimbal_max) {
        st.gimbal_x = -vp.gimbal_max;
        if (st.gimbal_xdot < 0.0) {
            st.gimbal_xdot = 0.0;
        }
    }

    st.gimbal_ydot = std::clamp(st.gimbal_ydot, -vp.gimbal_rate_max, vp.gimbal_rate_max);
    if (st.gimbal_y >= vp.gimbal_max) {
        st.gimbal_y = vp.gimbal_max;
        if (st.gimbal_ydot > 0.0) {
            st.gimbal_ydot = 0.0;
        }
    } else if (st.gimbal_y <= -vp.gimbal_max) {
        st.gimbal_y = -vp.gimbal_max;
        if (st.gimbal_ydot < 0.0) {
            st.gimbal_ydot = 0.0;
        }
    }

    st.throttle = std::clamp(st.throttle, 0.0, 1.0);
    st.leg_deploy = std::clamp(st.leg_deploy, 0.0, 1.0);
}

inline Vec3 clamp_rcs_torque(const Vec3& tau_cmd, const VehicleParams& vp) noexcept {
    return Vec3{
        std::clamp(tau_cmd[0], -vp.rcs_max_torque, vp.rcs_max_torque),
        std::clamp(tau_cmd[1], -vp.rcs_max_torque, vp.rcs_max_torque),
        std::clamp(tau_cmd[2], -vp.rcs_max_torque, vp.rcs_max_torque)
    };
}

}  // namespace hg
