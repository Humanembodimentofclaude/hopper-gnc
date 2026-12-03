#pragma once

#include "math/linalg.hpp"

#include <algorithm>
#include <cmath>

namespace hg {

struct EulerZYX {
    double yaw{0.0};
    double pitch{0.0};
    double roll{0.0};
};

/// Hamilton unit quaternion [w, x, y, z] representing R_IB (body-to-inertial active rotation).
struct Quat {
    double w{1.0};
    double x{0.0};
    double y{0.0};
    double z{0.0};

    static constexpr Quat identity() noexcept {
        return Quat{1.0, 0.0, 0.0, 0.0};
    }

    constexpr Quat conj() const noexcept {
        return Quat{w, -x, -y, -z};
    }

    double norm() const noexcept {
        return std::sqrt(w * w + x * x + y * y + z * z);
    }

    Quat normalized() const noexcept {
        const double n = norm();
        if (n < 1e-15) {
            return identity();
        }
        const double inv = 1.0 / n;
        return Quat{w * inv, x * inv, y * inv, z * inv};
    }

    static Quat from_axis_angle(const Vec3& axis, double angle) noexcept {
        const double n = hg::norm(axis);
        if (n < 1e-15) {
            return identity();
        }
        const double half = 0.5 * angle;
        const double s = std::sin(half) / n;
        return Quat{std::cos(half), axis[0] * s, axis[1] * s, axis[2] * s}.normalized();
    }

    /// SO(3) exponential map from rotation vector rv = theta * unit_axis.
    static Quat exp(const Vec3& rv) noexcept {
        const double theta2 = norm_sq(rv);
        if (theta2 < 1e-16) {
            const double w_approx = 1.0 - 0.125 * theta2;
            const double s = 0.5 - theta2 / 48.0;
            return Quat{w_approx, rv[0] * s, rv[1] * s, rv[2] * s}.normalized();
        }
        const double theta = std::sqrt(theta2);
        const double half = 0.5 * theta;
        const double s = std::sin(half) / theta;
        return Quat{std::cos(half), rv[0] * s, rv[1] * s, rv[2] * s}.normalized();
    }

    /// Shortest-path SO(3) logarithm returning rotation vector rv in (-pi, pi].
    static Vec3 log(Quat q) noexcept {
        q = q.normalized();
        if (q.w < 0.0) {
            q = Quat{-q.w, -q.x, -q.y, -q.z};
        }
        const double vn2 = q.x * q.x + q.y * q.y + q.z * q.z;
        if (vn2 == 0.0) {
            return Vec3{0.0, 0.0, 0.0};
        }
        double scale = 0.0;
        if (vn2 < 1e-16) {
            scale = (2.0 / q.w) * (1.0 - vn2 / (3.0 * q.w * q.w));
        } else {
            const double vn = std::sqrt(vn2);
            scale = 2.0 * std::atan2(vn, q.w) / vn;
        }
        return Vec3{q.x * scale, q.y * scale, q.z * scale};
    }

    /// Rotates a vector v from body frame to inertial frame using sandwich product q * [0, v] * q*.
    Vec3 rotate(const Vec3& v) const noexcept {
        const Vec3 qv{x, y, z};
        const Vec3 t = 2.0 * cross(qv, v);
        return v + w * t + cross(qv, t);
    }

    /// Returns the 3x3 direction cosine matrix R_IB corresponding to this quaternion.
    Mat3 R_IB() const noexcept {
        const double xx = x * x;
        const double yy = y * y;
        const double zz = z * z;
        const double xy = x * y;
        const double xz = x * z;
        const double yz = y * z;
        const double wx = w * x;
        const double wy = w * y;
        const double wz = w * z;

        return Mat3{
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
        };
    }

    /// Shepperd's method extracting a unit quaternion from an orthonormal 3x3 matrix R_IB.
    static Quat from_matrix(const Mat3& R) noexcept {
        const double tr = R(0, 0) + R(1, 1) + R(2, 2);
        Quat q{};
        if (tr > 0.0) {
            const double S = 2.0 * std::sqrt(1.0 + tr);
            q.w = 0.25 * S;
            q.x = (R(2, 1) - R(1, 2)) / S;
            q.y = (R(0, 2) - R(2, 0)) / S;
            q.z = (R(1, 0) - R(0, 1)) / S;
        } else if (R(0, 0) >= R(1, 1) && R(0, 0) >= R(2, 2)) {
            const double S = 2.0 * std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2));
            q.w = (R(2, 1) - R(1, 2)) / S;
            q.x = 0.25 * S;
            q.y = (R(0, 1) + R(1, 0)) / S;
            q.z = (R(0, 2) + R(2, 0)) / S;
        } else if (R(1, 1) >= R(2, 2)) {
            const double S = 2.0 * std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2));
            q.w = (R(0, 2) - R(2, 0)) / S;
            q.x = (R(0, 1) + R(1, 0)) / S;
            q.y = 0.25 * S;
            q.z = (R(1, 2) + R(2, 1)) / S;
        } else {
            const double S = 2.0 * std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1));
            q.w = (R(1, 0) - R(0, 1)) / S;
            q.x = (R(0, 2) + R(2, 0)) / S;
            q.y = (R(1, 2) + R(2, 1)) / S;
            q.z = 0.25 * S;
        }
        return q.normalized();
    }
};

constexpr Quat operator*(const Quat& a, const Quat& b) noexcept {
    return Quat{
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

inline Vec3 rotate(const Quat& q, const Vec3& v) noexcept {
    return q.rotate(v);
}

inline Mat3 R_IB(const Quat& q) noexcept {
    return q.R_IB();
}

/// Multiplicative right-side tangent error injection q_new = normalize(q * [1, 0.5*dtheta]).
inline Quat inject(const Quat& q, const Vec3& dtheta) noexcept {
    const Quat dq{1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]};
    return (q * dq).normalized();
}

/// Shortest-path tangent rotation error dtheta such that q_true = q_est * exp(dtheta).
inline Vec3 rotation_error(const Quat& q_est, const Quat& q_true) noexcept {
    Quat dq = q_est.normalized().conj() * q_true.normalized();
    if (dq.w < 0.0) {
        dq = Quat{-dq.w, -dq.x, -dq.y, -dq.z};
    }
    return Quat::log(dq);
}

/// Exact constant-rate quaternion strapdown propagation over dt for body angular rate omega_B.
inline Quat propagate(const Quat& q, const Vec3& omega_B, double dt) noexcept {
    return (q * Quat::exp(omega_B * dt)).normalized();
}

/// Constructs quaternion from intrinsic ZYX Euler angles (yaw about Z, pitch about Y, roll about X).
inline Quat from_euler_zyx(double yaw, double pitch, double roll) noexcept {
    const Quat qz = Quat::from_axis_angle(Vec3{0.0, 0.0, 1.0}, yaw);
    const Quat qy = Quat::from_axis_angle(Vec3{0.0, 1.0, 0.0}, pitch);
    const Quat qx = Quat::from_axis_angle(Vec3{1.0, 0.0, 0.0}, roll);
    return (qz * qy * qx).normalized();
}

/// Extracts intrinsic ZYX Euler angles (yaw, pitch, roll) from a unit quaternion.
inline EulerZYX euler_zyx(Quat q) noexcept {
    q = q.normalized();
    const double sinp = std::clamp(2.0 * (q.w * q.y - q.z * q.x), -1.0, 1.0);
    EulerZYX out{};
    out.pitch = std::asin(sinp);
    out.roll = std::atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y));
    out.yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    return out;
}

/// Angle in radians between vehicle body +Z axis and inertial +Z axis.
inline double tilt_angle(const Quat& q) noexcept {
    const Vec3 bz = q.normalized().rotate(Vec3{0.0, 0.0, 1.0});
    return std::atan2(std::hypot(bz[0], bz[1]), bz[2]);
}

}  // namespace hg
