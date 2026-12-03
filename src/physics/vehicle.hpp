#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace hg {

struct VehicleParams {
    double dry_mass{1800.0};
    double prop_mass0{1200.0};
    double height{14.0};
    double diameter{1.8};
    double z_nose{7.0};
    double z_nozzle{-7.0};
    double z_cg_wet{-1.2};
    double z_cg_dry{-2.4};
    double isp{282.0};
    double g0{9.80665};
    double thrust_max{45000.0};
    double throttle_min{0.35};
    double throttle_tau{0.08};
    double gimbal_max{15.0 * kPi / 180.0};
    double gimbal_rate_max{22.0 * kPi / 180.0};
    double gimbal_wn{25.0};
    double gimbal_zeta{0.85};
    double rcs_max_torque{450.0};
    double z_rcs{6.2};
    double z_cp{0.8};
    double leg_deploy_time{1.5};
    double thrust_scale{1.0};

    /// Wet takeoff mass [kg].
    constexpr double wet_mass() const noexcept {
        return dry_mass + prop_mass0;
    }

    /// Longitudinal CG location [m] in geometric body coordinates (linear between dry and wet).
    double z_cg(double mass) const noexcept {
        const double mp = std::clamp(mass - dry_mass, 0.0, prop_mass0);
        const double frac = (prop_mass0 > 0.0) ? (mp / prop_mass0) : 0.0;
        return z_cg_dry + frac * (z_cg_wet - z_cg_dry);
    }

    /// Principal inertia tensor about instantaneous CG [kg*m^2] via parallel-axis theorem.
    Mat3 inertia(double mass) const noexcept {
        const double mp = std::clamp(mass - dry_mass, 0.0, prop_mass0);
        const double zcg = z_cg(mass);

        // Airframe structure cylinder: m_s = dry_mass, r = 0.9 m, h = 14.0 m, CG at z_cg_dry.
        const double r_s = 0.5 * diameter;
        const double h_s = height;
        const double I_s_t0 = (1.0 / 12.0) * dry_mass * (3.0 * r_s * r_s + h_s * h_s);
        const double I_s_z0 = 0.5 * dry_mass * r_s * r_s;
        const double dz_s = z_cg_dry - zcg;

        // Propellant cylinder: m_p, r_p = 0.8 m, h_p = max(8.0 * mp / 1200, 1e-3).
        // Bottom of propellant tank sits at z = -3.4 m so wet propellant CG aligns at +0.6 m
        // (matching composite CG z_cg_wet = -1.2 m).
        const double r_p = 0.8;
        const double prop_frac = (prop_mass0 > 0.0) ? (mp / prop_mass0) : 0.0;
        const double h_p = std::max(8.0 * prop_frac, 1e-3);
        const double z_p = -3.4 + 0.5 * h_p;
        const double I_p_t0 = (1.0 / 12.0) * mp * (3.0 * r_p * r_p + h_p * h_p);
        const double I_p_z0 = 0.5 * mp * r_p * r_p;
        const double dz_p = z_p - zcg;

        const double I_t = I_s_t0 + dry_mass * dz_s * dz_s + I_p_t0 + mp * dz_p * dz_p;
        const double I_zz = I_s_z0 + I_p_z0;
        return diag(Vec3{I_t, I_t, I_zz});
    }

    /// Converts a geometric body coordinate (x, y, z_g) into inertial coordinates.
    Vec3 geom_to_inertial(
        const Vec3& pos_I,
        const Quat& q,
        double mass,
        const Vec3& geom_pt) const noexcept {
        const Vec3 rel_cg{geom_pt[0], geom_pt[1], geom_pt[2] - z_cg(mass)};
        return pos_I + q.rotate(rel_cg);
    }

    /// Foot radial distance from body axis for deployment state s in [0, 1].
    static double leg_foot_radius(double deploy) noexcept {
        const double s = std::clamp(deploy, 0.0, 1.0);
        return 0.9 + (2.6 - 0.9) * s;
    }

    /// Foot geometric z coordinate for deployment state s in [0, 1].
    static double leg_foot_z(double deploy) noexcept {
        const double s = std::clamp(deploy, 0.0, 1.0);
        return -6.4 + (-7.0 - (-6.4)) * s;
    }

    /// Inertial positions of all four landing leg feet.
    std::array<Vec3, 4> leg_feet_inertial(
        const Vec3& pos_I,
        const Quat& q,
        double mass,
        double deploy) const noexcept {
        const double r = leg_foot_radius(deploy);
        const double zf = leg_foot_z(deploy);
        std::array<Vec3, 4> feet{};
        for (int k = 0; k < 4; ++k) {
            const double az = 0.25 * kPi + static_cast<double>(k) * (0.5 * kPi);
            const Vec3 geom{r * std::cos(az), r * std::sin(az), zf};
            feet[static_cast<size_t>(k)] = geom_to_inertial(pos_I, q, mass, geom);
        }
        return feet;
    }

    /// Inertial position of the engine nozzle exit center.
    Vec3 nozzle_inertial(const Vec3& pos_I, const Quat& q, double mass) const noexcept {
        return geom_to_inertial(pos_I, q, mass, Vec3{0.0, 0.0, z_nozzle});
    }

    /// Inertial position of the vehicle nose tip.
    Vec3 nose_inertial(const Vec3& pos_I, const Quat& q, double mass) const noexcept {
        return geom_to_inertial(pos_I, q, mass, Vec3{0.0, 0.0, z_nose});
    }

    /// True if any landing leg foot touches or penetrates the ground plane z_I <= 0.
    bool leg_contact_any(
        const Vec3& pos_I,
        const Quat& q,
        double mass,
        double deploy) const noexcept {
        const auto feet = leg_feet_inertial(pos_I, q, mass, deploy);
        for (const auto& f : feet) {
            if (f[2] <= 0.0) {
                return true;
            }
        }
        return false;
    }

    /// True if any leg foot, nozzle exit, or nose tip touches the ground plane z_I <= 0.
    bool ground_contact_any(
        const Vec3& pos_I,
        const Quat& q,
        double mass,
        double deploy) const noexcept {
        if (leg_contact_any(pos_I, q, mass, deploy)) {
            return true;
        }
        if (nozzle_inertial(pos_I, q, mass)[2] <= 0.0) {
            return true;
        }
        if (nose_inertial(pos_I, q, mass)[2] <= 0.0) {
            return true;
        }
        return false;
    }
};

}  // namespace hg
