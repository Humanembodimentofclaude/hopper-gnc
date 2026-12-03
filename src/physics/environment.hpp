#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"
#include "physics/vehicle.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace hg {

struct WindGust {
    double start_time{0.0};
    double duration{0.0};
    Vec3 peak_vel_I{0.0, 0.0, 0.0};

    Vec3 eval(double t) const noexcept {
        if (duration <= 0.0 || t < start_time || t > start_time + duration) {
            return Vec3{0.0, 0.0, 0.0};
        }
        const double phase = 2.0 * kPi * (t - start_time) / duration;
        const double factor = 0.5 * (1.0 - std::cos(phase));
        return peak_vel_I * factor;
    }
};

struct AeroOutput {
    Vec3 force_B{0.0, 0.0, 0.0};
    Vec3 torque_B{0.0, 0.0, 0.0};
};

/// Atmospheric density, aerodynamic drag, and seeded 3D Dryden + 1-cosine wind environment.
struct Environment {
    bool aero_enabled{true};
    double gravity{9.80665};
    Vec3 mean_wind_I{0.0, 0.0, 0.0};
    double shear_ref_alt{0.0};  // If > 0, wind scales smoothly with altitude via (z/z_ref)^0.25
    double turb_sigma_u{0.0};
    double turb_sigma_v{0.0};
    double turb_sigma_w{0.0};
    double turb_airspeed{20.0};
    double dryden_Lu{200.0};
    double dryden_Lv{200.0};
    double dryden_Lw{50.0};
    std::vector<WindGust> gusts{};

    Rng rng{1ULL};
    Vec3 turb_I{0.0, 0.0, 0.0};

    void seed(uint64_t s) noexcept {
        rng = Rng(s);
        turb_I = Vec3{0.0, 0.0, 0.0};
    }

    static double density(double altitude_z) noexcept {
        return 1.225 * std::exp(-std::max(altitude_z, 0.0) / 8500.0);
    }

    void add_gust(double start_time, double duration, const Vec3& peak_vel_I) {
        gusts.push_back(WindGust{start_time, duration, peak_vel_I});
    }

    /// Advances 3D Dryden atmospheric turbulence state once per discrete integration step h.
    void advance_turbulence(double h, double speed_hint) noexcept {
        if (h <= 0.0) {
            return;
        }
        if (turb_sigma_u <= 0.0 && turb_sigma_v <= 0.0 && turb_sigma_w <= 0.0) {
            turb_I = Vec3{0.0, 0.0, 0.0};
            return;
        }
        const double v_eff = std::max(speed_hint, turb_airspeed);
        const double sigmas[3] = {turb_sigma_u, turb_sigma_v, turb_sigma_w};
        const double lengths[3] = {dryden_Lu, dryden_Lv, dryden_Lw};
        for (int i = 0; i < 3; ++i) {
            if (sigmas[i] <= 0.0) {
                turb_I[static_cast<size_t>(i)] = 0.0;
                continue;
            }
            const double tau = std::max(lengths[i] / v_eff, 1e-3);
            const double alpha = std::exp(-h / tau);
            const double innov = sigmas[i] * std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
            turb_I[static_cast<size_t>(i)] =
                alpha * turb_I[static_cast<size_t>(i)] + innov * rng.normal();
        }
    }

    Vec3 wind_I(double altitude_z, double t) const noexcept {
        Vec3 base = mean_wind_I;
        if (shear_ref_alt > 0.0) {
            const double h_clamped = std::max(altitude_z, 0.5);
            const double shear_scale = std::min(1.5, std::pow(h_clamped / shear_ref_alt, 0.22));
            base *= shear_scale;
        }
        Vec3 total = base + turb_I;
        for (const auto& g : gusts) {
            total += g.eval(t);
        }
        return total;
    }

    /// Computes aerodynamic axial and normal drag forces/moments in body frame at CP.
    AeroOutput compute_aero(
        const Vec3& pos_I,
        const Vec3& vel_I,
        const Quat& q,
        const Vec3& omega_B,
        double mass,
        double t,
        const VehicleParams& vp) const noexcept {
        AeroOutput out{};
        if (!aero_enabled) {
            return out;
        }
        const double rho = density(pos_I[2]);
        const Mat3 R = R_IB(q);
        const Vec3 r_cp_B{0.0, 0.0, vp.z_cp - vp.z_cg(mass)};
        const Vec3 v_cp_I = vel_I + R * cross(omega_B, r_cp_B);
        const Vec3 v_air_I = wind_I(pos_I[2], t);
        const Vec3 v_rel_I = v_cp_I - v_air_I;
        const Vec3 v_rel_B = transpose(R) * v_rel_I;

        constexpr double kCax = 0.6;
        constexpr double kCn = 1.2;
        const double radius = 0.5 * vp.diameter;
        const double s_axial = kPi * radius * radius;
        const double s_normal = vp.diameter * vp.height;

        const double v_ax = v_rel_B[2];
        const double v_perp = std::hypot(v_rel_B[0], v_rel_B[1]);

        const double f_ax = -0.5 * rho * kCax * s_axial * std::abs(v_ax) * v_ax;
        const double f_n_coeff = -0.5 * rho * kCn * s_normal * v_perp;

        out.force_B = Vec3{
            f_n_coeff * v_rel_B[0],
            f_n_coeff * v_rel_B[1],
            f_ax
        };
        out.torque_B = cross(r_cp_B, out.force_B);
        return out;
    }
};

}  // namespace hg
