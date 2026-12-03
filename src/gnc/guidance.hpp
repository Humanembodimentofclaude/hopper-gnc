#pragma once

#include "math/linalg.hpp"
#include "physics/vehicle.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace hg {

enum class GuidanceMode {
    COAST_DESCENT = 0,
    TERMINAL_GUIDANCE = 1,
    LEG_DEPLOY = 2,
    FINAL_FLARE = 3,
    TOUCHDOWN = 4
};

inline const char* guidance_mode_name(GuidanceMode m) noexcept {
    switch (m) {
        case GuidanceMode::COAST_DESCENT: return "COAST_DESCENT";
        case GuidanceMode::TERMINAL_GUIDANCE: return "TERMINAL_GUIDANCE";
        case GuidanceMode::LEG_DEPLOY: return "LEG_DEPLOY";
        case GuidanceMode::FINAL_FLARE: return "FINAL_FLARE";
        case GuidanceMode::TOUCHDOWN: return "TOUCHDOWN";
    }
    return "UNKNOWN";
}

struct GuidanceConfig {
    double target_vz{-0.7};
    double pad_penetrate{0.30};       // Aim 0.30 m below pad contact CG height
    double tgo_min{0.35};
    double tgo_max{30.0};
    double ignition_thrust_frac{0.84};
    double leg_deploy_alt_cg{25.0};
    double final_flare_alt_cg{15.0};
    double vertical_blend_h{2.0};
    double lateral_lead_sec{1.5};
    double ref_accel_g_mult{1.18};    // Penalty weight for optimal ZEM/ZEV t_go
};

struct GuidanceOutput {
    GuidanceMode mode{GuidanceMode::COAST_DESCENT};
    Vec3 a_cmd_I{0.0, 0.0, 9.80665};
    double t_go{10.0};
    bool engine_on{false};
    bool legs_deploy{false};
};

/// Closed-form gravity-compensated ZEM/ZEV terminal descent guidance and suicide-burn scheduler.
class Guidance {
public:
    GuidanceConfig cfg{};
    GuidanceMode mode{GuidanceMode::COAST_DESCENT};

    void reset() noexcept {
        mode = GuidanceMode::COAST_DESCENT;
    }

    GuidanceOutput update(
        const Vec3& pos_est_I,
        const Vec3& vel_est_I,
        double mass_est,
        bool leg_contact,
        const VehicleParams& vp) noexcept {
        GuidanceOutput out{};

        if (leg_contact || mode == GuidanceMode::TOUCHDOWN) {
            mode = GuidanceMode::TOUCHDOWN;
            out.mode = mode;
            out.engine_on = false;
            out.legs_deploy = true;
            out.t_go = 0.0;
            out.a_cmd_I = Vec3{0.0, 0.0, 0.0};
            return out;
        }

        const double z_pad_cg = -vp.z_nozzle + vp.z_cg(mass_est);
        const double h_above_pad = pos_est_I[2] - z_pad_cg;
        const Vec3 r_f{0.0, 0.0, z_pad_cg - cfg.pad_penetrate};
        const Vec3 v_f{0.0, 0.0, cfg.target_vz};

        // Suicide-burn ignition check during coast
        if (mode == GuidanceMode::COAST_DESCENT) {
            const double a_max_up = cfg.ignition_thrust_frac * (vp.thrust_max / mass_est) - vp.g0;
            const double a_avail = std::max(a_max_up, 2.0);
            const double v_down = std::max(0.0, -vel_est_I[2]);
            const double d_xy = std::hypot(pos_est_I[0], pos_est_I[1]);
            const double d_stop =
                (v_down * v_down) / (2.0 * a_avail) + v_down * 0.14 + 0.35 * d_xy;

            if (h_above_pad <= d_stop || pos_est_I[2] <= cfg.leg_deploy_alt_cg + 10.0) {
                mode = GuidanceMode::TERMINAL_GUIDANCE;
            }
        }

        // Monotonic forward phase transitions
        if (mode >= GuidanceMode::TERMINAL_GUIDANCE) {
            if (pos_est_I[2] < cfg.leg_deploy_alt_cg && mode < GuidanceMode::LEG_DEPLOY) {
                mode = GuidanceMode::LEG_DEPLOY;
            }
            if (pos_est_I[2] < cfg.final_flare_alt_cg && mode < GuidanceMode::FINAL_FLARE) {
                mode = GuidanceMode::FINAL_FLARE;
            }
        }

        out.mode = mode;
        out.engine_on = (mode >= GuidanceMode::TERMINAL_GUIDANCE);
        out.legs_deploy = (mode >= GuidanceMode::LEG_DEPLOY);

        // Solve optimal t_go via golden-section search on thrust-feasible ZEM/ZEV cost
        const double a_max_veh = vp.thrust_max / std::max(mass_est, vp.dry_mass);
        const double a_min_veh = vp.throttle_min * a_max_veh;
        const double d_xy_est = std::hypot(pos_est_I[0], pos_est_I[1]);
        const double xy_weight =
            (mode == GuidanceMode::FINAL_FLARE && d_xy_est > 1.5) ? 0.0 : 1.0;
        const double t_go = solve_optimal_tgo(
            pos_est_I, vel_est_I, r_f, v_f, vp.g0, a_min_veh, 0.94 * a_max_veh, xy_weight);
        out.t_go = t_go;

        // Vertical & lateral ZEM/ZEV (lateral leads smoothly with lower bound 2.2 s)
        const Vec3 g_I{0.0, 0.0, -vp.g0};
        const Vec3 zem_full = r_f - (pos_est_I + vel_est_I * t_go + 0.5 * g_I * (t_go * t_go));
        const Vec3 zev_full = v_f - (vel_est_I + g_I * t_go);
        const Vec3 a_full = (6.0 / (t_go * t_go)) * zem_full - (2.0 / t_go) * zev_full;

        const double t_xy = std::max(1.8, 0.42 * t_go);
        const double ax_zem = (6.0 / (t_xy * t_xy)) * (r_f[0] - pos_est_I[0] - vel_est_I[0] * t_xy) -
                              (2.0 / t_xy) * (v_f[0] - vel_est_I[0]);
        const double ay_zem = (6.0 / (t_xy * t_xy)) * (r_f[1] - pos_est_I[1] - vel_est_I[1] * t_xy) -
                              (2.0 / t_xy) * (v_f[1] - vel_est_I[1]);

        double ax = ax_zem;
        double ay = ay_zem;
        double az = std::max(a_full[2], 0.25 * vp.g0);

        // Smoothly blend thrust axis to pure vertical in FINAL_FLARE by h = 2.0 m above pad
        if (mode == GuidanceMode::FINAL_FLARE) {
            constexpr double kBlendStartH = 2.6;
            const double alpha = std::clamp(
                (h_above_pad - cfg.vertical_blend_h) / (kBlendStartH - cfg.vertical_blend_h),
                0.0, 1.0);
            ax *= alpha;
            ay *= alpha;
        }

        // Allow slightly higher divert authority high up while keeping low-altitude tilt conservative
        const double max_a_total = 0.98 * (vp.thrust_max / mass_est);
        az = std::min(az, max_a_total);
        const double lat_ratio = (h_above_pad > 30.0) ? 0.48 : 0.42;
        const double max_lat = std::min(lat_ratio * az, std::sqrt(std::max(0.0, max_a_total * max_a_total - az * az)));
        const double lat_norm = std::hypot(ax, ay);
        if (lat_norm > max_lat && lat_norm > 1e-9) {
            const double scale = max_lat / lat_norm;
            ax *= scale;
            ay *= scale;
        }

        out.a_cmd_I = Vec3{ax, ay, az};
        return out;
    }

    /// Predicts landing arc strictly from estimated state and guidance polynomial.
    template <size_t N>
    std::array<Vec3, N> predict_arc(
        const Vec3& pos_est_I,
        const Vec3& vel_est_I,
        double mass_est,
        double t_go,
        double g0,
        const VehicleParams& vp) const noexcept {
        std::array<Vec3, N> pts{};
        const double z_pad_cg = -vp.z_nozzle + vp.z_cg(mass_est);
        const Vec3 r_f{0.0, 0.0, z_pad_cg - cfg.pad_penetrate};
        const Vec3 v_f{0.0, 0.0, cfg.target_vz};
        const double T = std::max(t_go, cfg.tgo_min);
        const Vec3 g_I{0.0, 0.0, -g0};

        const Vec3 zem = r_f - (pos_est_I + vel_est_I * T + 0.5 * g_I * (T * T));
        const Vec3 zev = v_f - (vel_est_I + g_I * T);
        const Vec3 a0 = (6.0 / (T * T)) * zem - (2.0 / T) * zev;
        const Vec3 j0 = (-12.0 / (T * T * T)) * zem + (6.0 / (T * T)) * zev;

        for (size_t i = 0; i < N; ++i) {
            const double frac = (N > 1) ? static_cast<double>(i) / static_cast<double>(N - 1) : 0.0;
            const double tau = frac * T;
            Vec3 p = pos_est_I + vel_est_I * tau +
                     0.5 * (a0 + g_I) * (tau * tau) +
                     (1.0 / 6.0) * j0 * (tau * tau * tau);
            p[2] = std::max(p[2], z_pad_cg - 0.1);
            pts[i] = p;
        }
        return pts;
    }

private:
    double eval_cost(
        double t,
        const Vec3& p,
        const Vec3& v,
        const Vec3& r_f,
        const Vec3& v_f,
        double g0,
        double a_min_veh,
        double a_max_veh,
        double xy_weight) const noexcept {
        const Vec3 g_I{0.0, 0.0, -g0};
        Vec3 zem = r_f - (p + v * t + 0.5 * g_I * (t * t));
        Vec3 zev = v_f - (v + g_I * t);
        zem[0] *= xy_weight;
        zem[1] *= xy_weight;
        zev[0] *= xy_weight;
        zev[1] *= xy_weight;
        const double t2 = t * t;
        const double t3 = t2 * t;
        const double effort =
            6.0 * norm_sq(zem) / t3 - 6.0 * dot(zem, zev) / t2 + 2.0 * norm_sq(zev) / t;
        const double h_rem = std::max(0.0, p[2] - r_f[2]);
        const double w_flare = std::clamp(h_rem / 30.0, 0.0, 1.0);
        const double g_mult = 1.04 + (cfg.ref_accel_g_mult - 1.04) * w_flare;
        const double a_ref = g_mult * g0;
        const double gamma = 0.5 * a_ref * a_ref;

        // Endpoints of linear acceleration profile a_T(tau) on [0, t]
        const Vec3 a0 = (6.0 / t2) * zem - (2.0 / t) * zev;
        const Vec3 af = (-6.0 / t2) * zem + (4.0 / t) * zev;
        const double a0_mag = norm(a0);
        const double af_mag = norm(af);

        double penalty = 0.0;
        const double over0 = std::max(0.0, a0_mag - a_max_veh);
        const double overf = std::max(0.0, af_mag - 1.125 * g0);
        const double under0 = std::max(0.0, a_min_veh - a0[2]);
        const double underf = std::max(0.0, a_min_veh - af[2]);
        const double neg0 = std::max(0.0, -a0[2]);
        const double negf = std::max(0.0, -af[2]);
        penalty += 5000.0 * (over0 * over0 + under0 * under0 + underf * underf);
        penalty += 1500.0 * (overf * overf);
        penalty += 50000.0 * (neg0 * neg0 + negf * negf);

        return effort + gamma * t + penalty;
    }

    double solve_optimal_tgo(
        const Vec3& p,
        const Vec3& v,
        const Vec3& r_f,
        const Vec3& v_f,
        double g0,
        double a_min_veh,
        double a_max_veh,
        double xy_weight) const noexcept {
        // Bracket around constant-deceleration vertical t_go to avoid poor local shapes
        const double dz = std::max(0.1, p[2] - r_f[2]);
        const double v_sum = std::max(0.5, -(v[2] + v_f[2]));
        const double t_const = std::clamp(2.0 * dz / v_sum, cfg.tgo_min, cfg.tgo_max);

        double lo = std::max(cfg.tgo_min, 0.35 * t_const);
        double hi = std::min(cfg.tgo_max, std::max(2.2 * t_const, lo + 2.0));
        // Refine via coarse grid + golden section to handle non-convex barrier cleanly
        double best_t = t_const;
        double best_c = eval_cost(best_t, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);
        constexpr int kGrid = 20;
        for (int i = 0; i <= kGrid; ++i) {
            const double t = lo + (hi - lo) * (static_cast<double>(i) / kGrid);
            const double c = eval_cost(t, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);
            if (c < best_c) {
                best_c = c;
                best_t = t;
            }
        }

        const double step = (hi - lo) / kGrid;
        double g_lo = std::max(cfg.tgo_min, best_t - step);
        double g_hi = std::min(cfg.tgo_max, best_t + step);
        constexpr double kInvPhi = 0.6180339887498948482;

        double c = g_hi - kInvPhi * (g_hi - g_lo);
        double d = g_lo + kInvPhi * (g_hi - g_lo);
        double fc = eval_cost(c, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);
        double fd = eval_cost(d, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);

        for (int i = 0; i < 20; ++i) {
            if (fc < fd) {
                g_hi = d;
                d = c;
                fd = fc;
                c = g_hi - kInvPhi * (g_hi - g_lo);
                fc = eval_cost(c, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);
            } else {
                g_lo = c;
                c = d;
                fc = fd;
                d = g_lo + kInvPhi * (g_hi - g_lo);
                fd = eval_cost(d, p, v, r_f, v_f, g0, a_min_veh, a_max_veh, xy_weight);
            }
        }
        return 0.5 * (g_lo + g_hi);
    }
};

}  // namespace hg
