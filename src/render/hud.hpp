#pragma once

#include "math/quat.hpp"
#include "render/renderer3d.hpp"
#include "sim/simulation.hpp"

#include <raylib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace hg {

inline Color guidance_badge_color(GuidanceMode m, bool landed, bool crashed) noexcept {
    if (crashed) {
        return Color{248, 81, 73, 255};
    }
    if (landed) {
        return Color{63, 185, 80, 255};
    }
    switch (m) {
        case GuidanceMode::COAST_DESCENT: return Color{139, 148, 158, 255};
        case GuidanceMode::TERMINAL_GUIDANCE: return Color{88, 166, 255, 255};
        case GuidanceMode::LEG_DEPLOY: return Color{210, 153, 34, 255};
        case GuidanceMode::FINAL_FLARE: return Color{163, 113, 247, 255};
        case GuidanceMode::TOUCHDOWN: return Color{63, 185, 80, 255};
    }
    return Color{139, 148, 158, 255};
}

inline void draw_panel(int x, int y, int w, int h, Color border = Color{48, 54, 61, 230}) {
    DrawRectangle(x, y, w, h, Color{13, 17, 23, 205});
    DrawRectangleLines(x, y, w, h, border);
}

inline void draw_hud(
    const SimSession& sim,
    const Renderer3D& renderer,
    const LQRController& lqr,
    bool paused,
    int screen_w,
    int screen_h) {
    const auto& st = sim.dyn.state;
    const auto& vp = sim.dyn.vehicle;
    const auto& ekf = sim.fc.ekf;
    const bool blackout = sim.is_gps_blackout();
    const double t = sim.clock.time();

    const double z_pad_cg = -vp.z_nozzle + vp.z_cg(st.mass);
    const double agl = std::max(0.0, st.pos_I[2] - z_pad_cg);
    const double radial = std::hypot(st.pos_I[0], st.pos_I[1]);
    const double speed = norm(st.vel_I);
    const double tilt_deg = tilt_angle(st.q) * (180.0 / kPi);
    const double prop_rem = std::max(0.0, st.mass - vp.dry_mass);
    const double prop_pct = 100.0 * (prop_rem / vp.prop_mass0);
    const double thrust = sim.dyn.current_thrust(sim.current_cmd);
    const double th_pct = 100.0 * (thrust / vp.thrust_max);

    const double ekf_pos_err = norm(ekf.pos_I - st.pos_I);
    const double raw_pos_err = norm(sim.fc.raw_pos_I - st.pos_I);
    const double ekf_att_err_deg = norm(rotation_error(ekf.q, st.q)) * (180.0 / kPi);
    const double raw_att_err_deg = norm(rotation_error(sim.fc.raw_q, st.q)) * (180.0 / kPi);
    const double nees15 = ekf.nees_15(
        st.pos_I, st.vel_I, st.q, sim.sensors.true_accel_bias, sim.sensors.true_gyro_bias);
    const Vec3 wind_I = sim.dyn.env.wind_I(st.pos_I[2], t);
    const double wind_mag = std::hypot(wind_I[0], wind_I[1]);

    // Top telemetry header bar
    draw_panel(14, 12, screen_w - 28, 46);
    char hdr[160];
    std::snprintf(hdr, sizeof(hdr), "HOPPER-GNC  |  %s", sim.config.name.c_str());
    DrawText(hdr, 26, 25, 19, Color{240, 246, 252, 255});

    // Mode pill
    const Color mode_col = guidance_badge_color(sim.fc.guidance.mode, sim.landed, sim.crashed);
    const char* mode_str = guidance_mode_name(sim.fc.guidance.mode);
    const int mode_x = screen_w / 2 + 25;
    DrawRectangle(mode_x, 20, 195, 30, Color{mode_col.r, mode_col.g, mode_col.b, 48});
    DrawRectangleLines(mode_x, 20, 195, 30, mode_col);
    DrawText(mode_str, mode_x + 12, 27, 15, mode_col);

    // GPS status pill
    const int gps_x = mode_x + 208;
    const Color gps_col = blackout ? Color{248, 81, 73, 255} : Color{63, 185, 80, 255};
    const char* gps_str = blackout ? "GPS: BLACKOUT" : "GPS: 10 Hz LOCK";
    DrawRectangle(gps_x, 20, 150, 30, Color{gps_col.r, gps_col.g, gps_col.b, 42});
    DrawRectangleLines(gps_x, 20, 150, 30, gps_col);
    DrawText(gps_str, gps_x + 12, 27, 15, gps_col);

    char time_buf[64];
    std::snprintf(time_buf, sizeof(time_buf), "T+ %5.2f s  %s", t, paused ? "[PAUSED]" : "");
    DrawText(time_buf, screen_w - 195, 26, 17,
             paused ? Color{210, 153, 34, 255} : Color{230, 237, 243, 255});

    // Left avionics panel
    draw_panel(14, 68, 295, 378);
    DrawText("FLIGHT TELEMETRY", 26, 78, 15, Color{88, 166, 255, 255});
    DrawLine(26, 98, 295, 98, Color{48, 54, 61, 255});

    auto line_kv = [](int x, int y, const char* key, const char* val, Color vc = Color{240, 246, 252, 255}) {
        DrawText(key, x, y, 14, Color{139, 148, 158, 255});
        DrawText(val, x + 148, y, 14, vc);
    };

    char b[64];
    int ly = 108;
    const int dy = 22;
    std::snprintf(b, sizeof(b), "%6.2f m", agl);
    line_kv(26, ly, "Altitude AGL:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%6.2f m/s", st.vel_I[2]);
    line_kv(26, ly, "Vertical Vel:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%6.2f m/s", speed);
    line_kv(26, ly, "Total Speed:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%6.2f m", radial);
    line_kv(26, ly, "Pad Radial Err:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%6.2f deg", tilt_deg);
    line_kv(26, ly, "Vehicle Tilt:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%5.1f kN (%4.0f%%)", thrust / 1000.0, th_pct);
    line_kv(26, ly, "Engine Thrust:", b,
            thrust > 100.0 ? Color{255, 195, 85, 255} : Color{139, 148, 158, 255});
    ly += dy;
    std::snprintf(b, sizeof(b), "%+5.1f / %+5.1f deg",
                  st.act.gimbal_x * 180.0 / kPi, st.act.gimbal_y * 180.0 / kPi);
    line_kv(26, ly, "TVC Gimbal X/Y:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%5.1f%%", st.act.leg_deploy * 100.0);
    line_kv(26, ly, "Landing Legs:", b,
            st.act.leg_deploy > 0.99 ? Color{63, 185, 80, 255} : Color{230, 237, 243, 255});
    ly += dy;
    std::snprintf(b, sizeof(b), "%6.1f N*m*s", st.act.rcs_impulse);
    line_kv(26, ly, "RCS Impulse:", b);
    ly += dy;
    std::snprintf(b, sizeof(b), "%5.1f m/s", wind_mag);
    line_kv(26, ly, "Crosswind:", b,
            wind_mag > 12.0 ? Color{210, 153, 34, 255} : Color{230, 237, 243, 255});
    ly += dy;
    std::snprintf(b, sizeof(b), "%.2e", lqr.max_dare_residual());
    line_kv(26, ly, "DARE Residual:", b, Color{57, 197, 207, 255});

    // Propellant gauge bar
    ly += 28;
    std::snprintf(b, sizeof(b), "Propellant: %.0f / %.0f kg (%.0f%%)", prop_rem, vp.prop_mass0, prop_pct);
    DrawText(b, 26, ly, 13, Color{139, 148, 158, 255});
    DrawRectangle(26, ly + 18, 266, 12, Color{33, 38, 45, 255});
    DrawRectangle(26, ly + 18, static_cast<int>(2.66 * prop_pct), 12, Color{57, 197, 207, 230});
    DrawRectangleLines(26, ly + 18, 266, 12, Color{48, 54, 61, 255});

    // Right panel: Navigation & Attitude/Gimbal Reticle
    const int rx = screen_w - 320;
    draw_panel(rx, 68, 306, 392);
    DrawText("NAVIGATION & ES-EKF", rx + 12, 78, 15, Color{57, 197, 207, 255});
    DrawLine(rx + 12, 98, rx + 294, 98, Color{48, 54, 61, 255});

    int ry = 108;
    std::snprintf(b, sizeof(b), "%5.3f m", ekf_pos_err);
    line_kv(rx + 12, ry, "ES-EKF Pos Err:", b, Color{57, 197, 207, 255});
    ry += dy;
    std::snprintf(b, sizeof(b), "%5.2f m", raw_pos_err);
    line_kv(rx + 12, ry, "Raw Sensor Err:", b, Color{248, 81, 73, 255});
    ry += dy;
    std::snprintf(b, sizeof(b), "%5.3f deg", ekf_att_err_deg);
    line_kv(rx + 12, ry, "ES-EKF Att Err:", b, Color{57, 197, 207, 255});
    ry += dy;
    std::snprintf(b, sizeof(b), "%5.2f deg", raw_att_err_deg);
    line_kv(rx + 12, ry, "Raw Gyro Drift:", b, Color{248, 81, 73, 255});
    ry += dy;
    std::snprintf(b, sizeof(b), "%5.2f", nees15);
    line_kv(rx + 12, ry, "15-DOF NEES:", b);
    ry += dy;
    std::snprintf(b, sizeof(b), "%s (%s)", camera_view_name(renderer.view_mode),
                  renderer.show_ekf_overlay ? "EKF ON" : "EKF OFF");
    line_kv(rx + 12, ry, "View / Overlay:", b, Color{210, 153, 34, 255});

    // Compact Attitude + TVC Gimbal Reticle
    const int cx = rx + 82;
    const int cy = 342;
    const int rad_ball = 54;
    const EulerZYX eul = euler_zyx(st.q);
    DrawCircle(cx, cy, static_cast<float>(rad_ball), Color{22, 27, 34, 255});
    DrawCircleLines(cx, cy, static_cast<float>(rad_ball), Color{88, 166, 255, 190});
    const float pitch_px = static_cast<float>(std::clamp(eul.pitch * 90.0, -40.0, 40.0));
    const float cr = static_cast<float>(std::cos(eul.roll));
    const float sr = static_cast<float>(std::sin(eul.roll));
    DrawLineEx(
        Vector2{static_cast<float>(cx) - 42.0f * cr, static_cast<float>(cy) + pitch_px - 42.0f * sr},
        Vector2{static_cast<float>(cx) + 42.0f * cr, static_cast<float>(cy) + pitch_px + 42.0f * sr},
        2.0f, Color{63, 185, 80, 230});
    DrawLine(cx - 10, cy, cx + 10, cy, Color{240, 246, 252, 220});
    DrawLine(cx, cy - 10, cx, cy + 10, Color{240, 246, 252, 220});
    DrawText("ATTITUDE", cx - 32, cy + 62, 12, Color{139, 148, 158, 255});

    // TVC Gimbal Box
    const int gx0 = rx + 225;
    const int gy0 = 342;
    const int g_box = 52;
    DrawRectangle(gx0 - g_box, gy0 - g_box, 2 * g_box, 2 * g_box, Color{22, 27, 34, 255});
    DrawRectangleLines(gx0 - g_box, gy0 - g_box, 2 * g_box, 2 * g_box, Color{48, 54, 61, 255});
    DrawLine(gx0 - g_box, gy0, gx0 + g_box, gy0, Color{48, 54, 61, 180});
    DrawLine(gx0, gy0 - g_box, gx0, gy0 + g_box, Color{48, 54, 61, 180});
    const float g_scale = static_cast<float>(g_box) / static_cast<float>(vp.gimbal_max);
    const int gpx = gx0 + static_cast<int>(st.act.gimbal_y * g_scale);
    const int gpy = gy0 - static_cast<int>(st.act.gimbal_x * g_scale);
    DrawCircle(gpx, gpy, 6.0f, Color{255, 195, 70, 245});
    DrawText("TVC +/-15d", gx0 - 34, gy0 + 62, 12, Color{139, 148, 158, 255});

    // Touchdown summary banner
    if (sim.finished) {
        const SimResult res = sim.summary();
        const int bw = 540;
        const int bh = 96;
        const int bx = (screen_w - bw) / 2;
        const int by = 72;
        const Color bcol = res.landed ? Color{63, 185, 80, 255} : Color{248, 81, 73, 255};
        draw_panel(bx, by, bw, bh, bcol);
        DrawText(res.landed ? "TOUCHDOWN CONFIRMED — PAD LANDING NOMINAL" : "TOUCHDOWN ANOMALY",
                 bx + 22, by + 14, 18, bcol);
        char sum_line[128];
        std::snprintf(sum_line, sizeof(sum_line),
                      "Radial: %.3f m  |  Speed: %.3f m/s  |  Tilt: %.2f deg  |  Prop Used: %.1f kg",
                      res.radial_error, res.touchdown_speed, res.touchdown_tilt_deg, res.prop_used);
        DrawText(sum_line, bx + 22, by + 48, 15, Color{240, 246, 252, 255});
    }

    // Bottom keybind bar
    draw_panel(14, screen_h - 42, screen_w - 28, 30);
    DrawText("[1-4] Presets   [C] Camera   [E] EKF/Raw Overlay   [G] 12 m/s Gust   "
             "[F] 5 s GPS Blackout   [Space] Pause   [R] Reset   [P] Screenshot   [Wheel] Zoom",
             28, screen_h - 34, 14, Color{139, 148, 158, 255});
}

}  // namespace hg
