#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "physics/vehicle.hpp"
#include "sim/simulation.hpp"

#include <raylib.h>
#include <rlgl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>

namespace hg {

enum class CameraViewMode {
    CHASE = 0,
    PAD_DECK = 1,
    GIMBAL_CLOSEUP = 2
};

inline const char* camera_view_name(CameraViewMode m) noexcept {
    switch (m) {
        case CameraViewMode::CHASE: return "CHASE";
        case CameraViewMode::PAD_DECK: return "PAD DECK";
        case CameraViewMode::GIMBAL_CLOSEUP: return "GIMBAL CLOSE-UP";
    }
    return "CHASE";
}

/// Maps ENU inertial vector (x, y, z) into Raylib Y-up right-handed coordinates (x, z, -y).
inline Vector3 enu_to_raylib(const Vec3& v) noexcept {
    return Vector3{
        static_cast<float>(v[0]),
        static_cast<float>(v[2]),
        static_cast<float>(-v[1])
    };
}

/// Maps ENU rotation matrix R_IB into Raylib world rotation R_r = C * R_IB * C^T.
inline Mat3 enu_rot_to_raylib(const Quat& q) noexcept {
    const Mat3 C{
        1.0,  0.0, 0.0,
        0.0,  0.0, 1.0,
        0.0, -1.0, 0.0
    };
    return C * R_IB(q) * transpose(C);
}

inline void push_body_transform(const Vec3& pos_I, const Quat& q) noexcept {
    const Vector3 pr = enu_to_raylib(pos_I);
    const Mat3 Rr = enu_rot_to_raylib(q);
    float m[16]{
        static_cast<float>(Rr(0, 0)), static_cast<float>(Rr(1, 0)), static_cast<float>(Rr(2, 0)), 0.0f,
        static_cast<float>(Rr(0, 1)), static_cast<float>(Rr(1, 1)), static_cast<float>(Rr(2, 1)), 0.0f,
        static_cast<float>(Rr(0, 2)), static_cast<float>(Rr(1, 2)), static_cast<float>(Rr(2, 2)), 0.0f,
        pr.x,                         pr.y,                         pr.z,                         1.0f
    };
    rlPushMatrix();
    rlMultMatrixf(m);
}

inline Vector3 body_geom_local_raylib(double x, double y, double z_g, double zcg) noexcept {
    return Vector3{
        static_cast<float>(x),
        static_cast<float>(z_g - zcg),
        static_cast<float>(-y)
    };
}

class Renderer3D {
public:
    CameraViewMode view_mode{CameraViewMode::CHASE};
    float zoom_scale{1.0f};
    float orbit_yaw{0.62f};
    float orbit_pitch{0.26f};
    bool show_ekf_overlay{true};

    std::deque<Vec3> trail_true{};
    std::deque<Vec3> trail_ekf{};
    std::deque<Vec3> trail_raw{};
    double last_trail_t{-1.0};

    void clear_trails() {
        trail_true.clear();
        trail_ekf.clear();
        trail_raw.clear();
        last_trail_t = -1.0;
    }

    void record_trail(const SimSession& sim) {
        const double t = sim.clock.time();
        if (last_trail_t < 0.0 || (t - last_trail_t) >= 0.08) {
            last_trail_t = t;
            trail_true.push_back(sim.dyn.state.pos_I);
            trail_ekf.push_back(sim.fc.ekf.pos_I);
            trail_raw.push_back(sim.fc.raw_pos_I);
            constexpr size_t kMaxPts = 450;
            if (trail_true.size() > kMaxPts) {
                trail_true.pop_front();
                trail_ekf.pop_front();
                trail_raw.pop_front();
            }
        }
    }

    Camera3D build_camera(const SimSession& sim) const noexcept {
        Camera3D cam{};
        cam.up = Vector3{0.0f, 1.0f, 0.0f};
        cam.fovy = 48.0f;
        cam.projection = CAMERA_PERSPECTIVE;

        const Vector3 p_cg = enu_to_raylib(sim.dyn.state.pos_I);
        const double zcg = sim.dyn.vehicle.z_cg(sim.dyn.state.mass);
        const Vector3 p_noz = enu_to_raylib(
            sim.dyn.vehicle.nozzle_inertial(sim.dyn.state.pos_I, sim.dyn.state.q, sim.dyn.state.mass));

        switch (view_mode) {
            case CameraViewMode::CHASE: {
                const float dist = 30.0f * zoom_scale;
                const float cy = std::cos(orbit_yaw);
                const float sy = std::sin(orbit_yaw);
                const float cp = std::cos(orbit_pitch);
                const float sp = std::sin(orbit_pitch);
                cam.target = Vector3{p_cg.x, std::max(p_cg.y - 1.0f, 1.5f), p_cg.z};
                cam.position = Vector3{
                    cam.target.x + dist * cp * cy,
                    std::max(1.2f, cam.target.y + dist * sp),
                    cam.target.z + dist * cp * sy
                };
                break;
            }
            case CameraViewMode::PAD_DECK: {
                const float dist = 24.0f * zoom_scale;
                cam.position = Vector3{
                    dist * std::cos(orbit_yaw),
                    2.6f,
                    dist * std::sin(orbit_yaw)
                };
                cam.target = Vector3{p_cg.x, std::max(p_cg.y, 3.0f), p_cg.z};
                cam.fovy = 52.0f;
                break;
            }
            case CameraViewMode::GIMBAL_CLOSEUP: {
                const float dist = 10.5f * zoom_scale;
                cam.target = Vector3{
                    p_noz.x,
                    std::max(0.5f, p_noz.y + 0.5f - static_cast<float>(0.0 * zcg)),
                    p_noz.z
                };
                cam.position = Vector3{
                    cam.target.x + dist * std::cos(orbit_yaw),
                    std::max(0.6f, cam.target.y + 1.8f * zoom_scale),
                    cam.target.z + dist * std::sin(orbit_yaw)
                };
                cam.fovy = 44.0f;
                break;
            }
        }
        return cam;
    }

    void render(const SimSession& sim, const Camera3D& cam) const {
        BeginMode3D(cam);

        draw_environment_and_pad(sim);
        draw_trails_and_guidance_arc(sim);
        draw_vehicle(sim);

        if (show_ekf_overlay) {
            const double zcg_est = sim.fc.vehicle.z_cg(sim.fc.mass_est);
            draw_wireframe_booster(
                sim.fc.raw_pos_I,
                sim.fc.raw_q,
                zcg_est,
                sim.dyn.state.act.leg_deploy,
                Color{248, 81, 73, 185});
            draw_wireframe_booster(
                sim.fc.ekf.pos_I,
                sim.fc.ekf.q,
                zcg_est,
                sim.dyn.state.act.leg_deploy,
                Color{57, 197, 207, 210});
        }

        draw_plume_and_rcs(sim);

        EndMode3D();
    }

private:
    static void draw_environment_and_pad(const SimSession& sim) {
        // Subtle ground plane and coordinate grid
        DrawPlane(Vector3{0.0f, -0.04f, 0.0f}, Vector2{400.0f, 400.0f}, Color{16, 21, 28, 255});
        for (int g = -120; g <= 120; g += 10) {
            const float gf = static_cast<float>(g);
            const Color col = (g == 0) ? Color{55, 72, 92, 180} : Color{32, 40, 52, 160};
            DrawLine3D(Vector3{gf, 0.0f, -120.0f}, Vector3{gf, 0.0f, 120.0f}, col);
            DrawLine3D(Vector3{-120.0f, 0.0f, gf}, Vector3{120.0f, 0.0f, gf}, col);
        }

        // 12 m diameter landing pad (radius 6.0 m)
        DrawCylinder(Vector3{0.0f, -0.15f, 0.0f}, 6.2f, 6.4f, 0.16f, 48, Color{42, 49, 58, 255});
        DrawCylinder(Vector3{0.0f, -0.02f, 0.0f}, 6.0f, 6.0f, 0.04f, 48, Color{58, 66, 78, 255});
        DrawCylinderWires(Vector3{0.0f, 0.02f, 0.0f}, 6.0f, 6.0f, 0.02f, 48, Color{240, 180, 55, 220});
        DrawCylinderWires(Vector3{0.0f, 0.025f, 0.0f}, 3.2f, 3.2f, 0.02f, 36, Color{88, 166, 255, 160});
        DrawCylinderWires(Vector3{0.0f, 0.028f, 0.0f}, 1.0f, 1.0f, 0.02f, 24, Color{63, 185, 80, 210});

        // Pad crosshairs & perimeter beacons
        DrawLine3D(Vector3{-5.5f, 0.03f, 0.0f}, Vector3{5.5f, 0.03f, 0.0f}, Color{220, 180, 60, 170});
        DrawLine3D(Vector3{0.0f, 0.03f, -5.5f}, Vector3{0.0f, 0.03f, 5.5f}, Color{220, 180, 60, 170});
        for (int k = 0; k < 8; ++k) {
            const float a = static_cast<float>(k) * (2.0f * PI / 8.0f);
            DrawSphere(Vector3{6.1f * std::cos(a), 0.10f, 6.1f * std::sin(a)}, 0.12f,
                       Color{63, 185, 80, 230});
        }

        // Vehicle shadow on pad deck
        const Vector3 p_r = enu_to_raylib(sim.dyn.state.pos_I);
        const float alt_fade = std::clamp(1.0f - p_r.y / 140.0f, 0.15f, 0.78f);
        const float shadow_r = 1.1f + 0.018f * std::max(0.0f, p_r.y);
        DrawCylinder(Vector3{p_r.x, 0.015f, p_r.z}, shadow_r, shadow_r, 0.01f, 24,
                     Color{4, 6, 10, static_cast<unsigned char>(190.0f * alt_fade)});

        // Live wind arrow anchored near pad edge (+9, 0, -9)
        const Vec3 w_I = sim.dyn.env.wind_I(sim.dyn.state.pos_I[2], sim.clock.time());
        const double w_mag = std::hypot(w_I[0], w_I[1]);
        const Vector3 w_origin{8.5f, 1.4f, -8.5f};
        DrawCylinder(Vector3{8.5f, 0.0f, -8.5f}, 0.06f, 0.08f, 1.4f, 10, Color{120, 132, 148, 255});
        if (w_mag > 0.2) {
            const Vector3 w_dir = enu_to_raylib(Vec3{w_I[0] / w_mag, w_I[1] / w_mag, 0.0});
            const float len = static_cast<float>(std::clamp(0.35 * w_mag, 0.8, 6.0));
            const Vector3 w_tip{
                w_origin.x + w_dir.x * len,
                w_origin.y,
                w_origin.z + w_dir.z * len
            };
            DrawCylinderEx(w_origin, w_tip, 0.07f, 0.07f, 8, Color{240, 175, 50, 245});
            const Vector3 w_head{
                w_tip.x + w_dir.x * 0.55f,
                w_tip.y,
                w_tip.z + w_dir.z * 0.55f
            };
            DrawCylinderEx(w_tip, w_head, 0.22f, 0.01f, 10, Color{255, 200, 75, 255});
        }
    }

    void draw_trails_and_guidance_arc(const SimSession& sim) const {
        auto draw_poly = [](const std::deque<Vec3>& pts, Color col) {
            if (pts.size() < 2) {
                return;
            }
            for (size_t i = 1; i < pts.size(); ++i) {
                DrawLine3D(enu_to_raylib(pts[i - 1]), enu_to_raylib(pts[i]), col);
            }
        };

        draw_poly(trail_true, Color{240, 246, 252, 165});
        if (show_ekf_overlay) {
            draw_poly(trail_raw, Color{248, 81, 73, 115});
            draw_poly(trail_ekf, Color{57, 197, 207, 150});

            // Predicted guidance arc from estimated state
            for (size_t i = 1; i < sim.fc.predicted_arc.size(); ++i) {
                const Color c = (i % 2 == 0) ? Color{63, 185, 80, 230} : Color{110, 225, 130, 180};
                DrawLine3D(
                    enu_to_raylib(sim.fc.predicted_arc[i - 1]),
                    enu_to_raylib(sim.fc.predicted_arc[i]),
                    c);
            }
        }
    }

    static void draw_vehicle(const SimSession& sim) {
        const auto& st = sim.dyn.state;
        const auto& vp = sim.dyn.vehicle;
        const double zcg = vp.z_cg(st.mass);

        push_body_transform(st.pos_I, st.q);

        // Cryo propellant tank (z = -5.6 to +3.6)
        const Vector3 tank_bot = body_geom_local_raylib(0.0, 0.0, -5.6, zcg);
        const Vector3 tank_top = body_geom_local_raylib(0.0, 0.0, 3.6, zcg);
        DrawCylinderEx(tank_bot, tank_top, 0.90f, 0.90f, 24, Color{228, 233, 240, 255});

        // Thermal accent band near mid-body
        const Vector3 band_b = body_geom_local_raylib(0.0, 0.0, -0.2, zcg);
        const Vector3 band_t = body_geom_local_raylib(0.0, 0.0, 0.35, zcg);
        DrawCylinderEx(band_b, band_t, 0.91f, 0.91f, 24, Color{38, 45, 56, 255});

        // Interstage ring (z = +3.6 to +5.2)
        const Vector3 is_top = body_geom_local_raylib(0.0, 0.0, 5.2, zcg);
        DrawCylinderEx(tank_top, is_top, 0.91f, 0.91f, 24, Color{42, 48, 58, 255});

        // Nose fairing (z = +5.2 to +7.0)
        const Vector3 nose_tip = body_geom_local_raylib(0.0, 0.0, 7.0, zcg);
        DrawCylinderEx(is_top, nose_tip, 0.90f, 0.22f, 24, Color{208, 214, 224, 255});

        // Aft engine skirt (z = -6.0 to -5.6)
        const Vector3 skirt_bot = body_geom_local_raylib(0.0, 0.0, -6.0, zcg);
        DrawCylinderEx(skirt_bot, tank_bot, 0.88f, 0.90f, 24, Color{48, 54, 64, 255});

        // 4 Grid fins at interstage (z = +4.4)
        for (int k = 0; k < 4; ++k) {
            const double az = static_cast<double>(k) * (0.5 * kPi);
            const Vector3 fin_root = body_geom_local_raylib(0.90 * std::cos(az), 0.90 * std::sin(az), 4.4, zcg);
            const Vector3 fin_tip = body_geom_local_raylib(1.65 * std::cos(az), 1.65 * std::sin(az), 4.4, zcg);
            DrawCylinderEx(fin_root, fin_tip, 0.10f, 0.10f, 6, Color{95, 105, 118, 255});
            DrawCube(fin_tip, 0.28f, 0.45f, 0.28f, Color{72, 82, 95, 255});
        }

        // 4 Articulating landing legs matching exact contact kinematics
        const double r_foot = VehicleParams::leg_foot_radius(st.act.leg_deploy);
        const double z_foot = VehicleParams::leg_foot_z(st.act.leg_deploy);
        for (int k = 0; k < 4; ++k) {
            const double az = 0.25 * kPi + static_cast<double>(k) * (0.5 * kPi);
            const double ca = std::cos(az);
            const double sa = std::sin(az);
            const Vector3 hinge = body_geom_local_raylib(0.88 * ca, 0.88 * sa, -5.6, zcg);
            const Vector3 upper = body_geom_local_raylib(0.88 * ca, 0.88 * sa, -2.9, zcg);
            const Vector3 foot = body_geom_local_raylib(r_foot * ca, r_foot * sa, z_foot, zcg);
            const Vector3 mid{
                0.5f * (hinge.x + foot.x),
                0.5f * (hinge.y + foot.y),
                0.5f * (hinge.z + foot.z)
            };

            DrawCylinderEx(hinge, foot, 0.08f, 0.06f, 8, Color{48, 54, 62, 255});
            DrawCylinderEx(upper, mid, 0.05f, 0.045f, 8, Color{155, 165, 178, 255});
            DrawCylinderEx(
                Vector3{foot.x, foot.y - 0.04f, foot.z},
                Vector3{foot.x, foot.y + 0.05f, foot.z},
                0.24f, 0.18f, 10, Color{65, 72, 84, 255});
        }

        // Gimbaled engine bell driven by true gimbal angles (a about +X_b, b about +Y_b)
        const Vector3 pivot = body_geom_local_raylib(0.0, 0.0, -5.85, zcg);
        rlPushMatrix();
        rlTranslatef(pivot.x, pivot.y, pivot.z);
        rlRotatef(static_cast<float>(st.act.gimbal_y * (180.0 / kPi)), 0.0f, 0.0f, -1.0f);
        rlRotatef(static_cast<float>(st.act.gimbal_x * (180.0 / kPi)), 1.0f, 0.0f, 0.0f);

        DrawCylinderEx(Vector3{0.0f, -1.15f, 0.0f}, Vector3{0.0f, 0.0f, 0.0f},
                       0.52f, 0.24f, 20, Color{68, 74, 84, 255});
        DrawCylinderWires(Vector3{0.0f, -1.15f, 0.0f}, 0.53f, 0.25f, 1.15f, 16,
                          Color{140, 150, 165, 200});
        rlPopMatrix();

        rlPopMatrix();
    }

    static void draw_wireframe_booster(
        const Vec3& pos_I,
        const Quat& q,
        double zcg,
        double leg_deploy,
        Color col) {
        push_body_transform(pos_I, q);

        const Vector3 tank_bot = body_geom_local_raylib(0.0, 0.0, -5.9, zcg);
        const Vector3 tank_top = body_geom_local_raylib(0.0, 0.0, 5.2, zcg);
        const Vector3 nose_tip = body_geom_local_raylib(0.0, 0.0, 7.0, zcg);

        // Longitudinal wireframe ribs
        for (int k = 0; k < 8; ++k) {
            const double a = static_cast<double>(k) * (0.25 * kPi);
            const double rx = 0.94 * std::cos(a);
            const double ry = 0.94 * std::sin(a);
            const Vector3 p0 = body_geom_local_raylib(rx, ry, -5.9, zcg);
            const Vector3 p1 = body_geom_local_raylib(rx, ry, 5.2, zcg);
            DrawLine3D(p0, p1, col);
            DrawLine3D(p1, nose_tip, col);
        }

        // Circumferential rings
        constexpr int kSeg = 16;
        const double ring_zs[4] = {-5.9, -1.5, 2.5, 5.2};
        for (double zr : ring_zs) {
            for (int k = 0; k < kSeg; ++k) {
                const double a0 = static_cast<double>(k) * (2.0 * kPi / kSeg);
                const double a1 = static_cast<double>(k + 1) * (2.0 * kPi / kSeg);
                DrawLine3D(
                    body_geom_local_raylib(0.94 * std::cos(a0), 0.94 * std::sin(a0), zr, zcg),
                    body_geom_local_raylib(0.94 * std::cos(a1), 0.94 * std::sin(a1), zr, zcg),
                    col);
            }
        }

        // Wireframe legs
        const double r_foot = VehicleParams::leg_foot_radius(leg_deploy);
        const double z_foot = VehicleParams::leg_foot_z(leg_deploy);
        for (int k = 0; k < 4; ++k) {
            const double az = 0.25 * kPi + static_cast<double>(k) * (0.5 * kPi);
            const Vector3 h = body_geom_local_raylib(0.90 * std::cos(az), 0.90 * std::sin(az), -5.6, zcg);
            const Vector3 f = body_geom_local_raylib(r_foot * std::cos(az), r_foot * std::sin(az), z_foot, zcg);
            DrawLine3D(h, f, col);
        }
        (void)tank_bot;
        (void)tank_top;

        rlPopMatrix();
    }

    static void draw_plume_and_rcs(const SimSession& sim) {
        const auto& st = sim.dyn.state;
        const auto& vp = sim.dyn.vehicle;
        const double zcg = vp.z_cg(st.mass);
        const double thrust = sim.dyn.current_thrust(sim.current_cmd);
        const double throttle_frac = std::clamp(thrust / vp.thrust_max, 0.0, 1.0);

        push_body_transform(st.pos_I, st.q);
        BeginBlendMode(BLEND_ADDITIVE);

        // 7-segment Mach-diamond exhaust plume
        if (thrust > 100.0) {
            const Vector3 pivot = body_geom_local_raylib(0.0, 0.0, -5.85, zcg);
            rlPushMatrix();
            rlTranslatef(pivot.x, pivot.y, pivot.z);
            rlRotatef(static_cast<float>(st.act.gimbal_y * (180.0 / kPi)), 0.0f, 0.0f, -1.0f);
            rlRotatef(static_cast<float>(st.act.gimbal_x * (180.0 / kPi)), 1.0f, 0.0f, 0.0f);

            const double flicker = 1.0 + 0.05 * std::sin(sim.clock.time() * 95.0);
            const float len_scale = static_cast<float>((4.5 + 8.5 * throttle_frac) * flicker);
            const float r_scale = static_cast<float>(0.48 + 0.26 * throttle_frac);

            struct PlumeSeg {
                float y_start;
                float y_end;
                float r0;
                float r1;
                Color col;
            };
            const std::array<PlumeSeg, 7> segs{{
                {-1.15f, -1.15f - 0.14f * len_scale, 0.44f * r_scale, 0.62f * r_scale, Color{255, 245, 210, 210}},
                {-1.15f - 0.10f * len_scale, -1.15f - 0.26f * len_scale, 0.62f * r_scale, 0.36f * r_scale, Color{255, 200, 95, 175}},
                {-1.15f - 0.24f * len_scale, -1.15f - 0.40f * len_scale, 0.34f * r_scale, 0.56f * r_scale, Color{255, 235, 160, 165}},
                {-1.15f - 0.38f * len_scale, -1.15f - 0.56f * len_scale, 0.54f * r_scale, 0.30f * r_scale, Color{255, 155, 55, 130}},
                {-1.15f - 0.54f * len_scale, -1.15f - 0.72f * len_scale, 0.28f * r_scale, 0.48f * r_scale, Color{255, 195, 100, 105}},
                {-1.15f - 0.70f * len_scale, -1.15f - 0.88f * len_scale, 0.46f * r_scale, 0.22f * r_scale, Color{230, 110, 40, 72}},
                {-1.15f - 0.84f * len_scale, -1.15f - 1.06f * len_scale, 0.38f * r_scale, 0.04f * r_scale, Color{160, 80, 180, 42}}
            }};
            for (const auto& s : segs) {
                DrawCylinderEx(Vector3{0.0f, s.y_end, 0.0f}, Vector3{0.0f, s.y_start, 0.0f},
                               s.r1, s.r0, 14, s.col);
            }
            rlPopMatrix();
        }

        // Cold-gas RCS nitrogen puffs at z_rcs = +6.2 m
        const Vec3 tau_rcs = clamp_rcs_torque(sim.current_cmd.rcs_torque_B, vp);
        auto draw_puff = [](const Vector3& base, const Vector3& dir, double strength) {
            if (strength < 0.05) {
                return;
            }
            const float len = static_cast<float>(0.6 + 1.4 * std::min(1.0, strength));
            const Vector3 tip{base.x + dir.x * len, base.y + dir.y * len, base.z + dir.z * len};
            DrawCylinderEx(base, tip, 0.05f, 0.22f, 8, Color{140, 220, 255, 145});
        };

        // Pitch torque (+X_b) uses thruster at +Z_rcs firing toward -Y_b (local +Z)
        if (std::abs(tau_rcs[0]) > 15.0) {
            const double s = std::abs(tau_rcs[0]) / vp.rcs_max_torque;
            if (tau_rcs[0] > 0.0) {
                draw_puff(body_geom_local_raylib(0.0, -0.85, vp.z_rcs, zcg), Vector3{0.0f, 0.0f, 1.0f}, s);
            } else {
                draw_puff(body_geom_local_raylib(0.0, 0.85, vp.z_rcs, zcg), Vector3{0.0f, 0.0f, -1.0f}, s);
            }
        }
        // Yaw torque (+Y_b) uses thruster at +Z_rcs firing toward +X_b
        if (std::abs(tau_rcs[1]) > 15.0) {
            const double s = std::abs(tau_rcs[1]) / vp.rcs_max_torque;
            if (tau_rcs[1] > 0.0) {
                draw_puff(body_geom_local_raylib(0.85, 0.0, vp.z_rcs, zcg), Vector3{1.0f, 0.0f, 0.0f}, s);
            } else {
                draw_puff(body_geom_local_raylib(-0.85, 0.0, vp.z_rcs, zcg), Vector3{-1.0f, 0.0f, 0.0f}, s);
            }
        }
        // Roll torque (+Z_b) fires tangential opposing couple at z_rcs
        if (std::abs(tau_rcs[2]) > 10.0) {
            const double s = std::abs(tau_rcs[2]) / vp.rcs_max_torque;
            const float sign = (tau_rcs[2] > 0.0) ? -1.0f : 1.0f;
            draw_puff(body_geom_local_raylib(0.85, 0.0, vp.z_rcs, zcg), Vector3{0.0f, 0.0f, sign}, s);
            draw_puff(body_geom_local_raylib(-0.85, 0.0, vp.z_rcs, zcg), Vector3{0.0f, 0.0f, -sign}, s);
        }

        EndBlendMode();
        rlPopMatrix();
    }
};

}  // namespace hg
