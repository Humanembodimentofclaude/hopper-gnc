#include "gnc/controller.hpp"
#include "render/hud.hpp"
#include "render/renderer3d.hpp"
#include "sim/simulation.hpp"

#include <raylib.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>

namespace {

bool save_render_texture_png(RenderTexture2D target, const std::filesystem::path& path) {
    Image img = LoadImageFromTexture(target.texture);
    ImageFlipVertical(&img);
    const bool ok = ExportImage(img, path.string().c_str());
    UnloadImage(img);
    return ok;
}

int capture_validation_screenshots() {
    using namespace hg;
    constexpr int kW = 1600;
    constexpr int kH = 900;

    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_HIDDEN | FLAG_MSAA_4X_HINT);
    InitWindow(kW, kH, "hopper-gnc offscreen capture");
    if (!IsWindowReady()) {
        std::printf("Failed to initialize hidden window for screenshot capture.\n");
        return 1;
    }

    std::filesystem::create_directories("docs/screenshots");
    RenderTexture2D rt = LoadRenderTexture(kW, kH);

    // 1. Landing Approach screenshot: Preset 1 below 45 m showing deployed legs, plume, and gimbal
    {
        SimSession sim;
        LQRController lqr;
        sim.reset(make_preset(1), lqr);
        Renderer3D renderer;
        renderer.view_mode = CameraViewMode::CHASE;
        renderer.orbit_yaw = 0.78f;
        renderer.orbit_pitch = 0.10f;
        renderer.zoom_scale = 1.10f;
        renderer.show_ekf_overlay = true;

        while (!sim.finished) {
            sim.step_tick(lqr);
            renderer.record_trail(sim);
            if (sim.dyn.state.pos_I[2] < 14.0 && sim.dyn.state.act.leg_deploy > 0.99) {
                break;
            }
        }

        Camera3D cam = renderer.build_camera(sim);
        cam.target.y = std::max(3.5f, cam.target.y - 2.5f);
        cam.position.y = std::max(4.5f, cam.position.y + 1.5f);
        BeginTextureMode(rt);
        ClearBackground(Color{11, 15, 22, 255});
        renderer.render(sim, cam);
        draw_hud(sim, renderer, lqr, false, kW, kH);
        EndTextureMode();

        const auto out_path = std::filesystem::path("docs/screenshots/landing_approach.png");
        if (!save_render_texture_png(rt, out_path)) {
            std::printf("Failed to save %s\n", out_path.string().c_str());
            UnloadRenderTexture(rt);
            CloseWindow();
            return 1;
        }
        std::printf("Captured %s (alt=%.2f m, legs=%.2f, thrust=%.0f N)\n",
                    out_path.string().c_str(), sim.dyn.state.pos_I[2],
                    sim.dyn.state.act.leg_deploy, sim.dyn.current_thrust(sim.current_cmd));
    }

    // 2. EKF Sensor Ghosts screenshot: Preset 4 during 5 s GPS blackout separating crimson & cyan
    {
        SimSession sim;
        LQRController lqr;
        sim.reset(make_preset(4), lqr);
        Renderer3D renderer;
        renderer.view_mode = CameraViewMode::CHASE;
        renderer.orbit_yaw = 0.65f;
        renderer.orbit_pitch = 0.22f;
        renderer.zoom_scale = 1.05f;
        renderer.show_ekf_overlay = true;

        while (!sim.finished) {
            sim.step_tick(lqr);
            renderer.record_trail(sim);
            if (sim.clock.time() >= 11.6) {
                break;
            }
        }

        const Camera3D cam = renderer.build_camera(sim);
        BeginTextureMode(rt);
        ClearBackground(Color{11, 15, 22, 255});
        renderer.render(sim, cam);
        draw_hud(sim, renderer, lqr, false, kW, kH);
        EndTextureMode();

        const auto out_path = std::filesystem::path("docs/screenshots/ekf_sensor_ghosts.png");
        if (!save_render_texture_png(rt, out_path)) {
            std::printf("Failed to save %s\n", out_path.string().c_str());
            UnloadRenderTexture(rt);
            CloseWindow();
            return 1;
        }
        std::printf("Captured %s (t=%.2f s, raw_err=%.2f m, ekf_err=%.3f m)\n",
                    out_path.string().c_str(), sim.clock.time(),
                    norm(sim.fc.raw_pos_I - sim.dyn.state.pos_I),
                    norm(sim.fc.ekf.pos_I - sim.dyn.state.pos_I));
    }

    UnloadRenderTexture(rt);
    CloseWindow();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace hg;

    double auto_exit_sec = -1.0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--capture-screenshots") {
            return capture_validation_screenshots();
        }
        if (arg == "--smoke" && i + 1 < argc) {
            auto_exit_sec = std::stod(argv[++i]);
        }
    }

    constexpr int kInitW = 1440;
    constexpr int kInitH = 860;
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(kInitW, kInitH, "hopper-gnc | 6-DOF Rocket Propulsive Landing & GNC");
    SetTargetFPS(60);

    int current_preset = 1;
    SimSession sim;
    LQRController lqr;
    sim.reset(make_preset(current_preset), lqr);
    Renderer3D renderer;
    renderer.record_trail(sim);

    bool paused = false;
    double sim_accum = 0.0;
    int screenshot_idx = 1;
    double wall_elapsed = 0.0;

    while (!WindowShouldClose()) {
        const float frame_dt = std::min(GetFrameTime(), 0.05f);
        wall_elapsed += static_cast<double>(frame_dt);
        if (auto_exit_sec > 0.0 && wall_elapsed >= auto_exit_sec) {
            break;
        }

        // Keyboard controls
        if (IsKeyPressed(KEY_ONE)) {
            current_preset = 1;
            sim.reset(make_preset(1), lqr);
            renderer.clear_trails();
            renderer.record_trail(sim);
            sim_accum = 0.0;
        } else if (IsKeyPressed(KEY_TWO)) {
            current_preset = 2;
            sim.reset(make_preset(2), lqr);
            renderer.clear_trails();
            renderer.record_trail(sim);
            sim_accum = 0.0;
        } else if (IsKeyPressed(KEY_THREE)) {
            current_preset = 3;
            sim.reset(make_preset(3), lqr);
            renderer.clear_trails();
            renderer.record_trail(sim);
            sim_accum = 0.0;
        } else if (IsKeyPressed(KEY_FOUR)) {
            current_preset = 4;
            sim.reset(make_preset(4), lqr);
            renderer.clear_trails();
            renderer.record_trail(sim);
            sim_accum = 0.0;
        } else if (IsKeyPressed(KEY_R)) {
            sim.reset(make_preset(current_preset), lqr);
            renderer.clear_trails();
            renderer.record_trail(sim);
            sim_accum = 0.0;
        } else if (IsKeyPressed(KEY_SPACE)) {
            paused = !paused;
        } else if (IsKeyPressed(KEY_E)) {
            renderer.show_ekf_overlay = !renderer.show_ekf_overlay;
        } else if (IsKeyPressed(KEY_C)) {
            const int next = (static_cast<int>(renderer.view_mode) + 1) % 3;
            renderer.view_mode = static_cast<CameraViewMode>(next);
        } else if (IsKeyPressed(KEY_G)) {
            sim.trigger_gust(4.0, Vec3{12.0, 0.0, 0.0});
        } else if (IsKeyPressed(KEY_F)) {
            sim.trigger_gps_blackout(5.0);
        } else if (IsKeyPressed(KEY_P)) {
            std::filesystem::create_directories("docs/screenshots");
            char fname[128];
            std::snprintf(fname, sizeof(fname), "docs/screenshots/capture_%03d.png", screenshot_idx++);
            TakeScreenshot(fname);
        }

        // Mouse wheel zoom & left-drag orbit
        const float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) {
            renderer.zoom_scale = std::clamp(renderer.zoom_scale * (1.0f - 0.1f * wheel), 0.30f, 4.5f);
        }
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            const Vector2 md = GetMouseDelta();
            renderer.orbit_yaw -= 0.006f * md.x;
            renderer.orbit_pitch = std::clamp(renderer.orbit_pitch + 0.006f * md.y, -0.15f, 1.35f);
        }

        // Advance simulation in real time using exact 0.5 ms ticks
        if (!paused && !sim.finished) {
            sim_accum += static_cast<double>(frame_dt);
            constexpr int kMaxTicksPerFrame = 80;
            int steps = 0;
            while (sim_accum >= kTick && !sim.finished && steps < kMaxTicksPerFrame) {
                sim.step_tick(lqr);
                renderer.record_trail(sim);
                sim_accum -= kTick;
                ++steps;
            }
        }

        const int w = GetScreenWidth();
        const int h = GetScreenHeight();
        const Camera3D cam = renderer.build_camera(sim);

        BeginDrawing();
        ClearBackground(Color{11, 15, 22, 255});
        renderer.render(sim, cam);
        draw_hud(sim, renderer, lqr, paused, w, h);
        EndDrawing();
    }

    CloseWindow();
    return 0;
}
