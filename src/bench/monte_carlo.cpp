#include "gnc/controller.hpp"
#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"
#include "sim/simulation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace hg {

struct RunRecord {
    uint64_t run_id{0};
    uint64_t seed{0};
    double x0{0.0};
    double y0{0.0};
    double z0{0.0};
    double vx0{0.0};
    double vy0{0.0};
    double vz0{0.0};
    double tilt0_deg{0.0};
    double mean_wind{0.0};
    double gust_peak{0.0};
    double turb_mult{1.0};
    double thrust_scale{1.0};
    int has_blackout{0};

    int landed{0};
    int crashed{0};
    int timed_out{0};
    int monotonic_phases{1};
    double flight_time{0.0};
    double radial_error{0.0};
    double touchdown_speed{0.0};
    double touchdown_vz{0.0};
    double touchdown_tilt_deg{0.0};
    double prop_used{0.0};
    double prop_remaining{0.0};
    double leg_deploy{0.0};
    double rcs_impulse{0.0};
    double max_pos_est_err{0.0};
    double max_att_est_err_deg{0.0};
    double max_dare_residual{0.0};
    uint64_t control_cycles{0};
};

inline ScenarioConfig build_dispersed_scenario(uint64_t run_id, uint64_t master_seed) {
    Rng rng = Rng::fork(master_seed, run_id);

    ScenarioConfig cfg{};
    cfg.name = "MC_" + std::to_string(run_id);
    cfg.seed = Rng::fork(master_seed ^ 0x5555555555555555ULL, run_id).next_u64();

    // Disc radius up to 60 m (area-uniform)
    const double r0 = 60.0 * std::sqrt(rng.uniform());
    const double az0 = rng.uniform(0.0, 2.0 * kPi);
    const double x0 = r0 * std::cos(az0);
    const double y0 = r0 * std::sin(az0);
    const double z0 = 640.0;

    const double vx0 = rng.uniform(-3.0, 3.0);
    const double vy0 = rng.uniform(-3.0, 3.0);
    const double vz0 = rng.uniform(-55.0, -45.0);

    // Initial tilt up to 15 deg with random azimuth & yaw
    const double tilt0_rad = rng.uniform(0.0, 15.0 * kPi / 180.0);
    const double tilt_az = rng.uniform(0.0, 2.0 * kPi);
    const double yaw0 = rng.uniform(-0.20, 0.20);
    const Quat q_yaw = Quat::from_axis_angle(Vec3{0.0, 0.0, 1.0}, yaw0);
    const Quat q_tilt = Quat::from_axis_angle(
        Vec3{std::cos(tilt_az), std::sin(tilt_az), 0.0}, tilt0_rad);

    cfg.initial_state.pos_I = Vec3{x0, y0, z0};
    cfg.initial_state.vel_I = Vec3{vx0, vy0, vz0};
    cfg.initial_state.q = (q_yaw * q_tilt).normalized();
    cfg.initial_state.omega_B = Vec3{0.0, 0.0, 0.0};
    cfg.initial_state.mass = 3000.0;

    cfg.thrust_scale = rng.uniform(0.97, 1.03);

    const double wind_mag = rng.uniform(0.0, 8.0);
    const double wind_az = rng.uniform(0.0, 2.0 * kPi);
    cfg.mean_wind_I = Vec3{wind_mag * std::cos(wind_az), wind_mag * std::sin(wind_az), 0.0};
    cfg.shear_ref_alt = 120.0;

    const double turb_mult = rng.uniform(0.5, 1.5);
    cfg.turb_sigma_u = 0.8 * turb_mult;
    cfg.turb_sigma_v = 0.8 * turb_mult;
    cfg.turb_sigma_w = 0.4 * turb_mult;

    const double gust_mag = rng.uniform(0.0, 16.0);
    const double gust_az = rng.uniform(0.0, 2.0 * kPi);
    const double gust_start = rng.uniform(4.0, 10.0);
    const double gust_dur = rng.uniform(3.0, 6.0);
    cfg.gusts.push_back(WindGust{
        gust_start,
        gust_dur,
        Vec3{gust_mag * std::cos(gust_az), gust_mag * std::sin(gust_az), 0.0}
    });

    if (rng.uniform() < 0.20) {
        cfg.gps_blackout_start = rng.uniform(5.0, 10.0);
        cfg.gps_blackout_duration = 5.0;
    }

    return cfg;
}

inline RunRecord make_record(
    uint64_t run_id,
    const ScenarioConfig& cfg,
    const SimResult& res,
    double max_dare_res) {
    RunRecord r{};
    r.run_id = run_id;
    r.seed = cfg.seed;
    r.x0 = cfg.initial_state.pos_I[0];
    r.y0 = cfg.initial_state.pos_I[1];
    r.z0 = cfg.initial_state.pos_I[2];
    r.vx0 = cfg.initial_state.vel_I[0];
    r.vy0 = cfg.initial_state.vel_I[1];
    r.vz0 = cfg.initial_state.vel_I[2];
    r.tilt0_deg = tilt_angle(cfg.initial_state.q) * (180.0 / kPi);
    r.mean_wind = norm(cfg.mean_wind_I);
    r.gust_peak = cfg.gusts.empty() ? 0.0 : norm(cfg.gusts.front().peak_vel_I);
    r.turb_mult = cfg.turb_sigma_u / 0.8;
    r.thrust_scale = cfg.thrust_scale;
    r.has_blackout = (cfg.gps_blackout_duration > 0.0) ? 1 : 0;

    r.landed = res.landed ? 1 : 0;
    r.crashed = res.crashed ? 1 : 0;
    r.timed_out = res.timed_out ? 1 : 0;
    r.monotonic_phases = res.monotonic_phases ? 1 : 0;
    r.flight_time = res.flight_time;
    r.radial_error = res.radial_error;
    r.touchdown_speed = res.touchdown_speed;
    r.touchdown_vz = res.touchdown_vz;
    r.touchdown_tilt_deg = res.touchdown_tilt_deg;
    r.prop_used = res.prop_used;
    r.prop_remaining = res.prop_remaining;
    r.leg_deploy = res.leg_deploy_at_end;
    r.rcs_impulse = res.rcs_impulse;
    r.max_pos_est_err = res.max_pos_est_err;
    r.max_att_est_err_deg = res.max_att_est_err_deg;
    r.max_dare_residual = max_dare_res;
    r.control_cycles = res.control_cycles;
    return r;
}

inline void write_records_csv(const std::filesystem::path& path, const std::vector<RunRecord>& recs) {
    std::ofstream out(path, std::ios::binary);
    out << std::fixed << std::setprecision(6);
    out << "run_id,seed,x0,y0,z0,vx0,vy0,vz0,tilt0_deg,mean_wind,gust_peak,turb_mult,"
           "thrust_scale,has_blackout,landed,crashed,timed_out,monotonic_phases,flight_time,"
           "radial_error,touchdown_speed,touchdown_vz,touchdown_tilt_deg,prop_used,"
           "prop_remaining,leg_deploy,rcs_impulse,max_pos_est_err,max_att_est_err_deg,"
           "max_dare_residual,control_cycles\n";
    for (const auto& r : recs) {
        out << r.run_id << ',' << r.seed << ','
            << r.x0 << ',' << r.y0 << ',' << r.z0 << ','
            << r.vx0 << ',' << r.vy0 << ',' << r.vz0 << ','
            << r.tilt0_deg << ',' << r.mean_wind << ',' << r.gust_peak << ','
            << r.turb_mult << ',' << r.thrust_scale << ',' << r.has_blackout << ','
            << r.landed << ',' << r.crashed << ',' << r.timed_out << ','
            << r.monotonic_phases << ',' << r.flight_time << ','
            << r.radial_error << ',' << r.touchdown_speed << ',' << r.touchdown_vz << ','
            << r.touchdown_tilt_deg << ',' << r.prop_used << ',' << r.prop_remaining << ','
            << r.leg_deploy << ',' << r.rcs_impulse << ',' << r.max_pos_est_err << ','
            << r.max_att_est_err_deg << ',' << std::scientific << r.max_dare_residual
            << std::fixed << ',' << r.control_cycles << '\n';
    }
}

struct SummaryStats {
    size_t total_runs{0};
    size_t landed_count{0};
    double success_rate_pct{0.0};
    double cep50_m{0.0};
    double cep90_m{0.0};
    double cep99_m{0.0};
    double radial_mean_m{0.0};
    double speed_mean_mps{0.0};
    double speed_p95_mps{0.0};
    double tilt_mean_deg{0.0};
    double tilt_p95_deg{0.0};
    double prop_mean_kg{0.0};
    double rcs_impulse_mean{0.0};
    double max_dare_residual{0.0};
};

inline double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

inline SummaryStats compute_summary(const std::vector<RunRecord>& recs) {
    SummaryStats s{};
    s.total_runs = recs.size();
    std::vector<double> radials;
    std::vector<double> speeds;
    std::vector<double> tilts;
    double prop_sum = 0.0;
    double rcs_sum = 0.0;

    for (const auto& r : recs) {
        s.max_dare_residual = std::max(s.max_dare_residual, r.max_dare_residual);
        if (r.landed) {
            ++s.landed_count;
            radials.push_back(r.radial_error);
            speeds.push_back(r.touchdown_speed);
            tilts.push_back(r.touchdown_tilt_deg);
            prop_sum += r.prop_used;
            rcs_sum += r.rcs_impulse;
        }
    }

    s.success_rate_pct = recs.empty()
                             ? 0.0
                             : 100.0 * static_cast<double>(s.landed_count) /
                                   static_cast<double>(recs.size());
    if (!radials.empty()) {
        std::sort(radials.begin(), radials.end());
        std::sort(speeds.begin(), speeds.end());
        std::sort(tilts.begin(), tilts.end());

        const double n = static_cast<double>(radials.size());
        s.cep50_m = percentile_sorted(radials, 0.50);
        s.cep90_m = percentile_sorted(radials, 0.90);
        s.cep99_m = percentile_sorted(radials, 0.99);
        s.radial_mean_m = std::accumulate(radials.begin(), radials.end(), 0.0) / n;
        s.speed_mean_mps = std::accumulate(speeds.begin(), speeds.end(), 0.0) / n;
        s.speed_p95_mps = percentile_sorted(speeds, 0.95);
        s.tilt_mean_deg = std::accumulate(tilts.begin(), tilts.end(), 0.0) / n;
        s.tilt_p95_deg = percentile_sorted(tilts, 0.95);
        s.prop_mean_kg = prop_sum / n;
        s.rcs_impulse_mean = rcs_sum / n;
    }
    return s;
}

inline void write_flight_telemetry_csv(const std::filesystem::path& path) {
    ScenarioConfig cfg = make_preset(3);
    cfg.name = "Preset 3 + 5 s GPS Blackout";
    cfg.gps_blackout_start = 8.0;
    cfg.gps_blackout_duration = 5.0;

    std::ofstream out(path, std::ios::binary);
    out << std::fixed << std::setprecision(6);
    out << "time,px,py,pz,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz,mass,thrust,gimbal_x,gimbal_y,"
           "leg_deploy,rcs_impulse,px_est,py_est,pz_est,vx_est,vy_est,vz_est,"
           "qw_est,qx_est,qy_est,qz_est,ba_x,ba_y,ba_z,bg_x,bg_y,bg_z,"
           "p_std_x,p_std_y,p_std_z,v_std_x,v_std_y,v_std_z,th_std_x,th_std_y,th_std_z,"
           "raw_px,raw_py,raw_pz,tilt_deg,tilt_est_deg,raw_tilt_deg,"
           "mode,gps_blackout,wind_x,wind_y,wind_z,pos_err,att_err_deg,nees_15,nees_3\n";

    LQRController lqr;
    const SimResult res = run_simulation(cfg, lqr, [&](const TelemetryRow& r) {
        const double tilt_deg = tilt_angle(r.q) * (180.0 / kPi);
        const double tilt_est_deg = tilt_angle(r.q_est) * (180.0 / kPi);
        const double raw_tilt_deg = tilt_angle(r.raw_q) * (180.0 / kPi);
        out << r.time << ','
            << r.pos_I[0] << ',' << r.pos_I[1] << ',' << r.pos_I[2] << ','
            << r.vel_I[0] << ',' << r.vel_I[1] << ',' << r.vel_I[2] << ','
            << r.q.w << ',' << r.q.x << ',' << r.q.y << ',' << r.q.z << ','
            << r.omega_B[0] << ',' << r.omega_B[1] << ',' << r.omega_B[2] << ','
            << r.mass << ',' << r.thrust << ',' << r.gimbal_x << ',' << r.gimbal_y << ','
            << r.leg_deploy << ',' << r.rcs_impulse << ','
            << r.pos_est_I[0] << ',' << r.pos_est_I[1] << ',' << r.pos_est_I[2] << ','
            << r.vel_est_I[0] << ',' << r.vel_est_I[1] << ',' << r.vel_est_I[2] << ','
            << r.q_est.w << ',' << r.q_est.x << ',' << r.q_est.y << ',' << r.q_est.z << ','
            << r.b_a_est[0] << ',' << r.b_a_est[1] << ',' << r.b_a_est[2] << ','
            << r.b_g_est[0] << ',' << r.b_g_est[1] << ',' << r.b_g_est[2] << ','
            << r.p_std[0] << ',' << r.p_std[1] << ',' << r.p_std[2] << ','
            << r.v_std[0] << ',' << r.v_std[1] << ',' << r.v_std[2] << ','
            << r.th_std[0] << ',' << r.th_std[1] << ',' << r.th_std[2] << ','
            << r.raw_pos_I[0] << ',' << r.raw_pos_I[1] << ',' << r.raw_pos_I[2] << ','
            << tilt_deg << ',' << tilt_est_deg << ',' << raw_tilt_deg << ','
            << static_cast<int>(r.mode) << ',' << (r.gps_blackout ? 1 : 0) << ','
            << r.wind_I[0] << ',' << r.wind_I[1] << ',' << r.wind_I[2] << ','
            << r.pos_err << ',' << r.att_err_deg << ',' << r.nees_15 << ',' << r.nees_3 << '\n';
    });

    std::printf("Preset 3 + 5s GPS blackout telemetry: landed=%d t=%.2fs r=%.3fm v=%.3fm/s tilt=%.3fdeg\n",
                res.landed ? 1 : 0, res.flight_time, res.radial_error,
                res.touchdown_speed, res.touchdown_tilt_deg);
}

}  // namespace hg

int main(int argc, char** argv) {
    using namespace hg;

    size_t runs = 500;
    unsigned int threads = std::thread::hardware_concurrency();
    if (threads == 0) {
        threads = 4;
    }
    std::string out_dir = "data";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--runs" && i + 1 < argc) {
            runs = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = static_cast<unsigned int>(std::stoul(argv[++i]));
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        }
    }
    threads = std::max(1U, threads);

    std::filesystem::create_directories(out_dir);
    constexpr uint64_t kMasterSeed = 20260101ULL;

    std::vector<ScenarioConfig> scenarios(runs);
    for (size_t i = 0; i < runs; ++i) {
        scenarios[i] = build_dispersed_scenario(i, kMasterSeed);
    }

    std::vector<RunRecord> lqr_recs(runs);
    std::vector<RunRecord> pid_recs(runs);
    std::atomic<size_t> next_idx{0};

    const auto mc_t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (unsigned int w = 0; w < threads; ++w) {
            workers.emplace_back([&]() {
                LQRController lqr;
                PIDController pid;
                while (true) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= runs) {
                        break;
                    }
                    const ScenarioConfig& cfg = scenarios[idx];
                    const SimResult r_lqr = run_simulation(cfg, lqr);
                    lqr_recs[idx] = make_record(idx, cfg, r_lqr, lqr.max_dare_residual());

                    const SimResult r_pid = run_simulation(cfg, pid);
                    pid_recs[idx] = make_record(idx, cfg, r_pid, 0.0);
                }
            });
        }
        for (auto& th : workers) {
            th.join();
        }
    }
    const auto mc_t1 = std::chrono::steady_clock::now();
    const double wall_time_s = std::chrono::duration<double>(mc_t1 - mc_t0).count();

    // Single-thread realtime factor & 400 Hz control-cycle microbenchmark
    const size_t st_sample = std::min<size_t>(runs, 8);
    double st_sim_s = 0.0;
    const auto st_t0 = std::chrono::steady_clock::now();
    {
        LQRController lqr;
        for (size_t i = 0; i < st_sample; ++i) {
            st_sim_s += run_simulation(scenarios[i], lqr).flight_time;
        }
    }
    const auto st_t1 = std::chrono::steady_clock::now();
    const double st_wall_s = std::chrono::duration<double>(st_t1 - st_t0).count();
    const double single_thread_rt_factor = (st_wall_s > 0.0) ? (st_sim_s / st_wall_s) : 0.0;

    // 400 Hz control cycle latency benchmark (FlightComputer::step_400hz with LQR)
    double control_us_per_cycle = 0.0;
    {
        FlightComputer fc;
        LQRController lqr;
        fc.reset(Vec3{10.0, -5.0, 180.0}, Vec3{-1.0, 0.5, -20.0}, Quat::identity(), 2800.0);
        lqr.reset();

        SensorFrame frame{};
        frame.tick = 5;
        frame.time = 0.0025;
        frame.imu.valid = true;
        frame.imu.dt = 0.0025;
        frame.imu.accel_B = Vec3{0.0, 0.0, 12.5};
        frame.imu.gyro_B = Vec3{0.01, -0.01, 0.002};

        constexpr int kCycles = 20000;
        volatile double sink = 0.0;
        const auto c0 = std::chrono::steady_clock::now();
        for (int k = 0; k < kCycles; ++k) {
            frame.tick = static_cast<uint64_t>((k + 1) * 5);
            frame.time = static_cast<double>(frame.tick) * kTick;
            const ActuatorCmd cmd = fc.step_400hz(frame, lqr);
            sink = cmd.gimbal_x + cmd.throttle;
        }
        const auto c1 = std::chrono::steady_clock::now();
        (void)sink;
        const double total_us = std::chrono::duration<double, std::micro>(c1 - c0).count();
        control_us_per_cycle = total_us / static_cast<double>(kCycles);
    }

    const SummaryStats sum_lqr = compute_summary(lqr_recs);
    const SummaryStats sum_pid = compute_summary(pid_recs);

    double total_sim_s = 0.0;
    for (const auto& r : lqr_recs) {
        total_sim_s += r.flight_time;
    }
    for (const auto& r : pid_recs) {
        total_sim_s += r.flight_time;
    }
    const double flights_per_s = (wall_time_s > 0.0)
                                     ? (static_cast<double>(2 * runs) / wall_time_s)
                                     : 0.0;

    const std::filesystem::path out_root(out_dir);
    write_records_csv(out_root / "monte_carlo_lqr.csv", lqr_recs);
    write_records_csv(out_root / "monte_carlo_pid.csv", pid_recs);
    write_flight_telemetry_csv(out_root / "flight_telemetry.csv");

    {
        std::ofstream sout(out_root / "monte_carlo_summary.csv", std::ios::binary);
        sout << std::fixed << std::setprecision(6);
        sout << "controller,total_runs,landed_count,success_rate_pct,cep50_m,cep90_m,cep99_m,"
                "radial_mean_m,speed_mean_mps,speed_p95_mps,tilt_mean_deg,tilt_p95_deg,"
                "prop_mean_kg,rcs_impulse_mean,max_dare_residual,threads,wall_time_s,"
                "flights_per_s,total_sim_s,single_thread_rt_factor,control_us_per_cycle\n";
        auto emit = [&](const char* name, const SummaryStats& s) {
            sout << name << ',' << s.total_runs << ',' << s.landed_count << ','
                 << s.success_rate_pct << ',' << s.cep50_m << ',' << s.cep90_m << ','
                 << s.cep99_m << ',' << s.radial_mean_m << ',' << s.speed_mean_mps << ','
                 << s.speed_p95_mps << ',' << s.tilt_mean_deg << ',' << s.tilt_p95_deg << ','
                 << s.prop_mean_kg << ',' << s.rcs_impulse_mean << ','
                 << std::scientific << s.max_dare_residual << std::fixed << ','
                 << threads << ',' << wall_time_s << ',' << flights_per_s << ','
                 << total_sim_s << ',' << single_thread_rt_factor << ','
                 << control_us_per_cycle << '\n';
        };
        emit("LQR", sum_lqr);
        emit("PID", sum_pid);
    }

    std::printf("\n=== Monte Carlo Summary (%zu paired runs, %u threads, %.2fs wall, %.2f flights/s) ===\n",
                runs, threads, wall_time_s, flights_per_s);
    std::printf("Single-thread RT factor: %.1fx | 400 Hz control latency: %.2f us/cycle\n",
                single_thread_rt_factor, control_us_per_cycle);
    std::printf("LQR: %zu/%zu (%.2f%%) | CEP50=%.3fm CEP90=%.3fm CEP99=%.3fm | v_mean=%.3fm/s tilt_mean=%.3fdeg | prop=%.1fkg | max_dare=%.2e\n",
                sum_lqr.landed_count, sum_lqr.total_runs, sum_lqr.success_rate_pct,
                sum_lqr.cep50_m, sum_lqr.cep90_m, sum_lqr.cep99_m,
                sum_lqr.speed_mean_mps, sum_lqr.tilt_mean_deg, sum_lqr.prop_mean_kg,
                sum_lqr.max_dare_residual);
    std::printf("PID: %zu/%zu (%.2f%%) | CEP50=%.3fm CEP90=%.3fm CEP99=%.3fm | v_mean=%.3fm/s tilt_mean=%.3fdeg | prop=%.1fkg\n",
                sum_pid.landed_count, sum_pid.total_runs, sum_pid.success_rate_pct,
                sum_pid.cep50_m, sum_pid.cep90_m, sum_pid.cep99_m,
                sum_pid.speed_mean_mps, sum_pid.tilt_mean_deg, sum_pid.prop_mean_kg);

    return 0;
}
