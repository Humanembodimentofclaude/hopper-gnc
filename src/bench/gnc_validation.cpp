#include "gnc/flight_computer.hpp"

#ifdef HG_DYNAMICS_HPP
#error "Header isolation violation: flight_computer.hpp must never include dynamics.hpp"
#endif

#include "gnc/es_ekf.hpp"
#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"
#include "physics/actuators.hpp"
#include "physics/dynamics.hpp"
#include "physics/environment.hpp"
#include "physics/vehicle.hpp"
#include "sensors/sensor_suite.hpp"
#include "sim/simulation.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_true(const char* name, bool cond) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("[FAIL] %s\n", name);
    }
}

void check_near(const char* name, double actual, double expected, double tol) {
    ++g_checks;
    const double err = std::abs(actual - expected);
    if (!(err <= tol) || std::isnan(err)) {
        ++g_failures;
        std::printf("[FAIL] %s: actual=%.16g expected=%.16g err=%.3e tol=%.3e\n",
                    name, actual, expected, err, tol);
    }
}

void check_zero(const char* name, double err, double tol) {
    check_near(name, err, 0.0, tol);
}

// Compile-time verification of constexpr Mat/Vec operations.
constexpr bool verify_constexpr_linalg() {
    using namespace hg;
    constexpr Vec3 a{1.0, 2.0, 3.0};
    constexpr Vec3 b{4.0, -5.0, 6.0};
    constexpr Vec3 c = a + b;
    constexpr Vec3 d = b - a;
    constexpr Vec3 s = 2.0 * a;
    constexpr double dt = dot(a, b);
    constexpr Vec3 cr = cross(a, b);
    constexpr Mat3 sk = skew(a);
    constexpr Vec3 sk_b = sk * b;
    constexpr Mat3 id = identity<3>();
    constexpr Mat3 z = zero<3, 3>();
    constexpr Mat3 dg = diag(Vec3{2.0, 3.0, 4.0});
    constexpr double tr = trace(dg);
    constexpr Mat3 ot = outer(a, b);
    constexpr Mat3 sym = symmetrize(ot);
    constexpr double nrm = norm(Vec3{3.0, 4.0, 0.0});
    constexpr double fn = frobenius_norm(id);
    constexpr Mat<2, 2> blk = block<2, 2>(dg, 1, 1);

    Mat<4, 4> m = identity<4>();
    set_block(m, 1, 1, blk);

    return c[0] == 5.0 && c[1] == -3.0 && c[2] == 9.0 &&
           d[0] == 3.0 && d[1] == -7.0 && d[2] == 3.0 &&
           s[0] == 2.0 && s[1] == 4.0 && s[2] == 6.0 &&
           dt == 12.0 &&
           cr[0] == 27.0 && cr[1] == 6.0 && cr[2] == -13.0 &&
           sk_b[0] == cr[0] && sk_b[1] == cr[1] && sk_b[2] == cr[2] &&
           id(0, 0) == 1.0 && z(2, 2) == 0.0 &&
           tr == 9.0 &&
           sym(0, 1) == sym(1, 0) &&
           nrm == 5.0 &&
           fn > 1.7320508 && fn < 1.7320509 &&
           m(1, 1) == 3.0 && m(2, 2) == 4.0;
}

static_assert(verify_constexpr_linalg(), "Constexpr linalg verification failed");

void run_math() {
    using namespace hg;
    std::printf("=== Math Validation ===\n");

    check_true("constexpr_linalg", verify_constexpr_linalg());

    // 6x6 matrix inversion
    {
        Rng rng(20260101ULL);
        Mat<6, 6> A{};
        for (size_t i = 0; i < 6; ++i) {
            for (size_t j = 0; j < 6; ++j) {
                A(i, j) = rng.uniform(-2.0, 2.0);
            }
            A(i, i) += 6.0;
        }
        const auto inv_res = inverse(A);
        check_true("inverse_6x6_ok", inv_res.ok);
        check_zero("inverse_6x6_right", frobenius_norm(A * inv_res.inv - identity<6>()), 1e-12);
        check_zero("inverse_6x6_left", frobenius_norm(inv_res.inv * A - identity<6>()), 1e-12);

        Mat<6, 6> singular = A;
        for (size_t j = 0; j < 6; ++j) {
            singular(3, j) = 2.0 * singular(1, j);
        }
        check_true("inverse_6x6_singular_rejected", !inverse(singular).ok);
    }

    // 6x6 Cholesky + linear solve
    {
        Rng rng(777ULL);
        Mat<6, 6> M{};
        Vec<6> b{};
        for (size_t i = 0; i < 6; ++i) {
            b[i] = rng.uniform(-5.0, 5.0);
            for (size_t j = 0; j < 6; ++j) {
                M(i, j) = rng.uniform(-1.5, 1.5);
            }
        }
        const Mat<6, 6> A = symmetrize(transpose(M) * M) + 0.5 * identity<6>();
        const auto chol = cholesky(A);
        check_true("cholesky_6x6_ok", chol.ok);
        check_zero("cholesky_6x6_factor",
                   frobenius_norm(chol.L * transpose(chol.L) - A), 1e-12);
        const Vec<6> x = cholesky_solve(chol.L, b);
        check_zero("cholesky_6x6_solve", norm(A * x - b), 1e-12);

        Mat<6, 6> non_spd = A;
        non_spd(2, 2) = -0.1;
        check_true("cholesky_non_spd_rejected", !cholesky(non_spd).ok);
    }

    // Quaternion / SO(3) identities
    {
        Rng rng(9911ULL);
        for (int i = 0; i < 10; ++i) {
            const Vec3 axis{rng.normal(), rng.normal(), rng.normal()};
            const double angle = rng.uniform(0.01, kPi - 0.05);
            const Quat q = Quat::from_axis_angle(axis, angle);
            const Mat3 R = R_IB(q);

            check_zero("R_IB_orthonormal", frobenius_norm(transpose(R) * R - identity<3>()), 1e-12);
            const double det = R(0, 0) * (R(1, 1) * R(2, 2) - R(1, 2) * R(2, 1)) -
                               R(0, 1) * (R(1, 0) * R(2, 2) - R(1, 2) * R(2, 0)) +
                               R(0, 2) * (R(1, 0) * R(2, 1) - R(1, 1) * R(2, 0));
            check_near("R_IB_det", det, 1.0, 1e-12);

            const Vec3 v{rng.normal(), rng.normal(), rng.normal()};
            check_zero("quat_sandwich_vs_R_IB", norm(rotate(q, v) - R * v), 1e-12);

            const Quat q_back = Quat::from_matrix(R);
            check_zero("from_matrix_roundtrip", frobenius_norm(R_IB(q_back) - R), 1e-12);

            const Vec3 rv = axis * (angle / norm(axis));
            const Quat q_exp = Quat::exp(rv);
            check_zero("exp_log_roundtrip", norm(Quat::log(q_exp) - rv), 1e-12);

            const Vec3 a{rng.normal(), rng.normal(), rng.normal()};
            const Vec3 b_vec{rng.normal(), rng.normal(), rng.normal()};
            check_zero("skew_cross_equiv", norm(skew(a) * b_vec - cross(a, b_vec)), 1e-12);
        }

        // Tiny rotation vector exp/log round-trip
        const Vec3 tiny{1e-10, -2e-10, 3e-10};
        check_zero("exp_log_tiny", norm(Quat::log(Quat::exp(tiny)) - tiny), 1e-15);

        // Euler ZYX round-trips
        const double yaws[] = {0.0, 0.45, -1.7, 2.8};
        const double pitches[] = {0.0, 0.3, -0.8, 1.1};
        const double rolls[] = {0.0, -0.5, 1.2, -2.4};
        for (int i = 0; i < 4; ++i) {
            const Quat q_e = from_euler_zyx(yaws[i], pitches[i], rolls[i]);
            const EulerZYX e_back = euler_zyx(q_e);
            const Quat q_e2 = from_euler_zyx(e_back.yaw, e_back.pitch, e_back.roll);
            check_zero("euler_zyx_roundtrip", frobenius_norm(R_IB(q_e2) - R_IB(q_e)), 1e-12);
        }

        // Error injection and shortest-path rotation error
        const Quat q_base = from_euler_zyx(0.6, -0.3, 0.4);
        const Vec3 d1{4.0e-4, -5.0e-4, 3.0e-4};
        const Vec3 d2{-1.0e-7, 2.0e-7, -1.5e-7};
        check_zero("inject_rotation_error_1e-3",
                   norm(rotation_error(q_base, inject(q_base, d1)) - d1), 1e-9);
        check_zero("inject_rotation_error_tiny",
                   norm(rotation_error(q_base, inject(q_base, d2)) - d2), 1e-12);

        // Shortest-path across negative hemisphere
        const Quat q_neg{-q_base.w, -q_base.x, -q_base.y, -q_base.z};
        check_zero("rotation_error_antipodal", norm(rotation_error(q_base, q_neg)), 1e-12);
    }

    // DARE Benchmark 1: Scalar analytical root (A=1, B=1, Q=1, R=1 => P = (1 + sqrt(5)) / 2)
    {
        const Mat<1, 1> A{1.0};
        const Mat<1, 1> B{1.0};
        const Mat<1, 1> Q{1.0};
        const Mat<1, 1> R{1.0};
        const auto res = solve_dare(A, B, Q, R);
        const double p_exact = 0.5 * (1.0 + std::sqrt(5.0));
        check_true("dare_scalar_converged", res.converged);
        check_zero("dare_scalar_residual", res.residual, 1e-12);
        check_near("dare_scalar_root", res.P(0, 0), p_exact, 1e-12);
    }

    // DARE Benchmark 2: Double integrator at dt=0.0025 with k=-3.75
    {
        constexpr double dt = 0.0025;
        constexpr double k = -3.75;
        const Mat<2, 2> A{1.0, dt, 0.0, 1.0};
        const Mat<2, 1> B{0.5 * k * dt * dt, k * dt};
        const Mat<2, 2> Q = diag(Mat<2, 1>{5.0e6, 1.0e3});
        const Mat<1, 1> R{1.0};
        const auto res = solve_dare(A, B, Q, R);
        check_true("dare_double_int_converged", res.converged);
        check_zero("dare_double_int_residual", res.residual, 1e-10);

        const Mat<2, 2> A_cl = A - B * res.K;
        Mat<2, 2> A_pow = identity<2>();
        for (int i = 0; i < 200; ++i) {
            A_pow = A_pow * A_cl;
        }
        check_zero("dare_double_int_decay_200", frobenius_norm(A_pow), 1e-6);
    }

    // DARE Benchmark 3: Seeded 4-state / 2-input controllable system
    {
        Rng rng(424242ULL);
        Mat<4, 4> A{};
        Mat<4, 2> B{};
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                A(i, j) = (i == j ? 1.0 : 0.0) + 0.08 * rng.normal();
            }
            B(i, 0) = rng.uniform(-0.5, 0.5);
            B(i, 1) = rng.uniform(-0.5, 0.5);
        }
        // Ensure strong coupling across all 4 states
        A(0, 1) += 0.25;
        A(2, 3) += 0.25;
        B(1, 0) += 0.8;
        B(3, 1) += 0.8;

        const Mat<4, 4> Q = diag(Mat<4, 1>{5.0, 2.0, 5.0, 2.0});
        const Mat<2, 2> R = diag(Mat<2, 1>{0.5, 0.5});
        const auto res = solve_dare(A, B, Q, R);
        check_true("dare_4x2_converged", res.converged);
        check_zero("dare_4x2_residual", res.residual, 1e-10);

        const Mat<4, 4> A_cl = A - B * res.K;
        Mat<4, 4> A_pow = identity<4>();
        for (int i = 0; i < 128; ++i) {
            A_pow = A_pow * A_cl;
        }
        const double rho_bound = std::pow(frobenius_norm(A_pow), 1.0 / 128.0);
        check_true("dare_4x2_spectral_radius_lt_1", rho_bound < 1.0);
    }
}

void run_physics() {
    using namespace hg;
    std::printf("=== Physics Validation ===\n");

    // 1. Free-fall position/velocity error < 1e-10 (fixed 1 ms and mixed 1 ms / 0.5 ms steps)
    {
        const Vec3 p0{10.0, -20.0, 500.0};
        const Vec3 v0{3.0, -4.0, 15.0};
        const double T = 5.0;

        Dynamics dyn_fixed;
        dyn_fixed.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.pos_I = p0;
        st0.vel_I = v0;
        st0.mass = 2600.0;
        dyn_fixed.reset(st0);
        const ActuatorCmd off_cmd{};
        for (int i = 0; i < 5000; ++i) {
            dyn_fixed.step(off_cmd, 0.001);
        }

        const Vec3 g_vec{0.0, 0.0, -dyn_fixed.env.gravity};
        const Vec3 p_exact = p0 + v0 * T + 0.5 * g_vec * (T * T);
        const Vec3 v_exact = v0 + g_vec * T;
        check_zero("freefall_fixed_pos_err", norm(dyn_fixed.state.pos_I - p_exact), 1e-10);
        check_zero("freefall_fixed_vel_err", norm(dyn_fixed.state.vel_I - v_exact), 1e-10);
        const auto imu_ff = dyn_fixed.take_imu_increments();
        check_zero("freefall_imu_dv_zero", norm(imu_ff.dv_B), 1e-12);

        Dynamics dyn_mixed;
        dyn_mixed.env.aero_enabled = false;
        dyn_mixed.reset(st0);
        // Pattern summing to 2.5 ms per cycle: 1 ms + 1 ms + 0.5 ms (2000 cycles = 5.0 s)
        for (int i = 0; i < 2000; ++i) {
            dyn_mixed.step(off_cmd, 0.001);
            dyn_mixed.step(off_cmd, 0.001);
            dyn_mixed.step(off_cmd, 0.0005);
        }
        check_zero("freefall_mixed_pos_err", norm(dyn_mixed.state.pos_I - p_exact), 1e-10);
        check_zero("freefall_mixed_vel_err", norm(dyn_mixed.state.vel_I - v_exact), 1e-10);
    }

    // 2. 10 s torque-free rigid-body conservation (< 1e-10)
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.pos_I = Vec3{0.0, 0.0, 1000.0};
        st0.q = from_euler_zyx(0.3, -0.5, 0.8);
        st0.omega_B = Vec3{0.6, -0.4, 1.2};
        st0.mass = 2600.0;
        dyn.reset(st0);

        const Mat3 I0 = dyn.vehicle.inertia(st0.mass);
        const Vec3 L_B0 = I0 * st0.omega_B;
        const double L_mag0 = norm(L_B0);
        const double ke0 = 0.5 * dot(st0.omega_B, L_B0);
        const Vec3 L_I0 = R_IB(st0.q) * L_B0;

        const ActuatorCmd off_cmd{};
        for (int i = 0; i < 10000; ++i) {
            dyn.step(off_cmd, 0.001);
        }

        const Mat3 I_end = dyn.vehicle.inertia(dyn.state.mass);
        const Vec3 L_B_end = I_end * dyn.state.omega_B;
        const double L_mag_end = norm(L_B_end);
        const double ke_end = 0.5 * dot(dyn.state.omega_B, L_B_end);
        const Vec3 L_I_end = R_IB(dyn.state.q) * L_B_end;

        check_zero("torque_free_L_mag_rel", std::abs(L_mag_end - L_mag0) / L_mag0, 1e-10);
        check_zero("torque_free_KE_rel", std::abs(ke_end - ke0) / ke0, 1e-10);
        check_zero("torque_free_L_inertial_rel", norm(L_I_end - L_I0) / L_mag0, 1e-10);
        check_near("torque_free_quat_norm", dyn.state.q.norm(), 1.0, 1e-12);
    }

    // 3. TVC torque sign & small-angle accuracy (< 2%)
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.mass = 2800.0;
        st0.act.throttle = 1.0;
        const double a = 0.04;
        const double b = -0.03;
        st0.act.gimbal_x = a;
        st0.act.gimbal_y = b;
        dyn.reset(st0);

        ActuatorCmd cmd{};
        cmd.engine_on = true;
        cmd.throttle = 1.0;
        cmd.gimbal_x = a;
        cmd.gimbal_y = b;

        const double dt = 0.001;
        dyn.step(cmd, dt);

        const double L = dyn.vehicle.z_nozzle - dyn.vehicle.z_cg(st0.mass);
        const double T = dyn.vehicle.thrust_max;
        const double It = dyn.vehicle.inertia(st0.mass)(0, 0);
        const double k = L * T / It;
        const double alpha_x_expected = k * a;
        const double alpha_y_expected = k * b;
        const double alpha_x_actual = dyn.state.omega_B[0] / dt;
        const double alpha_y_actual = dyn.state.omega_B[1] / dt;

        check_true("tvc_lever_arm_negative", L < 0.0);
        check_true("tvc_pitch_sign", alpha_x_actual < 0.0);
        check_true("tvc_yaw_sign", alpha_y_actual > 0.0);
        check_zero("tvc_small_angle_x_rel",
                   std::abs(alpha_x_actual - alpha_x_expected) / std::abs(alpha_x_expected), 0.02);
        check_zero("tvc_small_angle_y_rel",
                   std::abs(alpha_y_actual - alpha_y_expected) / std::abs(alpha_y_expected), 0.02);
    }

    // 4. Mass depletion (< 1e-6)
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.mass = 3000.0;
        st0.act.throttle = 0.8;
        dyn.reset(st0);

        ActuatorCmd cmd{};
        cmd.engine_on = true;
        cmd.throttle = 0.8;
        for (int i = 0; i < 5000; ++i) {
            dyn.step(cmd, 0.001);
        }
        const double thrust = 0.8 * dyn.vehicle.thrust_max;
        const double mdot = -thrust / (dyn.vehicle.isp * dyn.vehicle.g0);
        const double expected_mass = 3000.0 + mdot * 5.0;
        check_near("mass_depletion", dyn.state.mass, expected_mass, 1e-6);
    }

    // 5. Throttle 63.2% step time constant & 35% floor
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.mass = 3000.0;
        st0.act.throttle = 0.0;
        dyn.reset(st0);

        ActuatorCmd cmd{};
        cmd.engine_on = true;
        cmd.throttle = 1.0;
        for (int i = 0; i < 80; ++i) {  // 80 ms = 1 * tau
            dyn.step(cmd, 0.001);
        }
        check_near("throttle_tau_63pct", dyn.state.act.throttle, 1.0 - std::exp(-1.0), 1e-4);

        cmd.throttle = 0.1;  // below 0.35 floor
        for (int i = 0; i < 1000; ++i) {
            dyn.step(cmd, 0.001);
        }
        check_near("throttle_min_floor", dyn.state.act.throttle, dyn.vehicle.throttle_min, 1e-4);
    }

    // 6. Gimbal rate/angle clamps
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.mass = 3000.0;
        dyn.reset(st0);

        ActuatorCmd cmd{};
        cmd.gimbal_x = 0.8;  // way above 15 deg
        cmd.gimbal_y = -0.8;
        double max_obs_angle = 0.0;
        double max_obs_rate = 0.0;
        double prev_x = 0.0;
        for (int i = 0; i < 1500; ++i) {
            dyn.step(cmd, 0.001);
            max_obs_angle = std::max(max_obs_angle, std::abs(dyn.state.act.gimbal_x));
            max_obs_rate = std::max(max_obs_rate, std::abs(dyn.state.act.gimbal_xdot));
            const double fd_rate = std::abs(dyn.state.act.gimbal_x - prev_x) / 0.001;
            max_obs_rate = std::max(max_obs_rate, fd_rate);
            prev_x = dyn.state.act.gimbal_x;
        }
        check_true("gimbal_angle_clamp", max_obs_angle <= dyn.vehicle.gimbal_max + 1e-9);
        check_true("gimbal_rate_clamp", max_obs_rate <= dyn.vehicle.gimbal_rate_max + 1e-6);
        check_near("gimbal_settled_at_max", dyn.state.act.gimbal_x, dyn.vehicle.gimbal_max, 1e-4);
        check_near("gimbal_y_settled_at_min", dyn.state.act.gimbal_y, -dyn.vehicle.gimbal_max, 1e-4);
    }

    // 7. CG / inertia bounds
    {
        VehicleParams vp;
        check_near("z_cg_dry", vp.z_cg(vp.dry_mass), vp.z_cg_dry, 1e-12);
        check_near("z_cg_wet", vp.z_cg(vp.wet_mass()), vp.z_cg_wet, 1e-12);
        const Mat3 I_dry = vp.inertia(vp.dry_mass);
        const Mat3 I_mid = vp.inertia(0.5 * (vp.dry_mass + vp.wet_mass()));
        const Mat3 I_wet = vp.inertia(vp.wet_mass());
        check_true("inertia_monotonic_It", I_dry(0, 0) < I_mid(0, 0) && I_mid(0, 0) < I_wet(0, 0));
        check_true("inertia_monotonic_Izz", I_dry(2, 2) < I_mid(2, 2) && I_mid(2, 2) < I_wet(2, 2));
        check_true("inertia_It_gt_Izz", I_wet(0, 0) > I_wet(2, 2));
    }

    // 8. Leg deployment geometry & ground contact
    {
        Dynamics dyn;
        dyn.env.aero_enabled = false;
        RigidBodyState st0{};
        st0.pos_I = Vec3{0.0, 0.0, 100.0};
        st0.mass = 3000.0;
        dyn.reset(st0);

        check_near("leg_stowed_radius", VehicleParams::leg_foot_radius(0.0), 0.9, 1e-12);
        check_near("leg_stowed_z", VehicleParams::leg_foot_z(0.0), -6.4, 1e-12);
        check_near("leg_deployed_radius", VehicleParams::leg_foot_radius(1.0), 2.6, 1e-12);
        check_near("leg_deployed_z", VehicleParams::leg_foot_z(1.0), -7.0, 1e-12);

        ActuatorCmd cmd{};
        cmd.legs_deploy = true;
        for (int i = 0; i < 1500; ++i) {
            dyn.step(cmd, 0.001);
        }
        check_near("leg_deploy_full_1500ms", dyn.state.act.leg_deploy, 1.0, 1e-9);
        cmd.legs_deploy = false;
        for (int i = 0; i < 200; ++i) {
            dyn.step(cmd, 0.001);
        }
        check_near("leg_deploy_monotonic", dyn.state.act.leg_deploy, 1.0, 1e-9);

        const double z_pad_cg = 7.0 + dyn.vehicle.z_cg(3000.0);
        check_true("leg_contact_below",
                   dyn.vehicle.leg_contact_any(Vec3{0.0, 0.0, z_pad_cg - 0.001}, Quat::identity(), 3000.0, 1.0));
        check_true("leg_contact_above",
                   !dyn.vehicle.leg_contact_any(Vec3{0.0, 0.0, z_pad_cg + 0.001}, Quat::identity(), 3000.0, 1.0));
        check_true("stowed_nozzle_hits_before_legs",
                   !dyn.vehicle.leg_contact_any(Vec3{0.0, 0.0, z_pad_cg - 0.05}, Quat::identity(), 3000.0, 0.0) &&
                   dyn.vehicle.ground_contact_any(Vec3{0.0, 0.0, z_pad_cg - 0.05}, Quat::identity(), 3000.0, 0.0));
    }

    // 9. Vertical drag magnitude (< 1e-9)
    {
        VehicleParams vp;
        Environment env;
        env.aero_enabled = true;
        const Vec3 pos{0.0, 0.0, 1000.0};
        const Vec3 vel{0.0, 0.0, -50.0};
        const AeroOutput aero = env.compute_aero(pos, vel, Quat::identity(), Vec3{0.0, 0.0, 0.0}, 2800.0, 0.0, vp);
        const double rho = 1.225 * std::exp(-1000.0 / 8500.0);
        const double s_ax = kPi * 0.9 * 0.9;
        const double f_expected = 0.5 * rho * 0.6 * s_ax * 50.0 * 50.0;
        check_zero("vertical_drag_force_err", norm(aero.force_B - Vec3{0.0, 0.0, f_expected}), 1e-9);
        check_zero("vertical_drag_torque_zero", norm(aero.torque_B), 1e-12);
    }
}

void run_ekf() {
    using namespace hg;
    std::printf("=== EKF Validation ===\n");

    struct TruthSample {
        uint64_t tick{};
        double time{};
        Vec3 pos_I{};
        Vec3 vel_I{};
        Quat q{};
        double mass{};
        double leg_deploy{};
        double throttle{};
        Vec3 dv_B{};
        Vec3 dtheta_B{};
        double imu_dt{};
    };

    // Deterministic 40 s descending truth trace with sinusoidal gimbal/RCS and Dryden wind.
    Dynamics dyn;
    dyn.env.aero_enabled = true;
    dyn.env.mean_wind_I = Vec3{3.0, -2.0, 0.0};
    dyn.env.turb_sigma_u = 1.5;
    dyn.env.turb_sigma_v = 1.5;
    dyn.env.turb_sigma_w = 0.8;
    dyn.env.seed(555ULL);

    RigidBodyState st0{};
    st0.pos_I = Vec3{0.0, 0.0, 290.0};
    st0.vel_I = Vec3{0.0, 0.0, -2.5};
    st0.q = Quat::identity();
    st0.mass = 3000.0;
    st0.act.throttle = 0.62;
    dyn.reset(st0);

    std::vector<TruthSample> trace;
    trace.reserve(16001);

    constexpr uint64_t kTotalTicks = 80000ULL;  // 40.0 s at 0.5 ms tick
    for (uint64_t tick = 0; tick <= kTotalTicks; ++tick) {
        const double t = static_cast<double>(tick) * kTick;

        if ((tick % 5ULL) == 0ULL) {
            const ImuIncrements inc = (tick == 0) ? ImuIncrements{Vec3{}, Vec3{}, 0.0}
                                                  : dyn.take_imu_increments();
            trace.push_back(TruthSample{
                tick,
                t,
                dyn.state.pos_I,
                dyn.state.vel_I,
                dyn.state.q,
                dyn.state.mass,
                dyn.state.act.leg_deploy,
                dyn.state.act.throttle,
                inc.dv_B,
                inc.dtheta_B,
                inc.dt
            });
        }
        if (tick == kTotalTicks) {
            break;
        }

        // Smooth closed-loop attitude & descent tracking for rich multi-axis excitation
        const EulerZYX eul = euler_zyx(dyn.state.q);
        const double pitch_ref = 0.07 * std::sin(0.6 * t);
        const double roll_ref = 0.06 * std::cos(0.85 * t);
        const double yaw_rate_ref = 0.15 * std::sin(0.4 * t);

        // Remember k = L*T/I_t < 0: positive roll error uses positive gimbal_x to damp
        const double err_roll = eul.roll - roll_ref;
        const double err_pitch = eul.pitch - pitch_ref;
        ActuatorCmd cmd{};
        cmd.engine_on = true;
        const double hover_th = (dyn.state.mass * dyn.env.gravity) / dyn.vehicle.thrust_max;
        cmd.throttle = std::clamp(hover_th - 0.08 * (dyn.state.vel_I[2] + 2.5), 0.35, 0.95);
        cmd.gimbal_x = 1.8 * err_roll + 0.9 * dyn.state.omega_B[0];
        cmd.gimbal_y = 1.8 * err_pitch + 0.9 * dyn.state.omega_B[1];
        cmd.rcs_torque_B = Vec3{
            30.0 * std::sin(0.7 * t),
            30.0 * std::cos(0.55 * t),
            120.0 * (yaw_rate_ref - dyn.state.omega_B[2])
        };

        dyn.step(cmd, kTick);
    }

    check_true("ekf_trace_descends_into_radar_range",
               trace.back().pos_I[2] < 210.0 && trace.back().pos_I[2] > 150.0);

    // Run 50 Monte Carlo sensor seeds (100..149)
    double total_nees_15 = 0.0;
    double total_nees_3 = 0.0;
    uint64_t nees_samples = 0;

    double blackout_pos_sq_sum = 0.0;
    uint64_t blackout_samples = 0;

    double post_recovery_pos_sq_sum = 0.0;
    uint64_t post_recovery_samples = 0;

    double max_sym_err = 0.0;
    double max_quat_norm_err = 0.0;
    bool all_chol_ok = true;

    for (uint64_t seed = 100ULL; seed <= 149ULL; ++seed) {
        SensorSuite sensors;
        sensors.reset(seed);

        Rng init_rng = Rng::fork(seed, 999ULL);
        constexpr double sig_p0 = 1.5;
        constexpr double sig_v0 = 0.12;
        constexpr double sig_th0 = 0.008;

        const Vec3 p0 = trace[0].pos_I + Vec3{
            init_rng.normal(0.0, sig_p0),
            init_rng.normal(0.0, sig_p0),
            init_rng.normal(0.0, sig_p0)
        };
        const Vec3 v0 = trace[0].vel_I + Vec3{
            init_rng.normal(0.0, sig_v0),
            init_rng.normal(0.0, sig_v0),
            init_rng.normal(0.0, sig_v0)
        };
        const Vec3 th0{
            init_rng.normal(0.0, sig_th0),
            init_rng.normal(0.0, sig_th0),
            init_rng.normal(0.0, sig_th0)
        };
        const Quat q0 = inject(trace[0].q, th0);

        EsEkf ekf;
        ekf.reset(p0, v0, q0, sig_p0, sig_v0, sig_th0);

        double m_est = trace[0].mass;

        for (size_t idx = 0; idx < trace.size(); ++idx) {
            const TruthSample& tr = trace[idx];
            const bool gps_blackout = (tr.time >= 20.0 && tr.time < 25.0);

            if (idx > 0) {
                const double th_meas = tr.throttle;
                const double mdot = -th_meas * dyn.vehicle.thrust_max /
                                    (dyn.vehicle.isp * dyn.vehicle.g0);
                m_est = std::max(dyn.vehicle.dry_mass, m_est + mdot * tr.imu_dt);
            }

            const SensorFrame frame = sensors.sample(
                tr.tick,
                tr.time,
                tr.pos_I,
                tr.vel_I,
                tr.q,
                tr.mass,
                tr.leg_deploy,
                tr.throttle,
                tr.dv_B,
                tr.dtheta_B,
                tr.imu_dt,
                gps_blackout,
                dyn.vehicle);

            if (frame.imu.valid) {
                ekf.predict(frame.imu, dyn.env.gravity);
            }
            if (frame.baro.valid) {
                ekf.update_baro(frame.baro);
            }
            if (frame.radar.valid) {
                ekf.update_radar(frame.radar, dyn.vehicle.z_nozzle - dyn.vehicle.z_cg(m_est));
            }
            if (frame.gps.valid) {
                ekf.update_gps(frame.gps);
            }

            if ((tr.tick % 40ULL) == 0ULL) {
                max_sym_err = std::max(max_sym_err, frobenius_norm(ekf.P - transpose(ekf.P)));
                max_quat_norm_err = std::max(max_quat_norm_err, std::abs(ekf.q.norm() - 1.0));
                if (!cholesky(ekf.P).ok) {
                    all_chol_ok = false;
                }

                total_nees_15 += ekf.nees_15(
                    tr.pos_I, tr.vel_I, tr.q,
                    sensors.true_accel_bias, sensors.true_gyro_bias);
                total_nees_3 += ekf.nees_pos(tr.pos_I);
                ++nees_samples;

                const double pos_err_sq = norm_sq(ekf.pos_I - tr.pos_I);
                if (tr.time >= 20.0 && tr.time < 25.0) {
                    blackout_pos_sq_sum += pos_err_sq;
                    ++blackout_samples;
                }
                if (tr.time >= 27.0 && tr.time <= 28.0) {
                    post_recovery_pos_sq_sum += pos_err_sq;
                    ++post_recovery_samples;
                }
            }
        }
    }

    const double avg_nees_15 = total_nees_15 / static_cast<double>(nees_samples);
    const double avg_nees_3 = total_nees_3 / static_cast<double>(nees_samples);
    const double blackout_rms = std::sqrt(blackout_pos_sq_sum / static_cast<double>(blackout_samples));
    const double recovery_rms = std::sqrt(post_recovery_pos_sq_sum / static_cast<double>(post_recovery_samples));

    std::printf("  50-seed ES-EKF metrics: NEES_15=%.3f, NEES_pos=%.3f, "
                "blackout_RMS=%.3f m, recovery_2s_RMS=%.3f m\n",
                avg_nees_15, avg_nees_3, blackout_rms, recovery_rms);

    check_true("ekf_P_symmetric", max_sym_err < 1e-12);
    check_true("ekf_P_cholesky_spd", all_chol_ok);
    check_true("ekf_quat_unit_norm", max_quat_norm_err < 1e-12);
    check_true("ekf_nees_15_in_bounds", avg_nees_15 >= 10.5 && avg_nees_15 <= 21.0);
    check_true("ekf_nees_pos_in_bounds", avg_nees_3 >= 2.1 && avg_nees_3 <= 4.5);
    check_true("ekf_blackout_rms_lt_2.5", blackout_rms < 2.5);
    check_true("ekf_recovery_2s_rms_lt_1.5", recovery_rms < 1.5);
}

void run_landing() {
    using namespace hg;
    std::printf("=== Guidance, Control & Landing Validation ===\n");

    // 1. Attitude step damping (10 deg initial tilt -> < 1 deg within 2.5 s) & DARE residual < 1e-10
    {
        auto test_step = [](Controller& ctrl, const char* tag) {
            Dynamics dyn;
            dyn.env.aero_enabled = false;
            RigidBodyState st0{};
            st0.pos_I = Vec3{0.0, 0.0, 500.0};
            st0.q = from_euler_zyx(0.0, 6.0 * kPi / 180.0, -3.0 * kPi / 180.0);
            st0.mass = 2600.0;
            st0.act.throttle = (2600.0 * dyn.env.gravity) / dyn.vehicle.thrust_max;
            dyn.reset(st0);
            ctrl.reset();

            ActuatorCmd cmd{};
            for (int tick = 0; tick < 8000; ++tick) {  // 4.0 s at 0.5 ms
                if ((tick % 5) == 0) {
                    ControllerContext ctx{};
                    ctx.pos_est_I = dyn.state.pos_I;
                    ctx.vel_est_I = dyn.state.vel_I;
                    ctx.q_est = dyn.state.q;
                    ctx.omega_est_B = dyn.state.omega_B;
                    ctx.mass_est = dyn.state.mass;
                    ctx.thrust_est = dyn.state.act.throttle * dyn.vehicle.thrust_max;
                    ctx.a_cmd_I = Vec3{0.0, 0.0, dyn.env.gravity};
                    ctx.engine_on = true;
                    ctx.legs_deploy = false;
                    ctx.dt = 0.0025;
                    cmd = ctrl.compute(ctx, dyn.vehicle);
                }
                dyn.step(cmd, kTick);
            }
            const double tilt_deg = tilt_angle(dyn.state.q) * (180.0 / kPi);
            const double rate_dps = norm(dyn.state.omega_B) * (180.0 / kPi);
            std::printf("  %s attitude response (4.0 s): tilt=%.3f deg, |omega|=%.3f deg/s\n",
                        tag, tilt_deg, rate_dps);
            check_true((std::string(tag) + "_step_damped_tilt").c_str(), tilt_deg < 1.0);
            check_true((std::string(tag) + "_step_damped_rate").c_str(), rate_dps < 2.0);
        };

        LQRController lqr;
        PIDController pid;
        test_step(lqr, "LQR");
        check_true("lqr_step_dare_residual", lqr.max_dare_residual() < 1e-10);
        test_step(pid, "PID");
    }

    // 2. Closed-loop landing validation on Presets 1-4 with LQR
    for (int preset = 1; preset <= 4; ++preset) {
        const ScenarioConfig cfg = make_preset(preset);
        LQRController lqr;
        const SimResult res = run_simulation(cfg, lqr);

        std::printf("  %s -> landed=%d t=%.2fs r=%.3fm v=%.3fm/s vz=%.3fm/s tilt=%.3fdeg legs=%.3f mode=%s\n",
                    cfg.name.c_str(),
                    res.landed ? 1 : 0,
                    res.flight_time,
                    res.radial_error,
                    res.touchdown_speed,
                    res.touchdown_vz,
                    res.touchdown_tilt_deg,
                    res.leg_deploy_at_end,
                    guidance_mode_name(res.final_mode));

        const std::string pfx = "preset_" + std::to_string(preset);
        check_true((pfx + "_landed").c_str(), res.landed);
        check_true((pfx + "_monotonic").c_str(), res.monotonic_phases);
        check_true((pfx + "_legs_deployed").c_str(), res.leg_deploy_at_end > 0.99);
        check_true((pfx + "_touchdown_mode").c_str(), res.final_mode == GuidanceMode::TOUCHDOWN);
        check_true((pfx + "_dare_residual").c_str(), lqr.max_dare_residual() < 1e-10);

        if (preset == 1) {
            check_true("preset_1_radial_lt_0.25", res.radial_error < 0.25);
            check_true("preset_1_speed_lt_1.2", res.touchdown_speed < 1.2);
            check_true("preset_1_tilt_lt_2.0", res.touchdown_tilt_deg < 2.0);
        } else {
            check_true((pfx + "_radial_lt_2.0").c_str(), res.radial_error < 2.0);
            check_true((pfx + "_speed_lt_1.5").c_str(), res.touchdown_speed < 1.5);
            check_true((pfx + "_tilt_lt_5.0").c_str(), res.touchdown_tilt_deg < 5.0);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";

    bool ran = false;
    if (mode == "math" || mode == "all") {
        run_math();
        ran = true;
    }
    if (mode == "physics" || mode == "all") {
        run_physics();
        ran = true;
    }
    if (mode == "ekf" || mode == "all") {
        run_ekf();
        ran = true;
    }
    if (mode == "landing" || mode == "all") {
        run_landing();
        ran = true;
    }
    if (!ran) {
        std::printf("Unknown validation mode: %s\n", mode.c_str());
        return 2;
    }

    std::printf("Validation summary: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
