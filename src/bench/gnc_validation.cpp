#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"

#include <cmath>
#include <cstdio>
#include <string>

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

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = (argc > 1) ? argv[1] : "all";

    if (mode == "math" || mode == "all") {
        run_math();
    } else {
        std::printf("Unknown validation mode: %s\n", mode.c_str());
        return 2;
    }

    std::printf("Validation summary: %d checks, %d failures\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
