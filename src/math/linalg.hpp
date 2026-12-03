#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>

namespace hg {

inline constexpr double kPi = 3.1415926535897932384626433832795;

namespace detail {

constexpr double abs_ce(double x) noexcept {
    return x < 0.0 ? -x : x;
}

constexpr double sqrt_ce(double x) noexcept {
    if (x <= 0.0) {
        return 0.0;
    }
    if (std::is_constant_evaluated()) {
        double g = x >= 1.0 ? x : 1.0;
        for (int i = 0; i < 64; ++i) {
            const double next = 0.5 * (g + x / g);
            if (next == g) {
                break;
            }
            g = next;
        }
        return g;
    }
    return std::sqrt(x);
}

}  // namespace detail

/// Fixed-size stack-allocated dense matrix in row-major order.
template <size_t R, size_t C>
struct Mat {
    std::array<double, R * C> data{};

    constexpr Mat() noexcept = default;

    template <typename... Args>
        requires (sizeof...(Args) == R * C &&
                  (std::convertible_to<Args, double> && ...) &&
                  !(sizeof...(Args) == 1 && (std::same_as<std::remove_cvref_t<Args>, Mat> && ...)))
    constexpr Mat(Args... args) noexcept : data{static_cast<double>(args)...} {}

    constexpr double& operator()(size_t r, size_t c) noexcept {
        return data[r * C + c];
    }

    constexpr const double& operator()(size_t r, size_t c) const noexcept {
        return data[r * C + c];
    }

    constexpr double& operator[](size_t i) noexcept
        requires (R == 1 || C == 1) {
        return data[i];
    }

    constexpr const double& operator[](size_t i) const noexcept
        requires (R == 1 || C == 1) {
        return data[i];
    }

    static constexpr Mat zero() noexcept {
        return Mat{};
    }

    static constexpr Mat identity() noexcept
        requires (R == C) {
        Mat out{};
        for (size_t i = 0; i < R; ++i) {
            out(i, i) = 1.0;
        }
        return out;
    }

    constexpr Mat& operator+=(const Mat& rhs) noexcept {
        for (size_t i = 0; i < R * C; ++i) {
            data[i] += rhs.data[i];
        }
        return *this;
    }

    constexpr Mat& operator-=(const Mat& rhs) noexcept {
        for (size_t i = 0; i < R * C; ++i) {
            data[i] -= rhs.data[i];
        }
        return *this;
    }

    constexpr Mat& operator*=(double s) noexcept {
        for (size_t i = 0; i < R * C; ++i) {
            data[i] *= s;
        }
        return *this;
    }
};

template <size_t N>
using Vec = Mat<N, 1>;

using Vec3 = Vec<3>;
using Mat3 = Mat<3, 3>;

template <size_t R, size_t C>
constexpr Mat<R, C> zero() noexcept {
    return Mat<R, C>::zero();
}

template <size_t N>
constexpr Mat<N, N> identity() noexcept {
    return Mat<N, N>::identity();
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator+(Mat<R, C> lhs, const Mat<R, C>& rhs) noexcept {
    lhs += rhs;
    return lhs;
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator-(Mat<R, C> lhs, const Mat<R, C>& rhs) noexcept {
    lhs -= rhs;
    return lhs;
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator-(const Mat<R, C>& m) noexcept {
    Mat<R, C> out{};
    for (size_t i = 0; i < R * C; ++i) {
        out.data[i] = -m.data[i];
    }
    return out;
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator*(Mat<R, C> m, double s) noexcept {
    m *= s;
    return m;
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator*(double s, Mat<R, C> m) noexcept {
    m *= s;
    return m;
}

template <size_t R, size_t C>
constexpr Mat<R, C> operator/(Mat<R, C> m, double s) noexcept {
    m *= (1.0 / s);
    return m;
}

template <size_t R, size_t K, size_t C>
constexpr Mat<R, C> operator*(const Mat<R, K>& A, const Mat<K, C>& B) noexcept {
    Mat<R, C> out{};
    for (size_t i = 0; i < R; ++i) {
        for (size_t k = 0; k < K; ++k) {
            const double aik = A(i, k);
            for (size_t j = 0; j < C; ++j) {
                out(i, j) += aik * B(k, j);
            }
        }
    }
    return out;
}

template <size_t R, size_t C>
constexpr Mat<C, R> transpose(const Mat<R, C>& m) noexcept {
    Mat<C, R> out{};
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            out(j, i) = m(i, j);
        }
    }
    return out;
}

template <size_t N>
constexpr Mat<N, N> diag(const Vec<N>& v) noexcept {
    Mat<N, N> out{};
    for (size_t i = 0; i < N; ++i) {
        out(i, i) = v[i];
    }
    return out;
}

template <size_t N>
constexpr Mat<N, N> diag(double v) noexcept {
    Mat<N, N> out{};
    for (size_t i = 0; i < N; ++i) {
        out(i, i) = v;
    }
    return out;
}

template <size_t N>
constexpr double trace(const Mat<N, N>& m) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sum += m(i, i);
    }
    return sum;
}

template <size_t R, size_t C>
constexpr Mat<R, C> outer(const Vec<R>& a, const Vec<C>& b) noexcept {
    Mat<R, C> out{};
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            out(i, j) = a[i] * b[j];
        }
    }
    return out;
}

template <size_t N>
constexpr double dot(const Vec<N>& a, const Vec<N>& b) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

template <size_t N>
constexpr double norm_sq(const Vec<N>& v) noexcept {
    return dot(v, v);
}

template <size_t N>
constexpr double norm(const Vec<N>& v) noexcept {
    return detail::sqrt_ce(norm_sq(v));
}

template <size_t R, size_t C>
constexpr double frobenius_norm(const Mat<R, C>& m) noexcept {
    double sum = 0.0;
    for (size_t i = 0; i < R * C; ++i) {
        sum += m.data[i] * m.data[i];
    }
    return detail::sqrt_ce(sum);
}

constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return Vec3{
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

constexpr Mat3 skew(const Vec3& v) noexcept {
    return Mat3{
         0.0,  -v[2],  v[1],
         v[2],  0.0,  -v[0],
        -v[1],  v[0],  0.0
    };
}

template <size_t N>
constexpr Mat<N, N> symmetrize(const Mat<N, N>& m) noexcept {
    Mat<N, N> out{};
    for (size_t i = 0; i < N; ++i) {
        out(i, i) = m(i, i);
        for (size_t j = i + 1; j < N; ++j) {
            const double avg = 0.5 * (m(i, j) + m(j, i));
            out(i, j) = avg;
            out(j, i) = avg;
        }
    }
    return out;
}

template <size_t BR, size_t BC, size_t R, size_t C>
constexpr Mat<BR, BC> block(const Mat<R, C>& m, size_t r0, size_t c0) noexcept {
    Mat<BR, BC> out{};
    for (size_t i = 0; i < BR; ++i) {
        for (size_t j = 0; j < BC; ++j) {
            out(i, j) = m(r0 + i, c0 + j);
        }
    }
    return out;
}

template <size_t R, size_t C, size_t BR, size_t BC>
constexpr void set_block(Mat<R, C>& m, size_t r0, size_t c0, const Mat<BR, BC>& b) noexcept {
    for (size_t i = 0; i < BR; ++i) {
        for (size_t j = 0; j < BC; ++j) {
            m(r0 + i, c0 + j) = b(i, j);
        }
    }
}

template <size_t N>
struct CholeskyResult {
    Mat<N, N> L{};
    bool ok{false};
};

/// Lower-triangular Cholesky decomposition A = L * L^T for symmetric positive-definite matrices.
template <size_t N>
constexpr CholeskyResult<N> cholesky(const Mat<N, N>& A) noexcept {
    CholeskyResult<N> res{};
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = A(i, j);
            for (size_t k = 0; k < j; ++k) {
                sum -= res.L(i, k) * res.L(j, k);
            }
            if (i == j) {
                if (!(sum > 0.0) || sum != sum) {
                    return res;
                }
                res.L(i, j) = detail::sqrt_ce(sum);
            } else {
                res.L(i, j) = sum / res.L(j, j);
            }
        }
    }
    res.ok = true;
    return res;
}

/// Solves (L * L^T) * x = b given lower-triangular Cholesky factor L.
template <size_t N>
constexpr Vec<N> cholesky_solve(const Mat<N, N>& L, const Vec<N>& b) noexcept {
    Vec<N> y{};
    for (size_t i = 0; i < N; ++i) {
        double sum = b[i];
        for (size_t k = 0; k < i; ++k) {
            sum -= L(i, k) * y[k];
        }
        y[i] = sum / L(i, i);
    }
    Vec<N> x{};
    for (size_t idx = N; idx-- > 0;) {
        double sum = y[idx];
        for (size_t k = idx + 1; k < N; ++k) {
            sum -= L(k, idx) * x[k];
        }
        x[idx] = sum / L(idx, idx);
    }
    return x;
}

/// Solves (L * L^T) * X = B for a multi-column right-hand side B.
template <size_t N, size_t M>
constexpr Mat<N, M> cholesky_solve_mat(const Mat<N, N>& L, const Mat<N, M>& B) noexcept {
    Mat<N, M> Y{};
    for (size_t col = 0; col < M; ++col) {
        for (size_t i = 0; i < N; ++i) {
            double sum = B(i, col);
            for (size_t k = 0; k < i; ++k) {
                sum -= L(i, k) * Y(k, col);
            }
            Y(i, col) = sum / L(i, i);
        }
    }
    Mat<N, M> X{};
    for (size_t col = 0; col < M; ++col) {
        for (size_t idx = N; idx-- > 0;) {
            double sum = Y(idx, col);
            for (size_t k = idx + 1; k < N; ++k) {
                sum -= L(k, idx) * X(k, col);
            }
            X(idx, col) = sum / L(idx, idx);
        }
    }
    return X;
}

template <size_t N>
struct InverseResult {
    Mat<N, N> inv{};
    bool ok{false};
};

/// Gauss-Jordan matrix inversion with partial pivoting.
template <size_t N>
constexpr InverseResult<N> inverse(Mat<N, N> A) noexcept {
    InverseResult<N> res{};
    res.inv = Mat<N, N>::identity();

    double max_elem = 0.0;
    for (size_t i = 0; i < N * N; ++i) {
        const double a = detail::abs_ce(A.data[i]);
        if (a > max_elem) {
            max_elem = a;
        }
    }
    if (max_elem == 0.0) {
        return res;
    }
    const double tol = 1e-15 * max_elem;

    for (size_t col = 0; col < N; ++col) {
        size_t pivot_row = col;
        double pivot_abs = detail::abs_ce(A(col, col));
        for (size_t row = col + 1; row < N; ++row) {
            const double val = detail::abs_ce(A(row, col));
            if (val > pivot_abs) {
                pivot_abs = val;
                pivot_row = row;
            }
        }
        if (pivot_abs <= tol || pivot_abs != pivot_abs) {
            return res;
        }
        if (pivot_row != col) {
            for (size_t j = 0; j < N; ++j) {
                std::swap(A(col, j), A(pivot_row, j));
                std::swap(res.inv(col, j), res.inv(pivot_row, j));
            }
        }
        const double inv_diag = 1.0 / A(col, col);
        for (size_t j = 0; j < N; ++j) {
            A(col, j) *= inv_diag;
            res.inv(col, j) *= inv_diag;
        }
        for (size_t row = 0; row < N; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = A(row, col);
            if (factor != 0.0) {
                for (size_t j = 0; j < N; ++j) {
                    A(row, j) -= factor * A(col, j);
                    res.inv(row, j) -= factor * res.inv(col, j);
                }
            }
        }
    }

    res.ok = true;
    return res;
}

/// Normalized residual of the Discrete Algebraic Riccati Equation.
template <size_t N, size_t M>
constexpr double dare_residual(
    const Mat<N, N>& A,
    const Mat<N, M>& B,
    const Mat<N, N>& Q,
    const Mat<M, M>& R,
    const Mat<N, N>& P) noexcept {
    const Mat<N, M> PB = P * B;
    const Mat<M, M> S = symmetrize(R + transpose(B) * PB);
    const auto S_inv = inverse(S);
    if (!S_inv.ok) {
        return 1e30;
    }
    const Mat<M, N> BTA_P = transpose(PB) * A;
    const Mat<N, N> riccati_diff =
        transpose(A) * P * A - P - transpose(BTA_P) * S_inv.inv * BTA_P + Q;
    const double denom = std::max(1.0, frobenius_norm(P));
    return frobenius_norm(riccati_diff) / denom;
}

template <size_t N, size_t M>
struct DareResult {
    Mat<M, N> K{};
    Mat<N, N> P{};
    int iterations{0};
    double residual{1e30};
    bool converged{false};
};

/// Solves the Discrete Algebraic Riccati Equation via structure-preserving doubling
/// followed by Joseph-form Riccati fixed-point refinement.
template <size_t N, size_t M>
constexpr DareResult<N, M> solve_dare(
    const Mat<N, N>& A,
    const Mat<N, M>& B,
    const Mat<N, N>& Q,
    const Mat<M, M>& R) noexcept {
    DareResult<N, M> out{};
    const auto R_inv = inverse(R);
    if (!R_inv.ok) {
        return out;
    }

    Mat<N, N> Ak = A;
    Mat<N, N> Gk = symmetrize(B * R_inv.inv * transpose(B));
    Mat<N, N> Hk = symmetrize(Q);

    constexpr int kMaxDoublingIters = 60;
    for (int iter = 1; iter <= kMaxDoublingIters; ++iter) {
        const Mat<N, N> W = Mat<N, N>::identity() + Gk * Hk;
        const auto W_inv = inverse(W);
        if (!W_inv.ok) {
            break;
        }
        const Mat<N, N> W_inv_Ak = W_inv.inv * Ak;
        const Mat<N, N> Ak_next = Ak * W_inv_Ak;
        const Mat<N, N> Gk_next = symmetrize(Gk + Ak * W_inv.inv * Gk * transpose(Ak));
        const Mat<N, N> Hk_next = symmetrize(Hk + transpose(Ak) * Hk * W_inv_Ak);

        const double denom = std::max(1.0, frobenius_norm(Hk_next));
        const double rel_change = frobenius_norm(Hk_next - Hk) / denom;

        Ak = Ak_next;
        Gk = Gk_next;
        Hk = Hk_next;
        out.iterations = iter;

        if (rel_change < 1e-15) {
            break;
        }
    }

    Mat<N, N> P = Hk;
    double best_res = dare_residual(A, B, Q, R, P);

    constexpr int kMaxRefineIters = 20;
    for (int iter = 0; iter < kMaxRefineIters; ++iter) {
        const Mat<M, M> S = symmetrize(R + transpose(B) * P * B);
        const auto S_inv = inverse(S);
        if (!S_inv.ok) {
            break;
        }
        const Mat<M, N> K_cur = S_inv.inv * transpose(B) * P * A;
        const Mat<N, N> A_cl = A - B * K_cur;
        const Mat<N, N> P_next = symmetrize(
            transpose(A_cl) * P * A_cl + transpose(K_cur) * R * K_cur + Q);
        const double res_next = dare_residual(A, B, Q, R, P_next);
        if (res_next < best_res) {
            P = P_next;
            best_res = res_next;
        } else {
            break;
        }
    }

    const Mat<M, M> S = symmetrize(R + transpose(B) * P * B);
    const auto S_inv = inverse(S);
    if (!S_inv.ok) {
        return out;
    }

    out.P = P;
    out.K = S_inv.inv * transpose(B) * P * A;
    out.residual = dare_residual(A, B, Q, R, P);
    out.converged = (out.residual < 1e-12);
    return out;
}

}  // namespace hg
