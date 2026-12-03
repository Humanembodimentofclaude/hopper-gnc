#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "sensors/sensor_types.hpp"

#include <algorithm>
#include <cmath>

namespace hg {

struct EkfConfig {
    double q_vel_mult{1.0};
    double q_att_mult{1.0};
    double q_ba_mult{1.0};
    double q_bg_mult{1.0};

    double r_baro_mult{1.0};
    double r_radar_mult{1.0};
    double r_gps_pos_mult{1.0};
    double r_gps_vel_mult{1.0};

    double chi2_gate_1dof{16.0};
    double chi2_gate_6dof{36.0};
};

/// 15-state Error-State Kalman Filter:
/// Error state dx = [dp_I(3), dv_I(3), dtheta_B(3), dba_B(3), dbg_B(3)]^T.
class EsEkf {
public:
    EkfConfig cfg{};
    SensorSpecs specs{};

    Vec3 pos_I{0.0, 0.0, 0.0};
    Vec3 vel_I{0.0, 0.0, 0.0};
    Quat q{Quat::identity()};
    Vec3 b_a{0.0, 0.0, 0.0};
    Vec3 b_g{0.0, 0.0, 0.0};
    Mat<15, 15> P{Mat<15, 15>::identity()};

    uint64_t baro_accepted{0};
    uint64_t baro_rejected{0};
    uint64_t radar_accepted{0};
    uint64_t radar_rejected{0};
    uint64_t gps_accepted{0};
    uint64_t gps_rejected{0};

    void reset(
        const Vec3& p0,
        const Vec3& v0,
        const Quat& q0,
        double sigma_p0 = 1.5,
        double sigma_v0 = 0.12,
        double sigma_th0 = 0.008) noexcept {
        pos_I = p0;
        vel_I = v0;
        q = q0.normalized();
        b_a = Vec3{0.0, 0.0, 0.0};
        b_g = Vec3{0.0, 0.0, 0.0};

        P = zero<15, 15>();
        set_block(P, 0, 0, diag<3>(sigma_p0 * sigma_p0));
        set_block(P, 3, 3, diag<3>(sigma_v0 * sigma_v0));
        set_block(P, 6, 6, diag<3>(sigma_th0 * sigma_th0));
        const double s_ba = specs.imu_accel_bias_init_sigma;
        const double s_bg = specs.imu_gyro_bias_init_sigma;
        set_block(P, 9, 9, diag<3>(s_ba * s_ba));
        set_block(P, 12, 12, diag<3>(s_bg * s_bg));

        baro_accepted = baro_rejected = 0;
        radar_accepted = radar_rejected = 0;
        gps_accepted = gps_rejected = 0;
    }

    /// 400 Hz IMU strapdown propagation and 2nd-order Phi covariance propagation.
    void predict(const ImuSample& imu, double gravity = 9.80665) noexcept {
        if (!imu.valid || imu.dt <= 0.0) {
            return;
        }
        const double dt = imu.dt;
        const Vec3 f_hat = imu.accel_B - b_a;
        const Vec3 w_hat = imu.gyro_B - b_g;

        const Quat q_mid = propagate(q, w_hat, 0.5 * dt);
        const Mat3 R_mid = R_IB(q_mid);
        const Vec3 a_I = R_mid * f_hat + Vec3{0.0, 0.0, -gravity};

        pos_I += vel_I * dt + 0.5 * a_I * (dt * dt);
        vel_I += a_I * dt;
        q = propagate(q, w_hat, dt);

        // Continuous error-state Jacobian F
        Mat<15, 15> F = zero<15, 15>();
        set_block(F, 0, 3, identity<3>());
        set_block(F, 3, 6, -R_mid * skew(f_hat));
        set_block(F, 3, 9, -R_mid);
        set_block(F, 6, 6, -skew(w_hat));
        set_block(F, 6, 12, -identity<3>());

        // 2nd-order state transition matrix Phi = I + F*dt + 0.5*F^2*dt^2
        const Mat<15, 15> F_dt = F * dt;
        const Mat<15, 15> Phi = identity<15>() + F_dt + 0.5 * (F_dt * F_dt);
        const Mat<15, 15> Phi_half = identity<15>() + 0.5 * F_dt + 0.125 * (F_dt * F_dt);

        // Continuous process noise covariance Qc
        Mat<15, 15> Qc = zero<15, 15>();
        const double qv = cfg.q_vel_mult * specs.imu_accel_noise_sigma * specs.imu_accel_noise_sigma;
        const double qt = cfg.q_att_mult * specs.imu_gyro_noise_sigma * specs.imu_gyro_noise_sigma;
        const double qba = cfg.q_ba_mult * specs.imu_accel_bias_rw_sigma * specs.imu_accel_bias_rw_sigma;
        const double qbg = cfg.q_bg_mult * specs.imu_gyro_bias_rw_sigma * specs.imu_gyro_bias_rw_sigma;
        set_block(Qc, 3, 3, diag<3>(qv));
        set_block(Qc, 6, 6, diag<3>(qt));
        set_block(Qc, 9, 9, diag<3>(qba));
        set_block(Qc, 12, 12, diag<3>(qbg));

        // Simpson quadrature for Qd = int_0^dt Phi(tau) Qc Phi(tau)^T dtau
        const Mat<15, 15> Qd = (dt / 6.0) * (
            Qc +
            4.0 * (Phi_half * Qc * transpose(Phi_half)) +
            (Phi * Qc * transpose(Phi)));

        P = symmetrize(Phi * P * transpose(Phi) + Qd);
    }

    bool update_baro(const BaroSample& baro) noexcept {
        if (!baro.valid) {
            return false;
        }
        Mat<1, 15> H = zero<1, 15>();
        H(0, 2) = 1.0;
        const Vec<1> innov{baro.altitude_z - pos_I[2]};
        const double r = cfg.r_baro_mult * specs.baro_sigma * specs.baro_sigma;
        const Mat<1, 1> R{r};
        const bool ok = update_joseph<1>(H, innov, R, cfg.chi2_gate_1dof);
        if (ok) {
            ++baro_accepted;
        } else {
            ++baro_rejected;
        }
        return ok;
    }

    bool update_radar(const RadarSample& radar, double z_nozzle_minus_zcg) noexcept {
        if (!radar.valid) {
            return false;
        }
        const Mat3 R_mat = R_IB(q);
        const Vec3 r_lever{0.0, 0.0, z_nozzle_minus_zcg};
        const Vec3 nozzle_est_I = pos_I + R_mat * r_lever;
        const double y_pred = nozzle_est_I[2];

        // H_p = e3^T, H_theta = -e3^T * R_IB * skew(r_lever)
        const Mat3 H_theta_mat = -R_mat * skew(r_lever);
        Mat<1, 15> H = zero<1, 15>();
        H(0, 2) = 1.0;
        H(0, 6) = H_theta_mat(2, 0);
        H(0, 7) = H_theta_mat(2, 1);
        H(0, 8) = H_theta_mat(2, 2);

        const Vec<1> innov{radar.nozzle_alt_z - y_pred};
        const double r = cfg.r_radar_mult * specs.radar_sigma * specs.radar_sigma;
        const Mat<1, 1> R{r};
        const bool ok = update_joseph<1>(H, innov, R, cfg.chi2_gate_1dof);
        if (ok) {
            ++radar_accepted;
        } else {
            ++radar_rejected;
        }
        return ok;
    }

    bool update_gps(const GpsSample& gps) noexcept {
        if (!gps.valid) {
            return false;
        }
        Mat<6, 15> H = zero<6, 15>();
        set_block(H, 0, 0, identity<3>());
        set_block(H, 3, 3, identity<3>());

        Vec<6> innov{};
        for (size_t i = 0; i < 3; ++i) {
            innov[i] = gps.pos_I[i] - pos_I[i];
            innov[i + 3] = gps.vel_I[i] - vel_I[i];
        }

        Mat<6, 6> R = zero<6, 6>();
        for (size_t i = 0; i < 3; ++i) {
            R(i, i) = cfg.r_gps_pos_mult * specs.gps_pos_sigma[i] * specs.gps_pos_sigma[i];
            R(i + 3, i + 3) = cfg.r_gps_vel_mult * specs.gps_vel_sigma * specs.gps_vel_sigma;
        }

        const bool ok = update_joseph<6>(H, innov, R, cfg.chi2_gate_6dof);
        if (ok) {
            ++gps_accepted;
        } else {
            ++gps_rejected;
        }
        return ok;
    }

    /// Computes 15-DOF Normalized Estimation Error Squared (NEES) against ground truth.
    double nees_15(
        const Vec3& p_true,
        const Vec3& v_true,
        const Quat& q_true,
        const Vec3& ba_true,
        const Vec3& bg_true) const noexcept {
        const Vec3 dth = rotation_error(q, q_true);
        Vec<15> err{};
        for (size_t i = 0; i < 3; ++i) {
            err[i] = p_true[i] - pos_I[i];
            err[i + 3] = v_true[i] - vel_I[i];
            err[i + 6] = dth[i];
            err[i + 9] = ba_true[i] - b_a[i];
            err[i + 12] = bg_true[i] - b_g[i];
        }
        const auto chol = cholesky(symmetrize(P));
        if (!chol.ok) {
            return 1e30;
        }
        const Vec<15> Pinv_e = cholesky_solve(chol.L, err);
        return dot(err, Pinv_e);
    }

    /// Computes 3-DOF position NEES against true inertial position.
    double nees_pos(const Vec3& p_true) const noexcept {
        const Vec3 err = p_true - pos_I;
        const Mat3 P_pos = symmetrize(block<3, 3>(P, 0, 0));
        const auto chol = cholesky(P_pos);
        if (!chol.ok) {
            return 1e30;
        }
        return dot(err, cholesky_solve(chol.L, err));
    }

private:
    template <size_t M>
    bool update_joseph(
        const Mat<M, 15>& H,
        const Vec<M>& innov,
        const Mat<M, M>& R,
        double gate_chi2) noexcept {
        const Mat<15, M> PHt = P * transpose(H);
        const Mat<M, M> S = symmetrize(H * PHt + R);
        const auto chol = cholesky(S);
        if (!chol.ok) {
            return false;
        }

        const Vec<M> Sinv_y = cholesky_solve(chol.L, innov);
        const double d2 = dot(innov, Sinv_y);
        if (!(d2 >= 0.0) || d2 != d2 || (gate_chi2 > 0.0 && d2 > gate_chi2)) {
            return false;
        }

        // K = PHt * S^{-1} = (S^{-1} * H * P)^T
        const Mat<M, 15> Kt = cholesky_solve_mat(chol.L, transpose(PHt));
        const Mat<15, M> K = transpose(Kt);
        const Vec<15> dx = K * innov;

        const Vec3 dtheta{dx[6], dx[7], dx[8]};
        for (size_t i = 0; i < 3; ++i) {
            pos_I[i] += dx[i];
            vel_I[i] += dx[i + 3];
            b_a[i] += dx[i + 9];
            b_g[i] += dx[i + 12];
        }
        q = inject(q, dtheta);

        // Joseph-form covariance update
        const Mat<15, 15> I_KH = identity<15>() - K * H;
        P = symmetrize(I_KH * P * transpose(I_KH) + K * R * transpose(K));

        // Multiplicative attitude error-state covariance reset P <- G P G^T
        Mat<15, 15> G = identity<15>();
        set_block(G, 6, 6, identity<3>() - 0.5 * skew(dtheta));
        P = symmetrize(G * P * transpose(G));
        return true;
    }
};

}  // namespace hg
