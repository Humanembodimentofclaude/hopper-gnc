#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"
#include "math/rng.hpp"
#include "physics/vehicle.hpp"
#include "sensors/sensor_types.hpp"

#include <cmath>
#include <cstdint>

namespace hg {

/// Multi-rate sensor suite simulating 400 Hz IMU, 50 Hz baro/radar, 10 Hz GPS, and leg contact.
class SensorSuite {
public:
    SensorSpecs specs{};
    Vec3 true_accel_bias{0.0, 0.0, 0.0};
    Vec3 true_gyro_bias{0.0, 0.0, 0.0};

    void reset(uint64_t master_seed) noexcept {
        Rng rng_bias = Rng::fork(master_seed, 0ULL);
        rng_imu_ = Rng::fork(master_seed, 1ULL);
        rng_baro_ = Rng::fork(master_seed, 2ULL);
        rng_radar_ = Rng::fork(master_seed, 3ULL);
        rng_gps_ = Rng::fork(master_seed, 4ULL);

        for (size_t i = 0; i < 3; ++i) {
            true_accel_bias[i] = rng_bias.normal(0.0, specs.imu_accel_bias_init_sigma);
            true_gyro_bias[i] = rng_bias.normal(0.0, specs.imu_gyro_bias_init_sigma);
        }
    }

    SensorFrame sample(
        uint64_t tick,
        double time,
        const Vec3& pos_I,
        const Vec3& vel_I,
        const Quat& q,
        double mass,
        double leg_deploy,
        double throttle_meas,
        const Vec3& dv_B,
        const Vec3& dtheta_B,
        double imu_dt,
        bool gps_blackout,
        const VehicleParams& vp) noexcept {
        SensorFrame frame{};
        frame.tick = tick;
        frame.time = time;
        frame.raw_throttle_est = throttle_meas;

        // 400 Hz IMU (tick % 5 == 0 at 0.5 ms base tick)
        if ((tick % 5ULL) == 0ULL && imu_dt > 0.0) {
            const double sqrt_dt = std::sqrt(imu_dt);
            const double inv_sqrt_dt = 1.0 / sqrt_dt;

            for (size_t i = 0; i < 3; ++i) {
                true_accel_bias[i] +=
                    specs.imu_accel_bias_rw_sigma * sqrt_dt * rng_imu_.normal();
                true_gyro_bias[i] +=
                    specs.imu_gyro_bias_rw_sigma * sqrt_dt * rng_imu_.normal();
            }

            const Vec3 f_true = dv_B / imu_dt;
            const Vec3 w_true = dtheta_B / imu_dt;
            const double sig_a = specs.imu_accel_noise_sigma * inv_sqrt_dt;
            const double sig_g = specs.imu_gyro_noise_sigma * inv_sqrt_dt;

            frame.imu.valid = true;
            frame.imu.dt = imu_dt;
            for (size_t i = 0; i < 3; ++i) {
                frame.imu.accel_B[i] =
                    f_true[i] + true_accel_bias[i] + sig_a * rng_imu_.normal();
                frame.imu.gyro_B[i] =
                    w_true[i] + true_gyro_bias[i] + sig_g * rng_imu_.normal();
            }
        }

        // 50 Hz Barometer (tick % 40 == 0)
        if ((tick % 40ULL) == 0ULL) {
            frame.baro.valid = true;
            frame.baro.altitude_z = pos_I[2] + rng_baro_.normal(0.0, specs.baro_sigma);
        }

        // 50 Hz Radar Altimeter (tick % 40 == 0)
        if ((tick % 40ULL) == 0ULL) {
            const Vec3 nozzle_I = vp.nozzle_inertial(pos_I, q, mass);
            const double tilt = tilt_angle(q);
            if (nozzle_I[2] < specs.radar_max_alt &&
                nozzle_I[2] > -5.0 &&
                tilt < specs.radar_max_tilt) {
                frame.radar.valid = true;
                frame.radar.nozzle_alt_z =
                    nozzle_I[2] + rng_radar_.normal(0.0, specs.radar_sigma);
            }
        }

        // 10 Hz GPS (tick % 200 == 0)
        if ((tick % 200ULL) == 0ULL && !gps_blackout) {
            frame.gps.valid = true;
            frame.gps.pos_I = Vec3{
                pos_I[0] + rng_gps_.normal(0.0, specs.gps_pos_sigma[0]),
                pos_I[1] + rng_gps_.normal(0.0, specs.gps_pos_sigma[1]),
                pos_I[2] + rng_gps_.normal(0.0, specs.gps_pos_sigma[2])
            };
            frame.gps.vel_I = Vec3{
                vel_I[0] + rng_gps_.normal(0.0, specs.gps_vel_sigma),
                vel_I[1] + rng_gps_.normal(0.0, specs.gps_vel_sigma),
                vel_I[2] + rng_gps_.normal(0.0, specs.gps_vel_sigma)
            };
        }

        // Discrete leg contact switch
        frame.leg_contact =
            (leg_deploy > 0.5) && vp.leg_contact_any(pos_I, q, mass, leg_deploy);

        return frame;
    }

private:
    Rng rng_imu_{1ULL};
    Rng rng_baro_{2ULL};
    Rng rng_radar_{3ULL};
    Rng rng_gps_{4ULL};
};

}  // namespace hg
