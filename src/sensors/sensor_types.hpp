#pragma once

#include "math/linalg.hpp"
#include "math/quat.hpp"

#include <cstdint>

namespace hg {

struct SensorSpecs {
    double imu_accel_bias_init_sigma{0.02};     // [m/s^2]
    double imu_gyro_bias_init_sigma{0.002};     // [rad/s]
    double imu_accel_bias_rw_sigma{5.0e-5};     // [m/s^2 / sqrt(s)]
    double imu_gyro_bias_rw_sigma{5.0e-7};      // [rad/s / sqrt(s)]
    double imu_accel_noise_sigma{1.0e-3};       // [m/s^2 / sqrt(Hz)]
    double imu_gyro_noise_sigma{1.0e-4};        // [rad/s / sqrt(Hz)]

    double baro_sigma{1.2};                     // [m]
    double radar_sigma{0.15};                   // [m]
    double radar_max_alt{250.0};                // [m]
    double radar_max_tilt{60.0 * kPi / 180.0};  // [rad]

    Vec3 gps_pos_sigma{1.5, 1.5, 2.5};          // [m]
    double gps_vel_sigma{0.12};                 // [m/s]
};

struct ImuSample {
    bool valid{false};
    double dt{0.0025};
    Vec3 accel_B{0.0, 0.0, 0.0};  // Specific force [m/s^2] in body frame
    Vec3 gyro_B{0.0, 0.0, 0.0};   // Angular velocity [rad/s] in body frame
};

struct BaroSample {
    bool valid{false};
    double altitude_z{0.0};  // CG altitude [m]
};

struct RadarSample {
    bool valid{false};
    double nozzle_alt_z{0.0};  // Nozzle vertical height above pad [m]
};

struct GpsSample {
    bool valid{false};
    Vec3 pos_I{0.0, 0.0, 0.0};
    Vec3 vel_I{0.0, 0.0, 0.0};
};

struct SensorFrame {
    uint64_t tick{0};
    double time{0.0};
    ImuSample imu{};
    BaroSample baro{};
    RadarSample radar{};
    GpsSample gps{};
    bool leg_contact{false};
    double raw_throttle_est{0.0};
};

}  // namespace hg
