#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace hg {

/// Deterministic pseudo-random number generator backed by xoshiro256** and splitmix64 seeding.
struct Rng {
    std::array<uint64_t, 4> s{};
    bool has_spare{false};
    double spare{0.0};

    constexpr explicit Rng(uint64_t seed = 0x123456789abcdef0ULL) noexcept {
        uint64_t z = seed;
        s[0] = splitmix64(z);
        s[1] = splitmix64(z);
        s[2] = splitmix64(z);
        s[3] = splitmix64(z);
        if ((s[0] | s[1] | s[2] | s[3]) == 0ULL) {
            s[0] = 0x9e3779b97f4a7c15ULL;
        }
    }

    static constexpr uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static constexpr uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    constexpr uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];

        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    /// Returns a uniform double in [0, 1).
    constexpr double uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }

    /// Returns a uniform double in [a, b).
    constexpr double uniform(double a, double b) noexcept {
        return a + (b - a) * uniform();
    }

    /// Returns a standard normal variate N(0, 1) via Box-Muller transform with cached spare.
    double normal() noexcept {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double u1 = uniform();
        if (u1 < 1e-300) {
            u1 = 1e-300;
        }
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = kTwoPi * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }

    /// Returns a normal variate N(mean, sigma^2).
    double normal(double mean, double sigma) noexcept {
        return mean + sigma * normal();
    }

    /// Derives an independent child RNG stream from a parent seed and stream index.
    static constexpr Rng fork(uint64_t seed, uint64_t stream) noexcept {
        uint64_t h = seed ^ 0x9e3779b97f4a7c15ULL;
        (void)splitmix64(h);
        h ^= stream + 0xbf58476d1ce4e5b9ULL;
        const uint64_t child_seed = splitmix64(h);
        return Rng(child_seed);
    }
};

}  // namespace hg
