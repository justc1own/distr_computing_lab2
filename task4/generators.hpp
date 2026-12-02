#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

inline constexpr std::uint64_t MCG59_MODULUS = std::uint64_t{1} << 59;
inline constexpr std::uint64_t MCG59_MASK = MCG59_MODULUS - 1;
inline constexpr std::uint64_t MCG59_MULTIPLIER = 302875106592253;

inline std::uint64_t multiply_mod59(std::uint64_t a, std::uint64_t b) {
    return (a * b) & MCG59_MASK;
}

inline std::uint64_t power_mod59(std::uint64_t base, std::uint64_t exponent) {
    std::uint64_t result = 1;
    base &= MCG59_MASK;

    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            result = multiply_mod59(result, base);
        }
        base = multiply_mod59(base, base);
        exponent >>= 1;
    }
    return result;
}

inline double to_unit_interval(std::uint64_t value, int bit_count) {
    const double result = std::ldexp(static_cast<double>(value), -bit_count);
    return result < 1.0 ? result : std::nextafter(1.0, 0.0);
}

class MCG59 {
public:
    explicit MCG59(std::uint64_t seed = 1, std::uint64_t offset = 0)
        : state_(seed) {
        if (seed == 0 || seed >= MCG59_MODULUS || seed % 2 == 0) {
            throw std::invalid_argument("MCG59 seed must be odd and between 1 and 2^59-1.");
        }
        skip(offset);
    }

    std::uint64_t next_uint64() {
        state_ = multiply_mod59(MCG59_MULTIPLIER, state_);
        return state_;
    }

    double next() {
        return to_unit_interval(next_uint64(), 59);
    }

    void skip(std::uint64_t count) { // пропустить следующие count значений в последовательности
        state_ = multiply_mod59(power_mod59(MCG59_MULTIPLIER, count), state_);
    }

private:
    std::uint64_t state_;
};

inline std::uint64_t sobol_bits_at(std::uint64_t index) { // вычислить значение Sobol-бита для данного индекса
    std::uint64_t gray = index ^ (index >> 1);
    std::uint64_t direction = std::uint64_t{1} << 63;
    std::uint64_t result = 0;

    while (gray != 0) {
        if ((gray & 1) != 0) {
            result ^= direction;
        }
        gray >>= 1;
        direction >>= 1;
    }
    return result;
}

class Sobol1D {
public:
    explicit Sobol1D(std::uint64_t offset = 0)
        : index_(offset), bits_(sobol_bits_at(offset)) {}

    std::uint64_t next_uint64() {
        if (exhausted_) {
            throw std::out_of_range("Sobol1D sequence exhausted.");
        }
        const std::uint64_t result = bits_;
        if (index_ == std::numeric_limits<std::uint64_t>::max()) {
            exhausted_ = true;
            return result;
        }

        ++index_;
        std::uint64_t position = index_;
        std::uint64_t direction = std::uint64_t{1} << 63;
        while ((position & 1) == 0) {
            position >>= 1;
            direction >>= 1;
        }
        bits_ ^= direction;
        return result;
    }

    double next() {
        return to_unit_interval(next_uint64(), 64);
    }

    void skip(std::uint64_t count) {
        if (exhausted_ || count > std::numeric_limits<std::uint64_t>::max() - index_) {
            throw std::out_of_range("Sobol1D offset exceeds the sequence range.");
        }
        index_ += count;
        bits_ = sobol_bits_at(index_);
    }

private:
    std::uint64_t index_;
    std::uint64_t bits_;
    bool exhausted_ = false;
};
