#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ppg_dsp {

struct BiquadFilter {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void reset() {
        z1 = 0.0;
        z2 = 0.0;
    }

    inline double process_sample(double x) {
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }

    std::vector<double> process_block(const std::vector<double>& input) {
        std::vector<double> out(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            out[i] = process_sample(input[i]);
        }
        return out;
    }
};

class MultiAxisNLMS {
public:
    MultiAxisNLMS(std::size_t taps = 16, double step_size = 0.05, double eps = 1e-6)
        : taps_(taps > 0 ? taps : 1),
          mu_(step_size),
          eps_(eps),
          wx_(taps_, 0.0),
          wy_(taps_, 0.0),
          wz_(taps_, 0.0),
          bx_(taps_, 0.0),
          by_(taps_, 0.0),
          bz_(taps_, 0.0),
          idx_(0) {}

    void reset() {
        std::fill(wx_.begin(), wx_.end(), 0.0);
        std::fill(wy_.begin(), wy_.end(), 0.0);
        std::fill(wz_.begin(), wz_.end(), 0.0);
        std::fill(bx_.begin(), bx_.end(), 0.0);
        std::fill(by_.begin(), by_.end(), 0.0);
        std::fill(bz_.begin(), bz_.end(), 0.0);
        idx_ = 0;
    }

    inline double process_sample(double ppg_val, double ax, double ay, double az) {
        bx_[idx_] = ax;
        by_[idx_] = ay;
        bz_[idx_] = az;

        double noise_est = 0.0;
        double power = eps_;

        for (std::size_t k = 0; k < taps_; ++k) {
            std::size_t b_idx = (idx_ + taps_ - k) % taps_;
            double xk = bx_[b_idx];
            double yk = by_[b_idx];
            double zk = bz_[b_idx];
            noise_est += wx_[k] * xk + wy_[k] * yk + wz_[k] * zk;
            power += xk * xk + yk * yk + zk * zk;
        }

        double err = ppg_val - noise_est;
        double gain = (mu_ / power) * err;

        for (std::size_t k = 0; k < taps_; ++k) {
            std::size_t b_idx = (idx_ + taps_ - k) % taps_;
            wx_[k] += gain * bx_[b_idx];
            wy_[k] += gain * by_[b_idx];
            wz_[k] += gain * bz_[b_idx];
        }

        idx_ = (idx_ + 1) % taps_;
        return err;
    }

    std::vector<double> process_block(
        const std::vector<double>& ppg,
        const std::vector<double>& ax,
        const std::vector<double>& ay,
        const std::vector<double>& az
    ) {
        std::size_t n = ppg.size();
        if (ax.size() != n || ay.size() != n || az.size() != n) {
            return ppg;
        }
        std::vector<double> out(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = process_sample(ppg[i], ax[i], ay[i], az[i]);
        }
        return out;
    }

private:
    std::size_t taps_;
    double mu_;
    double eps_;
    std::vector<double> wx_, wy_, wz_;
    std::vector<double> bx_, by_, bz_;
    std::size_t idx_;
};

}  // namespace ppg_dsp
