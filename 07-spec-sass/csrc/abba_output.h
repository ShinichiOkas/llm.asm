#pragma once

#include <cmath>
#include <cstddef>

namespace spec_sass {

inline double abba_max_abs_diff(const float* a, const float* b, std::size_t count) {
    double max_diff = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
        double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

}
