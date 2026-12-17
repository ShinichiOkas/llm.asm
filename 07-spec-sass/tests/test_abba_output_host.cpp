#include "../csrc/abba_output.h"

#include <array>
#include <cstdio>
#include <limits>

int main() {
    using Output = std::array<float, 3>;
    const Output clean = {1.0f, 2.0f, 3.0f};
    const Output different = {1.0f, -2.0f, 4.0f};
    const Output with_nan = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    const Output with_inf = {1.0f, 2.0f, -std::numeric_limits<float>::infinity()};
    const struct {
        const char* name;
        const Output& a;
        const Output& b;
        double expected;
    } cases[] = {
        {"finite match", clean, clean, 0.0},
        {"finite mismatch", clean, different, 4.0},
        {"NaN in A", with_nan, clean, 1e30},
        {"NaN in B", clean, with_nan, 1e30},
        {"infinity in A", with_inf, clean, 1e30},
        {"infinity in B", clean, with_inf, 1e30},
    };
    bool passed = true;
    for (const auto& test : cases) {
        const double diff = spec_sass::abba_max_abs_diff(test.a.data(), test.b.data(), test.a.size());
        const bool match = diff == test.expected;
        std::printf("%s %s: max_abs_diff=%g expected=%g\n",
                    match ? "PASS" : "FAIL", test.name, diff, test.expected);
        passed &= match;
    }
    return passed ? 0 : 1;
}
