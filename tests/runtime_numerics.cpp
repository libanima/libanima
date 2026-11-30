// SPDX-License-Identifier: MPL-2.0
#include <anima/rotations.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
std::size_t checks = 0;
void require(bool condition, const char *message) {
  ++checks;
  if (!condition) throw std::runtime_error(message);
}
template <class F> void rejects(F function, const char *message) {
  bool rejected = false;
  try {
    function();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, message);
}
// Retain the pre-optimization acceptance rule as a regression oracle. This is
// separate from the scaled long-double value oracle below.
template <class S> anima::Quat<S> previous_normalized(const anima::Quat<S> &q) {
  const S norm = q.coeffs().stableNorm();
  if (!q.coeffs().allFinite() || !std::isfinite(norm) || norm <= std::numeric_limits<S>::min())
    throw std::invalid_argument("Previous invalid quaternion");
  auto result = q;
  result.coeffs() /= norm;
  return result;
}
using Coefficients = std::array<long double, 4>;
Coefficients unit(Coefficients q) {
  long double largest = 0;
  for (auto value : q) largest = std::max(largest, std::abs(value));
  long double sum = 0;
  for (auto &value : q) {
    value /= largest;
    sum += value * value;
  }
  const long double norm = std::sqrt(sum);
  for (auto &value : q) value /= norm;
  return q;
}
template <class S> Coefficients coefficients(const anima::Quat<S> &q) {
  Coefficients result;
  for (int k = 0; k < 4; ++k) result[k] = static_cast<long double>(q.coeffs()[k]);
  return result;
}
template <class S>
void near(const anima::Quat<S> &actual, const Coefficients &expected, long double tolerance,
          const char *message) {
  require(actual.coeffs().allFinite(), "Normalized output must remain finite");
  long double maximum = 0;
  for (int k = 0; k < 4; ++k)
    maximum = std::max(maximum, std::abs(static_cast<long double>(actual.coeffs()[k]) - expected[k]));
  require(maximum <= tolerance, message);
}
template <class S> void check_normalization(const anima::Quat<S> &input) {
  anima::Quat<S> expected, actual;
  bool before_rejected = false, after_rejected = false;
  try { expected = previous_normalized(input); }
  catch (const std::invalid_argument &) { before_rejected = true; }
  try { actual = anima::normalized(input); }
  catch (const std::invalid_argument &) { after_rejected = true; }
  require(before_rejected == after_rejected, "Normalization rejection differs from original behavior");
  if (before_rejected) return;
  const long double tolerance = 32 * static_cast<long double>(std::numeric_limits<S>::epsilon());
  near(actual, unit(coefficients(input)), tolerance, "Normalization differs from scaled value oracle");
  near(actual, coefficients(expected), tolerance, "Normalization differs from original numeric result");
  require(std::abs(actual.coeffs().template cast<long double>().squaredNorm() - 1) <= 4 * tolerance,
          "Normalized quaternion must have unit norm");
}
template <class S> anima::Quat<S> from_coefficients(S x, S y, S z, S w) {
  return anima::Quat<S>(w, x, y, z);
}
template <class S> void normalization_cases() {
  using Q = anima::Quat<S>;
  const S zero = 0, infinity = std::numeric_limits<S>::infinity();
  for (S threshold : {S(.25), S(2)})
    for (S largest : {std::nextafter(threshold, zero), threshold,
                       std::nextafter(threshold, infinity)})
      for (S sign : {S(-1), S(1)})
        check_normalization(from_coefficients(sign * largest, largest / 2, -largest / 4,
                                               largest / 8));
  // Deterministic mixed-sign and nonunit inputs, spanning both paths.
  for (int exponent : {-12, -3, -1, 0, 1, 4, 12})
    for (int k = 0; k < 19; ++k) {
      const S scale = std::ldexp(S(1), exponent);
      check_normalization(from_coefficients(scale * S(.13 * k - .8), scale * S(.4),
                                             scale * S(.17), scale * S(1.07 - .03 * k)));
    }
  const S smallest = std::numeric_limits<S>::min();
  const S largest = std::numeric_limits<S>::max();
  const S denormal = std::numeric_limits<S>::denorm_min();
  for (S magnitude : {denormal, std::nextafter(smallest, zero), smallest,
                        std::nextafter(smallest, infinity), smallest * 2,
                        std::sqrt(smallest), std::sqrt(largest), largest / 4, largest}) {
    check_normalization(from_coefficients(magnitude, zero, zero, zero));
    check_normalization(from_coefficients(magnitude / 2, -magnitude / 4, magnitude / 8, magnitude));
  }
  // Individually subnormal components can still have an accepted combined norm.
  const auto combined = from_coefficients(smallest * S(.75), smallest * S(.75),
                                          smallest * S(.75), smallest * S(.75));
  check_normalization(combined);
  require(anima::normalized(combined).coeffs().allFinite(),
          "Accepted combined subnormal norm must remain supported");
  check_normalization(from_coefficients(largest, largest, largest, largest));
  rejects([&] { anima::normalized(from_coefficients(largest, largest, largest, largest)); },
          "Overflowing true norm must retain the original rejection");
  for (const auto &q : {Q(zero, zero, zero, zero), Q(denormal, zero, zero, zero),
                         Q(smallest, zero, zero, zero)}) {
    check_normalization(q);
    rejects([&] { anima::normalized(q); }, "Zero or insufficient norm must be rejected");
  }
  for (int k = 0; k < 4; ++k)
    for (S invalid : {infinity, -infinity, std::numeric_limits<S>::quiet_NaN()}) {
      Q q = Q::Identity();
      q.coeffs()[k] = invalid;
      check_normalization(q);
      rejects([&] { anima::normalized(q); }, "Nonfinite component must be rejected");
    }
}
// Independent shortest-arc SLERP formula; no library rotation helpers are used.
Coefficients spherical(Coefficients a, Coefficients b, long double t) {
  a = unit(a);
  b = unit(b);
  long double dot = 0;
  for (int k = 0; k < 4; ++k) dot += a[k] * b[k];
  if (dot < 0) {
    for (auto &value : b) value = -value;
    dot = -dot;
  }
  dot = std::clamp(dot, 0.L, 1.L);
  Coefficients result;
  const long double angle = std::acos(dot);
  if (angle <= 8 * std::numeric_limits<long double>::epsilon()) {
    for (int k = 0; k < 4; ++k) result[k] = (1 - t) * a[k] + t * b[k];
  } else {
    const long double inverse_sine = 1 / std::sin(angle);
    for (int k = 0; k < 4; ++k)
      result[k] = (std::sin((1 - t) * angle) * a[k] + std::sin(t * angle) * b[k]) * inverse_sine;
  }
  return unit(result);
}
template <class S> void check_slerp(const anima::Quat<S> &a, const anima::Quat<S> &b, S t) {
  const auto actual = anima::slerp(a, b, t);
  const long double tolerance = std::is_same_v<S, float> ? 8e-6L : 2e-13L;
  near(actual, spherical(coefficients(a), coefficients(b), t), tolerance,
       "SLERP differs from independent shortest-arc interpolation");
  const auto legacy = previous_normalized(previous_normalized(a).slerp(t, previous_normalized(b)));
  near(actual, coefficients(legacy), tolerance, "SLERP differs from original normalization semantics");
}
template <class S> void interpolation_cases() {
  const auto a = from_coefficients(S(.2), S(-.3), S(.4), S(.8));
  const auto b = from_coefficients(S(-.1), S(.7), S(.2), S(.5));
  auto negative = a;
  negative.coeffs() *= -1;
  auto close = a;
  close.coeffs()[0] += S(8) * std::numeric_limits<S>::epsilon();
  const S pi = std::acos(S(-1));
  const auto near_pi = from_coefficients(std::sin((pi - S(.0003)) / 2), S(0), S(0),
                                         std::cos((pi - S(.0003)) / 2));
  for (S t : {S(-2), S(-.25), S(0), S(.17), S(.5), S(1), S(1.25), S(3)}) {
    check_slerp(a, b, t);
    check_slerp(a, negative, t);
    check_slerp(a, close, t);
    check_slerp(anima::Quat<S>::Identity(), near_pi, t);
    for (S scale : {std::numeric_limits<S>::min() * S(8), S(1e-6), S(1), S(1e6),
                     std::numeric_limits<S>::max() / S(8)}) {
      auto scaled_a = a, scaled_b = b;
      scaled_a.coeffs() *= scale;
      scaled_b.coeffs() *= scale;
      check_slerp(scaled_a, scaled_b, t);
    }
  }
  for (S invalid : {std::numeric_limits<S>::infinity(),
                     -std::numeric_limits<S>::infinity(), std::numeric_limits<S>::quiet_NaN()})
    rejects([&] { anima::slerp(a, b, invalid); }, "Nonfinite SLERP parameter must be rejected");
  const anima::Quat<S> zero(0, 0, 0, 0);
  for (S t : {S(0), S(.5), S(1)}) {
    rejects([&] { anima::slerp(zero, b, t); }, "SLERP must validate the first endpoint at every time");
    rejects([&] { anima::slerp(a, zero, t); }, "SLERP must validate the second endpoint at every time");
  }
}
} // namespace
int main() {
  try {
    normalization_cases<float>();
    normalization_cases<double>();
    interpolation_cases<float>();
    interpolation_cases<double>();
    std::cout << checks << " quaternion runtime numerical checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
