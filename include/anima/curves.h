// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include "clip.h"
namespace anima {
/// Scalar curves have one column, vector curves one column per component.
template <class S> struct CurveT {
  std::vector<double> times;
  Matrix<S> values, in_tangents, out_tangents;
  Interpolation interpolation = Interpolation::Linear;
};
template <class S> void validate(const CurveT<S> &curve);
/// Clamp outside the range. Derivatives are right-sided at interior keys and
/// left-sided at the last key. STEP derivatives at jumps are undefined and throw.
template <class S>
Eigen::Matrix<S, Eigen::Dynamic, 1> evaluate(const CurveT<S> &curve, double time,
                                             int derivative = 0);
template <class S>
CurveT<S> hermite_curve(const std::vector<double> &times, const Matrix<S> &values,
                        const Matrix<S> &derivatives);
/// Four control rows; derivatives are with respect to the supplied time range.
template <class S>
CurveT<S> bezier_curve(const Matrix<S> &controls, double start = 0, double end = 1);
/// Nonuniform Catmull-Rom, with quadratic-fit interior tangents and one-sided
/// endpoint secants. Tension 0 is standard; tension 1 sets tangents to zero.
template <class S>
CurveT<S> catmull_rom(const std::vector<double> &times, const Matrix<S> &values, S tension = S(0));
/// Explicit edits return a copy. Insertion at an existing time replaces that key.
/// Cubic keys require incoming/outgoing derivative vectors.
template <class S>
CurveT<S> insert_key(const CurveT<S> &curve, double time, const std::vector<S> &value,
                     const std::vector<S> &incoming = {}, const std::vector<S> &outgoing = {});
template <class S> CurveT<S> erase_key(const CurveT<S> &curve, std::size_t key);
template <class S>
CurveT<S> set_tangents(const CurveT<S> &curve, std::size_t key, const std::vector<S> &incoming,
                       const std::vector<S> &outgoing);
template <class S> struct TrajectorySampleT {
  Vec3<S> position = Vec3<S>::Zero(), tangent = Vec3<S>::Zero();
  S speed = 0;
  double time = 0;
};
/// Owned curve snapshot and polyline arc-length approximation. Rebuild after
/// edits to the source curve; increasing subdivisions improves the approximation.
template <class S> struct ArcLengthTableT {
  CurveT<S> curve;
  std::vector<double> times;
  std::vector<S> distances;
};
template <class S> TrajectorySampleT<S> sample_trajectory(const CurveT<S> &curve, double time);
template <class S>
ArcLengthTableT<S> arc_length_table(const CurveT<S> &curve, int subdivisions = 64);
struct ArcLengthOptions {
  double tolerance = 1e-4; // Length units, over the entire curve.
  std::size_t max_segments = 1000000;
};
/// Adaptively subdivide cubic control polygons. Controls both the aggregate
/// chord-length error and deviation from linear timing within a retained span.
template <class S>
ArcLengthTableT<S> arc_length_table(const CurveT<S> &curve, const ArcLengthOptions &options);
/// Distance clamps to the table. A zero-speed tangent is the zero vector.
template <class S>
TrajectorySampleT<S> sample_by_distance(const ArcLengthTableT<S> &table, S distance);
using Curve = CurveT<double>;
using Curvef = CurveT<float>;
using ArcLengthTable = ArcLengthTableT<double>;
} // namespace anima
