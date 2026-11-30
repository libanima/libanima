// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "motion.h"
namespace anima {
template <class S> struct SignalBandsT {
  Matrix<S> coarse;
  std::vector<Matrix<S>> details; // Finest first, same dimensions as coarse.
};
/// Undecimated cubic B-spline filter [1,4,6,4,1]/16, stride 2^level,
/// with clamped endpoint extension. Rows are time, columns are channels.
/// Based on Bruderlin and Williams (1995), Section 2.1.1.
template <class S> SignalBandsT<S> decompose_signal(const Matrix<S> &signal, int levels = 3);
template <class S>
Matrix<S> reconstruct_signal(const SignalBandsT<S> &bands, const std::vector<S> &gains = {});
template <class S> struct MotionDetailT {
  Matrix<S> translation, rotation, scale; // Frames x (3 * joints).
  std::map<int, Matrix<S>> morph_weights;
};
template <class S> struct MotionBandsT {
  SampledMotionT<S> coarse;
  std::vector<MotionDetailT<S>> details; // Finest first.
};
/// Translation, scale, and morph channels use the signal filter. Rotations use
/// a local tangent average around each current frame, then a multiplicative
/// residual. This quaternion extension is a libanima choice. Rejects ambiguous
/// pi rotations in a filter window. Events and sample times are retained.
template <class S>
MotionBandsT<S> decompose_motion(const SampledMotionT<S> &motion, int levels = 3);
/// Empty gains means all ones and reconstructs the input, up to roundoff.
/// Zero gains produce the coarse motion. Negative gains are permitted, provided
/// resulting scales stay positive. Edited bands do not preserve foot contacts.
template <class S>
SampledMotionT<S> reconstruct_motion(const MotionBandsT<S> &bands,
                                     const std::vector<S> &gains = {});
using MotionBands = MotionBandsT<double>;
} // namespace anima
