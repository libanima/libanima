// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <Eigen/Cholesky>

namespace examples::walk_detail {
// Fit one periodic stride, independent of the requested duration or frame rate.
// The body correction is periodic. Swing corrections and their first two
// derivatives vanish at contact boundaries, so planted feet remain untouched.
constexpr int body_terms = 17, swing_terms = 7, terms = body_terms+swing_terms;
inline Eigen::RowVectorXd body_basis(double phase) {
  Eigen::RowVectorXd b = Eigen::RowVectorXd::Zero(terms);
  b[0] = 1;
  for (int k = 1; k <= 8; ++k) {
    b[2*k-1] = std::cos(2*std::acos(-1.)*k*phase);
    b[2*k] = std::sin(2*std::acos(-1.)*k*phase);
  }
  return b;
}
inline Eigen::RowVectorXd swing_basis(double phase, double stance) {
  Eigen::RowVectorXd b = Eigen::RowVectorXd::Zero(terms);
  phase -= std::floor(phase);
  if (phase <= stance) return b;
  const double u = (phase-stance)/(1-stance), angle = std::acos(-1.)*u;
  const double envelope = std::pow(std::sin(angle), 3);
  for (int k = 0; k < swing_terms; ++k)
    b[body_terms+k] = envelope*std::cos(k*angle);
  return b;
}
struct LegPath {
  Eigen::VectorXd vertical, horizontal2, clearance;
  double upper = 0, lower = 0;
};
inline Eigen::VectorXd coordinate_stride(const Eigen::VectorXd &height,
    const std::array<LegPath,2> &legs, double period, double stance) {
  const int n = int(height.size());
  const double dt = period/n, inv_dt2 = 1/(dt*dt);
  Eigen::MatrixXd body(n,terms);
  std::array<Eigen::MatrixXd,2> foot, distance_basis;
  std::array<Eigen::VectorXd,2> reference;
  for (int i = 0; i < n; ++i) body.row(i) = body_basis(double(i)/n);
  auto acceleration = [=](const Eigen::MatrixXd &x) {
    Eigen::MatrixXd a(x.rows(), x.cols());
    for (int i = 0; i < n; ++i)
      a.row(i) = (x.row((i+1)%n)-2*x.row(i)+x.row((i+n-1)%n))*inv_dt2;
    return a;
  };
  for (int leg = 0; leg < 2; ++leg) {
    foot[leg].resize(n,terms);
    for (int i = 0; i < n; ++i)
      foot[leg].row(i) = swing_basis(double(i)/n+(leg ? .5 : 0), stance);
    distance_basis[leg] = body-foot[leg];
    const auto &l = legs[leg];
    Eigen::VectorXd angle(n);
    for (int i = 0; i < n; ++i)
      angle[i] = std::acos(std::clamp((l.horizontal2[i]+l.vertical[i]*l.vertical[i]-
          l.upper*l.upper-l.lower*l.lower)/(2*l.upper*l.lower), -1., 1.));
    // A low-frequency reference retains the stride's flexion and timing while
    // removing the narrow extension notch. It is a kinematic shaping target.
    reference[leg] = Eigen::VectorXd::Constant(n, angle.mean());
    for (int k = 1; k <= 3; ++k) {
      const Eigen::VectorXd c = body.col(2*k-1), s = body.col(2*k);
      reference[leg] += (2./n)*(angle.dot(c)*c+angle.dot(s)*s);
    }
  }
  const Eigen::MatrixXd body_acceleration = acceleration(body);
  auto evaluate = [&](const Eigen::VectorXd &q, Eigen::VectorXd &residual,
                      Eigen::MatrixXd &jacobian) {
    const Eigen::VectorXd dh = body*q;
    if (dh.cwiseAbs().maxCoeff() > .045) return false;
    residual.resize(8*n); jacobian.resize(8*n,terms);
    residual.segment(0,n) = dh/.02;
    jacobian.middleRows(0,n) = body/.02;
    residual.segment(n,n) = acceleration(height+dh).col(0)/3;
    jacobian.middleRows(n,n) = body_acceleration/3;
    for (int leg = 0; leg < 2; ++leg) {
      const auto &l = legs[leg];
      const Eigen::VectorXd df = foot[leg]*q, v = l.vertical+distance_basis[leg]*q;
      if (df.cwiseAbs().maxCoeff() > .05 || (l.clearance+df).minCoeff() < -1e-10)
        return false;
      Eigen::VectorXd angle(n); Eigen::MatrixXd derivative(n,terms);
      for (int i = 0; i < n; ++i) {
        const double cosine = (l.horizontal2[i]+v[i]*v[i]-l.upper*l.upper-l.lower*l.lower)/
                              (2*l.upper*l.lower);
        if (cosine >= std::cos(7*std::acos(-1.)/180) || cosine <= -1) return false;
        angle[i] = std::acos(cosine);
        derivative.row(i) = -v[i]/(l.upper*l.lower*std::sqrt(1-cosine*cosine))*
                            distance_basis[leg].row(i);
      }
      const int row = (2+3*leg)*n;
      residual.segment(row,n) = (angle-reference[leg])/.08;
      jacobian.middleRows(row,n) = derivative/.08;
      residual.segment(row+n,n) = acceleration(angle).col(0)/35;
      jacobian.middleRows(row+n,n) = acceleration(derivative)/35;
      residual.segment(row+2*n,n) = df/.04;
      jacobian.middleRows(row+2*n,n) = foot[leg]/.04;
    }
    return true;
  };
  Eigen::VectorXd q = Eigen::VectorXd::Zero(terms), residual, trial_residual;
  Eigen::MatrixXd jacobian, trial_jacobian;
  if (!evaluate(q,residual,jacobian))
    throw std::invalid_argument("Walk stride has insufficient leg or ground clearance");
  for (int iteration = 0; iteration < 32; ++iteration) {
    Eigen::MatrixXd normal = jacobian.transpose()*jacobian;
    normal.diagonal().array() += 1e-5;
    const Eigen::VectorXd step = normal.ldlt().solve(-jacobian.transpose()*residual);
    bool accepted = false; double weight = 1;
    for (int line = 0; line < 16; ++line, weight *= .5)
      if (evaluate(q+weight*step,trial_residual,trial_jacobian) &&
          trial_residual.squaredNorm() < residual.squaredNorm()) {
        q += weight*step; residual.swap(trial_residual); jacobian.swap(trial_jacobian);
        accepted = true; break;
      }
    if (!accepted || (weight*step).norm() < 1e-8) break;
  }
  return q;
}
} // namespace examples::walk_detail
