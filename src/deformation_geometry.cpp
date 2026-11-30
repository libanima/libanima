// SPDX-License-Identifier: MPL-2.0
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <anima/deformation_geometry.h>
#include <anima/kinematics.h>
#include <anima/rotations.h>
#include <limits>
#include <numeric>
#include <set>
#include <type_traits>
namespace anima {
namespace detail {
template <class S> struct DeformationGeometryData {
  CharacterT<S> character;
  DeformationGeometryOptions options;
  std::vector<GeometryDeformation> methods;
  std::vector<std::optional<DeltaMushModelT<S>>> mush;
};
} // namespace detail
namespace {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using Q = Eigen::Quaterniond;
template <class S> const auto &state_data(const DeformationGeometryT<S> &model) {
  if (!model.data())
    throw std::invalid_argument("Unprepared deformation geometry");
  return *model.data();
}
template <class S> std::vector<S> morphs(const SkinnedMeshT<S> &m, const PoseT<S> &p) {
  auto it = p.morph_weights.find(m.mesh_node);
  const auto &w = it == p.morph_weights.end() ? m.morph_defaults : it->second;
  if (w.size() != m.morph_targets.size())
    throw std::invalid_argument("Deformation morph count mismatch");
  for (S x : w)
    if (!std::isfinite(x))
      throw std::invalid_argument("Nonfinite deformation morph");
  return w;
}
template <class S> Matrix<S> positions(const SkinnedMeshT<S> &m, const PoseT<S> &p) {
  auto x = m.positions;
  auto w = morphs(m, p);
  for (std::size_t k = 0; k < w.size(); ++k)
    if (m.morph_targets[k].positions.size())
      x += w[k] * m.morph_targets[k].positions;
  return x;
}
template <class S> void check_pose(const DeformationGeometryT<S> &model, const PoseT<S> &p) {
  validate(p);
  if (!compatible(*model.character().skeleton, *p.skeleton))
    throw std::invalid_argument("Deformation geometry skeleton mismatch");
}
template <class S>
void check_landmark(const DeformationGeometryT<S> &model, const MeshLandmark &l) {
  const auto &c = model.character();
  if (l.mesh >= c.meshes.size() || l.triangle < 0 ||
      l.triangle >= c.meshes[l.mesh].triangles.rows() || !l.barycentric.allFinite() ||
      (l.barycentric.array() < 0).any() || std::abs(l.barycentric.sum() - 1) > 1e-6)
    throw std::invalid_argument("Invalid deformation landmark");
}
template <class S>
std::vector<std::size_t> selected(const DeformationGeometryT<S> &model,
                                  std::vector<std::size_t> s) {
  if (s.empty()) {
    s.resize(model.character().meshes.size());
    std::iota(s.begin(), s.end(), 0);
  }
  std::set<std::size_t> seen;
  for (auto i : s)
    if (i >= model.character().meshes.size() || !seen.insert(i).second)
      throw std::invalid_argument("Invalid deformation mesh selection");
  return s;
}
template <class S> std::vector<Mat4<S>> matrices(const SkinnedMeshT<S> &m, const PoseT<S> &p) {
  auto g = forward_kinematics(p);
  std::vector<Mat4<S>> out;
  if (m.joint_nodes.empty())
    out.push_back(g[m.mesh_node]);
  else
    for (std::size_t k = 0; k < m.joint_nodes.size(); ++k)
      out.push_back(g[m.joint_nodes[k]] * m.inverse_bind[k]);
  return out;
}
template <class S> double angle_bound(const PoseT<S> &a, const PoseT<S> &b, int j) {
  double result = 0;
  for (; j >= 0; j = a.skeleton->joints()[j].parent)
    result += 1.00001 * double(angular_distance(a.local[j].rotation, b.local[j].rotation));
  return result;
}
// Derivative with respect to the full interval fraction. Chain rule for
// R(u)x(u)+t(u): |x'| + angular_speed*max|x| + |t'|.
template <class S>
double point_speed(const PoseT<S> &a, const PoseT<S> &b, int j, const V &x, const V &y) {
  double radius = std::max(x.norm(), y.norm()), speed = (x - y).norm();
  for (; j >= 0; j = a.skeleton->joints()[j].parent) {
    const double scale = std::max(a.local[j].scale.template cast<double>().cwiseAbs().maxCoeff(),
                                  b.local[j].scale.template cast<double>().cwiseAbs().maxCoeff());
    const double scale_rate =
        (a.local[j].scale.template cast<double>() - b.local[j].scale.template cast<double>())
            .cwiseAbs()
            .maxCoeff();
    speed = scale * speed +
            (1.00001 * double(angular_distance(a.local[j].rotation, b.local[j].rotation)) * scale +
             scale_rate) *
                radius +
            (a.local[j].translation.template cast<double>() -
             b.local[j].translation.template cast<double>())
                .norm();
    radius = scale * radius + std::max(a.local[j].translation.template cast<double>().norm(),
                                       b.local[j].translation.template cast<double>().norm());
  }
  return speed;
}
template <class S> V bind_point(const SkinnedMeshT<S> &m, std::size_t k, const V &x) {
  if (m.joint_nodes.empty())
    return x;
  const Eigen::Matrix4d b = m.inverse_bind[k].template cast<double>();
  return b.topLeftCorner<3, 3>() * x + b.topRightCorner<3, 1>();
}
template <class S> int joint(const SkinnedMeshT<S> &m, std::size_t k) {
  return m.joint_nodes.empty() ? m.mesh_node : m.joint_nodes[k];
}
template <class S> double weight(const SkinnedMeshT<S> &m, Eigen::Index v, std::size_t k) {
  return m.joint_nodes.empty() ? 1 : double(m.weights(v, k));
}
template <class S>
double lbs_bound(const SkinnedMeshT<S> &m, const PoseT<S> &a, const PoseT<S> &b) {
  auto x = positions(m, a), y = positions(m, b);
  double maximum = 0;
  const std::size_t count = std::max(std::size_t(1), m.joint_nodes.size());
  for (Eigen::Index i = 0; i < x.rows(); ++i) {
    double speed = 0;
    for (std::size_t k = 0; k < count; ++k) {
      double w = weight(m, i, k);
      if (w == 0)
        continue;
      speed +=
          w * point_speed(a, b, joint(m, k), bind_point(m, k, V(x.row(i).template cast<double>())),
                          bind_point(m, k, V(y.row(i).template cast<double>())));
    }
    maximum = std::max(maximum, .5 * speed);
  }
  return maximum;
}
template <class S>
std::optional<double> dqs_bound(const SkinnedMeshT<S> &m, const PoseT<S> &a, const PoseT<S> &b,
                                const PoseT<S> &mid) {
  auto ms = matrices(m, mid);
  auto x = positions(m, a), y = positions(m, b), center = positions(m, mid);
  std::vector<Q> q, d;
  std::vector<double> dq, dt;
  std::vector<V> t;
  for (std::size_t k = 0; k < ms.size(); ++k) {
    M r = ms[k].template topLeftCorner<3, 3>().template cast<double>();
    V tr = ms[k].template topRightCorner<3, 1>().template cast<double>();
    Q qr(r), qd = Q(0, tr.x(), tr.y(), tr.z()) * qr;
    qd.coeffs() *= .5;
    q.push_back(qr);
    d.push_back(qd);
    t.push_back(tr);
    // Quaternion speed is half angular speed; half an interval from midpoint.
    dq.push_back(.25 * angle_bound(a, b, joint(m, k)));
    dt.push_back(.5 * point_speed(a, b, joint(m, k), bind_point(m, k, V::Zero()),
                                  bind_point(m, k, V::Zero())));
  }
  double maximum = 0;
  for (Eigen::Index v = 0; v < center.rows(); ++v) {
    std::size_t reference = 0;
    double strongest = -1;
    for (std::size_t k = 0; k < ms.size(); ++k)
      if (weight(m, v, k) > strongest) {
        strongest = weight(m, v, k);
        reference = k;
      }
    Q r(0, 0, 0, 0), dual(0, 0, 0, 0);
    double dr = 0, dd = 0;
    for (std::size_t k = 0; k < ms.size(); ++k) {
      double w = weight(m, v, k);
      if (w == 0)
        continue;
      const double dot = q[reference].dot(q[k]);
      // A fixed sign is required. A crossing of the hemisphere-selection plane
      // can make DQS discontinuous even when the normalization stays nonzero.
      if (k != reference &&
          std::abs(dot) <= dq[reference] + dq[k] + 64 * std::numeric_limits<S>::epsilon())
        return {};
      const double sign = dot < 0 ? -1 : 1;
      r.coeffs() += w * sign * q[k].coeffs();
      dual.coeffs() += w * sign * d[k].coeffs();
      dr += w * dq[k];
      dd += .5 * w * (dt[k] + t[k].norm() * dq[k]);
    }
    const double n = r.norm(), lower = n - dr;
    if (lower <= 1e-8)
      return {};
    // Normalized quaternion perturbation <=2*dr/lower. Orthogonal projection
    // of the dual quaternion changes only the scalar of d*conj(r), not position.
    const double qr = std::min(2., 2 * dr / lower);
    const double translation =
        2 * (dd / lower + dual.norm() * dr / (lower * n) + dual.norm() / n * qr);
    const double shape = .5 * (x.row(v) - y.row(v)).template cast<double>().norm();
    const double rotation = std::min(2., 2 * qr) * center.row(v).template cast<double>().norm();
    maximum = std::max(maximum, shape + rotation + translation);
  }
  return maximum;
}
Eigen::Matrix4d quaternion_cost(const M &c) {
  // K is the symmetric matrix for q^T K q = trace(R(q)^T C), ordered w,x,y,z.
  // It is linear in C and ||K(delta C)||_2 <= ||K(delta C)||_F = 2||delta C||_F.
  Eigen::Matrix4d k = Eigen::Matrix4d::Zero();
  std::array<Eigen::Vector4d, 4> basis;
  for (int i = 0; i < 4; ++i) {
    basis[i] = Eigen::Vector4d::Unit(i);
    Q q(basis[i][0], basis[i][1], basis[i][2], basis[i][3]);
    k(i, i) = (q.toRotationMatrix().transpose() * c).trace();
  }
  for (int i = 0; i < 4; ++i)
    for (int j = i + 1; j < 4; ++j) {
      Eigen::Vector4d v = (basis[i] + basis[j]) / std::sqrt(2.);
      Q q(v[0], v[1], v[2], v[3]);
      k(i, j) = k(j, i) = (q.toRotationMatrix().transpose() * c).trace() - .5 * (k(i, i) + k(j, j));
    }
  return k;
}
Eigen::Matrix4d unpack(const std::array<double, 10> &a) {
  static const int row[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3},
                   col[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
  Eigen::Matrix4d m;
  for (int i = 0; i < 10; ++i)
    m(row[i], col[i]) = m(col[i], row[i]) = a[i];
  return m;
}
template <class S>
std::optional<double> mush_bound(const DeformationGeometryT<S> &model, std::size_t mesh,
                                 const PoseT<S> &a, const PoseT<S> &b, const PoseT<S> &mid) {
  const auto &m = model.character().meshes[mesh];
  const auto &cached = *state_data(model).mush[mesh];
  std::optional<DeltaMushModelT<S>> changed;
  if (cached.morph_weights != morphs(m, mid))
    changed = prepare_delta_mush(m, mid, model.options().delta_mush);
  const auto &dd = changed ? changed->data : cached.data;
  const V origin = dd.origin.template cast<double>();
  auto ms = matrices(m, mid);
  auto x = positions(m, a), y = positions(m, b);
  const double shape = (.5 * (x - y).template cast<double>().rowwise().norm()).maxCoeff();
  double radius = 0;
  for (Eigen::Index i = 0; i < dd.positions.rows(); ++i)
    radius = std::max(radius, (V(dd.positions.row(i).template cast<double>()) - origin).norm());
  std::vector<M> r;
  std::vector<V> t;
  std::vector<double> dr, dt;
  for (std::size_t k = 0; k < ms.size(); ++k) {
    r.push_back(ms[k].template topLeftCorner<3, 3>().template cast<double>());
    t.push_back(r.back() * origin + ms[k].template topRightCorner<3, 1>().template cast<double>());
    dr.push_back(std::min(2., .5 * angle_bound(a, b, joint(m, k))));
    dt.push_back(
        .5 * point_speed(a, b, joint(m, k), bind_point(m, k, origin), bind_point(m, k, origin)));
  }
  double maximum = 0;
  for (Eigen::Index v = 0; v < dd.positions.rows(); ++v) {
    V p = V::Zero();
    std::vector<Eigen::Matrix4d> psi;
    for (const auto &inf : dd.influences[std::size_t(v)]) {
      std::array<double, 10> values;
      for (int i = 0; i < 10; ++i)
        values[i] = double(inf.moment[i]);
      psi.push_back(unpack(values));
      p += psi.back().topRightCorner<3, 1>();
    }
    M c = M::Zero();
    double dc = 0, dq = 0, dtblend = 0;
    for (std::size_t h = 0; h < psi.size(); ++h) {
      const auto &inf = dd.influences[std::size_t(v)][h];
      const auto j = std::size_t(inf.joint);
      const double mass = psi[h](3, 3);
      const V pj = psi[h].topRightCorner<3, 1>();
      const M bj = psi[h].topLeftCorner<3, 3>() - pj * p.transpose();
      const V cj = pj - mass * p;
      // Subtract a common output origin, matching DDM's numerically stable
      // evaluation. The covariance is invariant because the c_j sum to zero.
      const V relative = t[j] - t[0];
      const double relative_change = dt[j] + dt[0];
      c += r[j] * bj + relative * cj.transpose();
      // Uniform implicit smoothers are nonnegative and preserve constants.
      // Their moments are convex sums, so moving every bind vertex by <=shape
      // perturbs first moments by mass*shape and second moments by
      // mass*(2*radius*shape+shape^2), including animated morph channels.
      const double dpj = mass * shape;
      const double db = mass * (2 * radius * shape + shape * shape) + dpj * p.norm() +
                        pj.norm() * shape + dpj * shape;
      const double dcv = 2 * mass * shape;
      dc += dr[j] * bj.norm() + db + relative_change * cj.norm() +
            (relative.norm() + relative_change) * dcv;
      dq += dr[j] * pj.norm() + dpj + dt[j] * mass;
      dtblend += double(inf.translation_weight) * (dr[j] * p.norm() + shape + dt[j]);
    }
    const double radiusv = (V(dd.positions.row(v).template cast<double>()) - origin - p).norm();
    double rotation = 0;
    // The actual DDM implementation switches to reference-bone completion below
    // its rank-two threshold. A bound for the unique Procrustes rotation is valid
    // only when that branch cannot change anywhere in the interval (Weyl bound).
    Eigen::JacobiSVD<M> svd(c);
    const auto sigma = svd.singularValues();
    const double rank_threshold = 64 * std::numeric_limits<S>::epsilon() * (sigma[0] + dc);
    bool stationary = shape == 0;
    for (std::size_t k = 0; k < ms.size(); ++k)
      stationary &= dr[k] == 0 && dt[k] == 0;
    if (!stationary && radiusv > 0 &&
        sigma[1] - dc <= rank_threshold + 256 * std::numeric_limits<S>::epsilon() * sigma[0])
      return {};
    if (dc > 0 && radiusv > 0) {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eig(quaternion_cost(c));
      if (eig.info() != Eigen::Success)
        return {};
      const double gap = eig.eigenvalues()[3] - eig.eigenvalues()[2];
      const double perturb =
          2 * dc + 256 * std::numeric_limits<S>::epsilon() * std::max(1e-30, c.norm());
      if (gap <= 2 * perturb)
        return {};
      // Project the perturbed top eigenvector onto the other eigenspaces:
      // sin(angle)<=||delta K||/(gap-||delta K||). Rotation differences have
      // operator norm twice this sine. Rank-one/ambiguous optima stay unresolved.
      rotation = std::min(2., 2 * perturb / (gap - perturb));
    }
    const double alpha = double(dd.translation_blend[std::size_t(v)]);
    const double localshape = .5 * (x.row(v) - y.row(v)).template cast<double>().norm();
    maximum = std::max(maximum, (1 - alpha) * dq + alpha * dtblend + rotation * radiusv +
                                    localshape + shape);
  }
  return maximum;
}
template <class S>
IKTermT<S> point_term(const DeformationGeometryT<S> &model, const MeshLandmark &first,
                      std::optional<MeshLandmark> second, const Vec3<S> &desired,
                      std::optional<Vec3<S>> normal, double tolerance) {
  check_landmark(model, first);
  if (second)
    check_landmark(model, *second);
  if (!desired.allFinite() || !std::isfinite(tolerance) || tolerance < 0)
    throw std::invalid_argument("Invalid deformation target");
  IKTermT<S> term;
  term.rows = normal ? 1 : 3;
  term.name = normal ? "deformed surface clearance" : "deformed surface contact";
  term.unit = "length";
  term.tolerance = tolerance;
  auto eval = [=](const PoseT<S> &p, const PoseVariables &variables) {
    Vec3<S> value = deformation_point(model, p, first);
    Matrix<S> j = deformation_point_jacobian(model, p, first, variables);
    if (second) {
      value -= deformation_point(model, p, *second);
      j -= deformation_point_jacobian(model, p, *second, variables);
    }
    IKTermEvaluationT<S> e;
    if (normal) {
      e.residual = Eigen::Matrix<S, Eigen::Dynamic, 1>::Zero(1);
      e.residual[0] = std::max(S(0), desired.x() - normal->dot(value));
      e.jacobian = Matrix<S>::Zero(1, j.cols());
      if (e.residual[0] > 0)
        e.jacobian = -normal->transpose() * j;
    } else {
      e.residual = value - desired;
      e.jacobian = std::move(j);
    }
    return e;
  };
  term.evaluate = [=](const PoseT<S> &p, const std::vector<int> &rotations) {
    return eval(p, PoseVariables{rotations, {}});
  };
  term.translation_jacobian = [=](const PoseT<S> &p, const std::vector<int> &translations) {
    return eval(p, PoseVariables{{}, translations}).jacobian;
  };
  return term;
}
} // namespace

template <class S> const CharacterT<S> &DeformationGeometryT<S>::character() const {
  return state_data(*this).character;
}
template <class S> const DeformationGeometryOptions &DeformationGeometryT<S>::options() const {
  return state_data(*this).options;
}
template <class S> GeometryDeformation DeformationGeometryT<S>::method(std::size_t m) const {
  return state_data(*this).methods.at(m);
}
template <class S>
DeformationGeometryT<S> prepare_deformation_geometry(const CharacterT<S> &c,
                                                     const DeformationGeometryOptions &o) {
  validate(c);
  if (!std::isfinite(o.derivative_step) || o.derivative_step < 0)
    throw std::invalid_argument("Invalid deformation derivative step");
  if (!o.mesh_methods.empty() && o.mesh_methods.size() != c.meshes.size())
    throw std::invalid_argument("Deformation method count mismatch");
  auto d = std::make_shared<detail::DeformationGeometryData<S>>();
  d->character = c;
  d->options = o;
  d->methods = o.mesh_methods.empty() ? std::vector<GeometryDeformation>(c.meshes.size(), o.method)
                                      : o.mesh_methods;
  d->mush.resize(c.meshes.size());
  auto pose = rest_pose(c.skeleton);
  for (std::size_t i = 0; i < c.meshes.size(); ++i) {
    if (d->methods[i] != GeometryDeformation::LinearBlend &&
        d->methods[i] != GeometryDeformation::DualQuaternion &&
        d->methods[i] != GeometryDeformation::DirectDeltaMush)
      throw std::invalid_argument("Unknown geometry deformation method");
    if (d->methods[i] == GeometryDeformation::DirectDeltaMush)
      d->mush[i] = prepare_delta_mush(c.meshes[i], pose, o.delta_mush);
  }
  DeformationGeometryT<S> out;
  out.data_ = std::move(d);
  return out;
}
template <class S>
DeformedMeshT<S> deform_geometry(const DeformationGeometryT<S> &model, const PoseT<S> &p,
                                 std::size_t mesh) {
  check_pose(model, p);
  const auto &d = state_data(model);
  const auto &m = d.character.meshes.at(mesh);
  if (d.methods[mesh] == GeometryDeformation::DirectDeltaMush) {
    const auto &cached = *d.mush[mesh];
    if (cached.morph_weights == morphs(m, p))
      return deform_delta_mush(cached, p);
    return deform_delta_mush(prepare_delta_mush(m, p, d.options.delta_mush), p);
  }
  return deform_mesh(m, p,
                     d.methods[mesh] == GeometryDeformation::LinearBlend
                         ? SkinningMethod::LinearBlend
                         : SkinningMethod::DualQuaternion);
}
template <class S>
Vec3<S> deformation_point(const DeformationGeometryT<S> &model, const PoseT<S> &p,
                          const MeshLandmark &l) {
  check_landmark(model, l);
  const auto world = deform_geometry(model, p, l.mesh).positions;
  const auto f = model.character().meshes[l.mesh].triangles.row(l.triangle);
  Vec3<S> point = Vec3<S>::Zero();
  for (int k = 0; k < 3; ++k)
    point += S(l.barycentric[k]) * world.row(f[k]).transpose();
  return point;
}
template <class S>
Matrix<S> deformation_point_jacobian(const DeformationGeometryT<S> &model, const PoseT<S> &p,
                                     const MeshLandmark &l, const PoseVariables &v) {
  check_pose(model, p);
  check_landmark(model, l);
  validate(v, p);
  const double step =
      model.options().derivative_step > 0 ? model.options().derivative_step
                                         : (std::is_same<S, float>::value ? 1e-3 : 1e-5);
  // Check the range before converting to S or doubling the finite-difference step.
  if (step > double(std::numeric_limits<S>::max() / S(2)))
    throw std::invalid_argument("Deformation derivative step is out of scalar range");
  const S h = S(step);
  const S denominator = S(2) * h;
  if (!std::isfinite(h) || h <= S(0) || !std::isfinite(denominator) || denominator <= S(0))
    throw std::invalid_argument("Deformation derivative step is out of scalar range");
  const Eigen::Index count = 3 * (v.rotations.size() + v.translations.size());
  Matrix<S> j(3, count);
  Eigen::Matrix<S, Eigen::Dynamic, 1> d = Eigen::Matrix<S, Eigen::Dynamic, 1>::Zero(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    d[i] = h;
    auto a = apply_pose_increment(p, v, d);
    d[i] = -h;
    auto b = apply_pose_increment(p, v, d);
    d[i] = 0;
    j.col(i) = (deformation_point(model, a, l) - deformation_point(model, b, l)) / denominator;
  }
  return j;
}
template <class S>
IKTermT<S> deformation_target(const DeformationGeometryT<S> &m, const MeshLandmark &l,
                              const Vec3<S> &target, double tolerance) {
  return point_term(m, l, std::optional<MeshLandmark>{}, target, std::optional<Vec3<S>>{},
                    tolerance);
}
template <class S>
IKTermT<S> deformation_relationship(const DeformationGeometryT<S> &m, const MeshLandmark &first,
                                    const MeshLandmark &second, const Vec3<S> &displacement,
                                    double tolerance) {
  return point_term(m, second, std::optional<MeshLandmark>(first), displacement,
                    std::optional<Vec3<S>>{}, tolerance);
}
template <class S>
IKTermT<S> deformation_separation(const DeformationGeometryT<S> &m, const MeshLandmark &first,
                                  const MeshLandmark &second, const Vec3<S> &normal, S distance,
                                  double tolerance) {
  if (!normal.allFinite() || normal.norm() < S(1e-12) || !std::isfinite(distance))
    throw std::invalid_argument("Invalid deformation separation plane");
  return point_term(m, first, std::optional<MeshLandmark>(second), Vec3<S>(distance, 0, 0),
                    std::optional<Vec3<S>>(normal.normalized()), tolerance);
}
template <class S>
CollisionSurfaceT<S> collision_surface(const DeformationGeometryT<S> &model, const PoseT<S> &p,
                                       const std::vector<std::size_t> &selection) {
  check_pose(model, p);
  auto meshes = selected(model, selection);
  Matrix<S> vertices(0, 3);
  Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> faces(0, 3);
  std::vector<MeshLandmark> materials;
  for (auto i : meshes) {
    const auto &m = model.character().meshes[i];
    auto world = deform_geometry(model, p, i).positions;
    const Eigen::Index offset = vertices.rows(), f = faces.rows();
    if (world.rows() > std::numeric_limits<int>::max() - offset ||
        m.triangles.rows() > std::numeric_limits<int>::max() - f)
      throw std::length_error("Deformation surface count overflow");
    vertices.conservativeResize(offset + world.rows(), 3);
    vertices.bottomRows(world.rows()) = world;
    faces.conservativeResize(f + m.triangles.rows(), 3);
    faces.bottomRows(m.triangles.rows()) = (m.triangles.array() + int(offset)).matrix();
    for (int t = 0; t < m.triangles.rows(); ++t)
      materials.push_back({i, t, V(1, 0, 0)});
  }
  return CollisionSurfaceT<S>(vertices, faces, materials);
}
template <class S>
std::optional<double> deformation_displacement_bound(const DeformationGeometryT<S> &model,
                                                     const PoseT<S> &a, const PoseT<S> &b,
                                                     const std::vector<std::size_t> &selection) {
  check_pose(model, a);
  check_pose(model, b);
  for (auto mesh : selected(model,selection))
    if (model.method(mesh)!=GeometryDeformation::LinearBlend)
      for (const auto *p : {&a,&b})
        for (const auto &t : p->local)
          if (!t.scale.isApprox(Vec3<S>::Ones(),S(1e-6)))
            throw std::invalid_argument("DQS/DDM interval bounds require unit local scales");
  auto ac = a, bc = b;
  // Leave per-primitive defaults implicit when both endpoint poses omit the
  // channel. Materializing those defaults into one node channel could replace
  // a different default on another primitive sharing that node.
  for (const auto &mesh : model.character().meshes) {
    const auto key = mesh.mesh_node;
    if (!a.morph_weights.count(key) && !b.morph_weights.count(key))
      continue;
    const auto wa = morphs(mesh, a), wb = morphs(mesh, b);
    if (!a.morph_weights.count(key) && ac.morph_weights.count(key) &&
        ac.morph_weights.at(key) != wa)
      throw std::invalid_argument("Ambiguous shared-node default morph interpolation");
    if (!b.morph_weights.count(key) && bc.morph_weights.count(key) &&
        bc.morph_weights.at(key) != wb)
      throw std::invalid_argument("Ambiguous shared-node default morph interpolation");
    ac.morph_weights[key] = wa;
    bc.morph_weights[key] = wb;
  }
  auto mid = blend(ac, bc, S(.5));
  double maximum = 0, scale = 1;
  for (auto i : selected(model, selection)) {
    const auto &m = model.character().meshes[i];
    // Check that the bound describes a deformation which can actually be evaluated.
    const auto evaluated = deform_geometry(model, mid, i);
    scale += evaluated.positions.template cast<double>().norm();
    std::optional<double> radius;
    switch (model.method(i)) {
    case GeometryDeformation::LinearBlend:
      radius = lbs_bound(m, a, b);
      break;
    case GeometryDeformation::DualQuaternion:
      radius = dqs_bound(m, a, b, mid);
      break;
    case GeometryDeformation::DirectDeltaMush:
      radius = mush_bound(model, i, a, b, mid);
      break;
    }
    if (!radius)
      return {};
    if (!std::isfinite(*radius))
      throw std::overflow_error("Deformation displacement bound overflow");
    maximum = std::max(maximum, *radius);
  }
  return maximum + 256 * std::numeric_limits<S>::epsilon() * scale;
}
#define I(S)                                                                                       \
  template class DeformationGeometryT<S>;                                                          \
  template DeformationGeometryT<S> prepare_deformation_geometry(                                   \
      const CharacterT<S> &, const DeformationGeometryOptions &);                                  \
  template DeformedMeshT<S> deform_geometry(const DeformationGeometryT<S> &, const PoseT<S> &,     \
                                            std::size_t);                                          \
  template Vec3<S> deformation_point(const DeformationGeometryT<S> &, const PoseT<S> &,            \
                                     const MeshLandmark &);                                        \
  template Matrix<S> deformation_point_jacobian(const DeformationGeometryT<S> &, const PoseT<S> &, \
                                                const MeshLandmark &, const PoseVariables &);      \
  template IKTermT<S> deformation_target(const DeformationGeometryT<S> &, const MeshLandmark &,    \
                                         const Vec3<S> &, double);                                 \
  template IKTermT<S> deformation_relationship(const DeformationGeometryT<S> &,                    \
                                               const MeshLandmark &, const MeshLandmark &,         \
                                               const Vec3<S> &, double);                           \
  template IKTermT<S> deformation_separation(const DeformationGeometryT<S> &,                      \
                                             const MeshLandmark &, const MeshLandmark &,           \
                                             const Vec3<S> &, S, double);                          \
  template CollisionSurfaceT<S> collision_surface(                                                 \
      const DeformationGeometryT<S> &, const PoseT<S> &, const std::vector<std::size_t> &);        \
  template std::optional<double> deformation_displacement_bound(                                   \
      const DeformationGeometryT<S> &, const PoseT<S> &, const PoseT<S> &,                         \
      const std::vector<std::size_t> &);
I(float) I(double)
#undef I
} // namespace anima
