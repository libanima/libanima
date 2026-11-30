// SPDX-License-Identifier: MPL-2.0
#include <anima/anima.h>
#include <anima/deformation_geometry.h>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
using namespace anima;
namespace {
int checks = 0;
void require(bool value, const char *message) {
  ++checks;
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const char *message) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, message);
}
template <class S> CharacterT<S> cube(bool articulated = true) {
  CharacterT<S> c;
  JointT<S> a;
  a.name = "root";
  std::vector<JointT<S>> joints{a};
  if (articulated) {
    JointT<S> b;
    b.name = "twist";
    b.parent = 0;
    joints.push_back(b);
  }
  c.skeleton = std::make_shared<const SkeletonT<S>>(joints);
  SkinnedMeshT<S> m;
  m.name = "cube";
  m.mesh_node = 0;
  m.positions.resize(8, 3);
  m.positions << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1;
  m.positions *= S(.2);
  m.triangles.resize(12, 3);
  m.triangles << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0,
      5, 4, 3, 7, 6, 3, 6, 2;
  m.joint_nodes = {0};
  if (articulated)
    m.joint_nodes.push_back(1);
  m.inverse_bind.resize(m.joint_nodes.size(), Mat4<S>::Identity());
  m.weights = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Constant(
      8, m.joint_nodes.size(), S(1) / S(m.joint_nodes.size()));
  c.meshes = {m};
  return c;
}
template <class S>
SampledMotionT<S> moving(const CharacterT<S> &c, const Vec3<S> &first, const Vec3<S> &last,
                         int frames = 3) {
  SampledMotionT<S> m;
  m.skeleton = c.skeleton;
  m.interval = .5;
  for (int i = 0; i < frames; ++i) {
    auto p = rest_pose(c.skeleton);
    p.local[0].translation = first + (last - first) * S(double(i) / (frames - 1));
    m.local.insert(m.local.end(), p.local.begin(), p.local.end());
  }
  return m;
}
template <class S> void run() {
  using V = Vec3<S>;
  const double eps = std::is_same<S, float>::value ? 3e-4 : 2e-8;
  auto c = cube<S>();
  auto p = rest_pose(c.skeleton);
  p.local[0].translation = V(S(.1), S(.2), S(-.3));
  p.local[1].rotation = rotation_exp<S>(V(S(.8), S(.1), 0));
  MeshLandmark point{0, 3, Eigen::Vector3d(.2, .3, .5)};
  for (auto method : {GeometryDeformation::LinearBlend, GeometryDeformation::DualQuaternion,
                      GeometryDeformation::DirectDeltaMush}) {
    DeformationGeometryOptions options;
    options.method = method;
    options.delta_mush.iterations = 3;
    auto model = prepare_deformation_geometry(c, options);
    auto actual = deform_geometry(model, p, 0);
    DeformedMeshT<S> reference;
    if (method == GeometryDeformation::DirectDeltaMush)
      reference = deform_delta_mush(prepare_delta_mush(c.meshes[0], p, options.delta_mush), p);
    else
      reference =
          deform_mesh(c.meshes[0], p,
                      method == GeometryDeformation::LinearBlend ? SkinningMethod::LinearBlend
                                                                 : SkinningMethod::DualQuaternion);
    require((actual.positions - reference.positions).norm() < eps,
            "Geometry does not use actual deformer");
    const auto f = c.meshes[0].triangles.row(point.triangle);
    V expected = V::Zero();
    for (int k = 0; k < 3; ++k)
      expected += S(point.barycentric[k]) * reference.positions.row(f[k]).transpose();
    require((deformation_point(model, p, point) - expected).norm() < eps,
            "Barycentric geometry point mismatch");
    PoseVariables variables{{0, 1}, {0}};
    auto j = deformation_point_jacobian(model, p, point, variables);
    require((j.rightCols(3) - Mat3<S>::Identity()).norm() < 20 * eps,
            "Root translation derivative");
    if (method == GeometryDeformation::LinearBlend) {
      auto skin = bind_surface_point(c.meshes[0], p, point.triangle,
                                     V(point.barycentric.template cast<S>()));
      require((j - whole_body_point_jacobian(p, skin, variables)).norm() < 20 * eps,
              "Numerical surface Jacobian differs from analytic LBS");
    }
    // Translation equivariance and a separately sized step test rotation columns.
    Eigen::Matrix<S, Eigen::Dynamic, 1> d = Eigen::Matrix<S, Eigen::Dynamic, 1>::Zero(9);
    d[3] = S(.0003);
    auto changed = apply_pose_increment(p, variables, d);
    V prediction = deformation_point(model, p, point) + j * d;
    require((deformation_point(model, changed, point) - prediction).norm() < 20 * eps,
            "Deformation derivative prediction");
    V target = deformation_point(model, p, point) + V(S(.04), S(-.03), S(.02));
    IKPriorityT<S> contact;
    contact.custom_terms = {deformation_target(model, point, V(target), 1e-4)};
    WholeBodyOptions solve;
    solve.variables = PoseVariables{{}, {0}};
    auto result = solve_whole_body(p, {contact}, solve);
    require((deformation_point(model, result.pose, point) - target).norm() < S(2e-4),
            "Deformation-aware contact solve");
    auto term = deformation_relationship(
        model, point, MeshLandmark{0, 4, Eigen::Vector3d(.2, .3, .5)}, V::Zero().eval());
    require(term.evaluate(p, {0, 1}).residual.size() == 3, "Relative deformed contact unavailable");
    auto surface = collision_surface(model, p);
    require((surface.positions() - actual.positions).norm() < eps,
            "Collision snapshot has wrong deformer");
    auto a = p, b = p;
    a.local[1].rotation = rotation_exp<S>(V(S(.2), S(.1), 0));
    b.local[1].rotation = rotation_exp<S>(V(S(.3), S(.14), S(.06)));
    b.local[0].translation += V(S(.03), S(.02), S(-.01));
    auto mid = blend(a, b, S(.5));
    auto radius = deformation_displacement_bound(model, a, b);
    require(bool(radius), "Regular deformation interval unnecessarily unresolved");
    auto center = deform_geometry(model, mid, 0).positions;
    for (int i = 0; i <= 60; ++i) {
      auto sample_pose = blend(a, b, S(double(i) / 60));
      auto sampled = deform_geometry(model, sample_pose, 0).positions;
      for (int v = 0; v < sampled.rows(); ++v)
        require((sampled.row(v) - center.row(v)).norm() <= *radius + eps,
                "Deformation bound underestimated a trajectory");
    }
    // Animated morphs need the same actual deformer and interval bounds.
    auto cm = c;
    MorphTargetT<S> morph;
    morph.positions = Matrix<S>::Zero(8, 3);
    for (int v = 0; v < 8; ++v)
      morph.positions(v, 1) = S(.04) * (S(1) + cm.meshes[0].positions(v, 0));
    cm.meshes[0].morph_targets = {morph};
    cm.meshes[0].morph_defaults = {0};
    auto mm = prepare_deformation_geometry(cm, options);
    a.morph_weights[0] = {S(.1)};
    b.morph_weights[0] = {S(.7)};
    mid = blend(a, b, S(.5));
    radius = deformation_displacement_bound(mm, a, b);
    require(bool(radius), "Regular morph interval unresolved");
    center = deform_geometry(mm, mid, 0).positions;
    for (int i = 0; i <= 30; ++i) {
      auto sample_pose = blend(a, b, S(double(i) / 30));
      auto sampled = deform_geometry(mm, sample_pose, 0).positions;
      for (int v = 0; v < sampled.rows(); ++v)
        require((sampled.row(v) - center.row(v)).norm() <= *radius + eps,
                "Morph deformation bound underestimated");
    }
    auto morphed = deform_geometry(mm, b, 0);
    if (method == GeometryDeformation::DirectDeltaMush) {
      auto independent =
          deform_delta_mush(prepare_delta_mush(cm.meshes[0], b, options.delta_mush), b);
      require((morphed.positions - independent.positions).norm() < eps,
              "Animated morph DDM did not reprepare actual shape");
    }
    auto locked = model;
    auto original = deform_geometry(locked, p, 0).positions;
    c.meshes[0].positions *= S(2);
    require((deform_geometry(locked, p, 0).positions - original).norm() < eps,
            "Prepared geometry was not independent of input edits");
    c.meshes[0].positions /= S(2);
  }
  // A DQS hemisphere crossing and the corresponding DDM nonunique optimum
  // cannot be certified by looking only at endpoint/midpoint samples.
  for (auto method : {GeometryDeformation::DualQuaternion, GeometryDeformation::DirectDeltaMush}) {
    DeformationGeometryOptions o;
    o.method = method;
    o.delta_mush.iterations = 3;
    auto model = prepare_deformation_geometry(c, o);
    auto a = rest_pose(c.skeleton), b = a;
    a.local[1].rotation = rotation_exp<S>(V(S(3.0), 0, 0));
    b.local[1].rotation = rotation_exp<S>(V(S(3.283185307179586), 0, 0));
    require(!deformation_displacement_bound(model, a, b),
            "Ambiguous deformation interval incorrectly bounded");
  }
  // Straddle the implementation's numerical rank threshold on an elongated
  // mesh. An exact-eigenvector bound alone must not certify the completion branch.
  {
    auto slender = cube<S>();
    const S thickness = S(std::sqrt(128 * std::numeric_limits<S>::epsilon()));
    slender.meshes[0].positions.col(1) *= thickness;
    slender.meshes[0].positions.col(2) *= thickness;
    DeformationGeometryOptions o;
    o.method = GeometryDeformation::DirectDeltaMush;
    o.delta_mush.iterations = 3;
    auto model = prepare_deformation_geometry(slender, o);
    auto a = rest_pose(slender.skeleton), b = a;
    a.local[1].rotation = rotation_exp<S>(V(S(1.8), 0, 0));
    b.local[1].rotation = rotation_exp<S>(V(S(2.4), 0, 0));
    auto dm = prepare_delta_mush(slender.meshes[0], a, o.delta_mush);
    std::vector<int> rank_a, rank_b;
    deform_delta_mush(dm, a, &rank_a);
    deform_delta_mush(dm, b, &rank_b);
    require(rank_a.empty() && !rank_b.empty(),
            "Rank-threshold fixture does not cross the actual branch");
    require(!deformation_displacement_bound(model, a, b),
            "DDM rank-threshold crossing certified using wrong branch");
  }
  // Distinct defaults on primitives sharing a node must remain distinct when
  // poses omit that node's morph channel.
  {
    auto shared = cube<S>();
    MorphTargetT<S> morph;
    morph.positions = Matrix<S>::Zero(8, 3);
    morph.positions.col(1).setConstant(S(.2));
    shared.meshes[0].morph_targets = {morph};
    shared.meshes[0].morph_defaults = {0};
    shared.meshes.push_back(shared.meshes[0]);
    shared.meshes[1].morph_defaults = {1};
    auto model = prepare_deformation_geometry(shared);
    auto a = rest_pose(shared.skeleton), b = a;
    auto bound = deformation_displacement_bound(model, a, b);
    require(bound && *bound < 1e-3, "Shared-node defaults changed a stationary surface");
    b.morph_weights[0] = {S(.5)};
    rejects([&] { deformation_displacement_bound(model, a, b); },
            "Ambiguous default interpolation silently selected one primitive");
  }
  // Multiple meshes preserve source material identities. Independent rigid
  // translation has a known exact swept-box result for all three deformers.
  auto actor = cube<S>(false), obstacle = cube<S>(false);
  for (auto method : {GeometryDeformation::LinearBlend, GeometryDeformation::DualQuaternion,
                      GeometryDeformation::DirectDeltaMush}) {
    auto m = moving<S>(actor, V(-1, 0, 0), V(1, 0, 0), 2),
         stationary = moving<S>(obstacle, V::Zero(), V::Zero(), 2);
    auto assembly = assemble_motions<S>({actor, obstacle}, {m, stationary});
    DeformationGeometryOptions o;
    o.mesh_methods = {method, GeometryDeformation::LinearBlend};
    o.delta_mush.iterations = 2;
    auto model = prepare_deformation_geometry(assembly.character, o);
    MotionGeometryPair pair{{0}, {1}, false};
    auto report = motion_collisions(model, assembly.motion, {pair});
    require(report.has_collision(), "Deformed interval crossing missed");
    require(report.intervals[0].witness.pairs.empty() ||
                report.intervals[0].witness.pairs[0].second.mesh == 1,
            "Lost material mesh identity");
    for (std::size_t f = 0; f < assembly.motion.frames(); ++f)
      assembly.motion.frame(f)[0].translation.y() = S(2);
    require(motion_collisions(model, assembly.motion, {pair}).clear(),
            "Separated deformed sweep not certified");
    MotionCollisionOptions budget;
    budget.max_queries = 1;
    require(!motion_collisions(model, assembly.motion, {pair}, budget).clear(),
            "Exhausted budget certified clear");
    // Penetrating middle sample, with endpoints fixed and root translation free.
    m = moving<S>(actor, V(-1, S(.3), 0), V(1, S(.3), 0), 3);
    stationary = moving<S>(obstacle, V::Zero(), V::Zero(), 3);
    assembly = assemble_motions<S>({actor, obstacle}, {m, stationary});
    model = prepare_deformation_geometry(assembly.character, o);
    GeometryMotionOptions fix;
    fix.temporal.solver.variables = PoseVariables{{}, {0}};
    fix.temporal.max_iterations = 2;
    fix.temporal.acceleration_weight = 0;
    fix.temporal.linear_acceleration_weight = 0;
    fix.max_iterations = 16;
    fix.max_refinements = 5;
    fix.collision.collision.clearance = .005;
    fix.safety_margin = .02;
    auto repaired = refine_geometry_motion(model, assembly.motion, {pair}, {}, fix);
    require(repaired.before.has_collision(), "Repair input did not collide");
    if (!repaired.collision_free)
      std::cerr << "method " << int(method) << " iterations " << repaired.iterations
                << " refinements " << repaired.refinements << " frames " << repaired.motion.frames()
                << " status " << int(repaired.status) << "\n";
    require(repaired.collision_free,
            "Selected-deformer sequence clearance did not resolve simple overlap");
    require(repaired.constraints_satisfied, "Unexpected preservation failure");
    require(repaired.motion.frame(0)[0].translation == assembly.motion.frame(0)[0].translation,
            "Fixed start changed");
  }
  auto bad = rest_pose(c.skeleton);
  bad.local[0].scale.x() = S(2);
  auto model = prepare_deformation_geometry(c);
  require(deformation_displacement_bound(model, bad, p).has_value(),
          "LBS affine interval should have a displacement bound");
  DeformationGeometryOptions nonrigid;
  nonrigid.method = GeometryDeformation::DualQuaternion;
  auto dual = prepare_deformation_geometry(c, nonrigid);
  rejects([&] { deformation_displacement_bound(dual, bad, p); },
          "Dual-quaternion scaled interval should reject");
  rejects([&] { deformation_point(model, p, MeshLandmark{4, 0, Eigen::Vector3d(1, 0, 0)}); },
          "Invalid mesh landmark accepted");
  auto rejects_step = [&](double step) {
    DeformationGeometryOptions options;
    options.derivative_step = step;
    auto custom = prepare_deformation_geometry(c, options);
    bool rejected = false;
    try {
      deformation_point_jacobian(custom, p, point, PoseVariables{{}, {0}});
    } catch (const std::invalid_argument &error) {
      rejected = std::string(error.what()) == "Deformation derivative step is out of scalar range";
    }
    require(rejected, "Unrepresentable derivative step was not rejected before perturbation");
  };
  rejects_step(double(std::numeric_limits<S>::max())); // 2*h overflows in either scalar type.
  if constexpr (std::is_same<S, float>::value) {
    rejects_step(1e-300); // Positive in double, but zero after conversion to float.
    rejects_step(std::numeric_limits<double>::max()); // Outside the float conversion range.
  }
  DeformationGeometryOptions custom_step;
  custom_step.derivative_step = 1e-2;
  auto custom = prepare_deformation_geometry(c, custom_step);
  auto derivative = deformation_point_jacobian(custom, p, point, PoseVariables{{}, {0}});
  require((derivative - Mat3<S>::Identity()).norm() < 20 * eps,
          "Representable custom derivative step changed translation Jacobian");
  DeformationGeometryOptions invalid;
  invalid.mesh_methods = {GeometryDeformation::LinearBlend, GeometryDeformation::DualQuaternion};
  rejects([&] { prepare_deformation_geometry(c, invalid); }, "Invalid method count accepted");
}
} // namespace
int main() {
  try {
    run<double>();
    run<float>();
    std::cout << checks << " deformation geometry checks passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
