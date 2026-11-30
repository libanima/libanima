// SPDX-License-Identifier: MPL-2.0
#include <Eigen/LU>
#include <algorithm>
#include <anima/anima.h>
#include <anima/asset_io.h>
#include <anima/io.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace anima;
namespace {
std::size_t checks = 0;
std::string context;
void check(bool ok, const std::string &message) {
  ++checks;
  if (!ok)
    throw std::runtime_error(context + ": " + message);
}
template <class F> void rejects(F operation, const char *message) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::exception &) {
    rejected = true;
  }
  check(rejected, message);
}
// Independent hierarchy evaluation: recurse through parent links rather than
// calling libanima FK or using its traversal cache.
std::vector<Mat4<double>> hierarchy(const Pose &pose) {
  std::vector<Mat4<double>> result(pose.local.size());
  std::vector<bool> ready(pose.local.size(), false);
  std::function<void(int)> visit = [&](int joint) {
    if (ready[joint])
      return;
    const int parent = pose.skeleton->joints()[joint].parent;
    if (parent >= 0) {
      visit(parent);
      result[joint] = result[parent] * pose.local[joint].matrix();
    } else
      result[joint] = pose.local[joint].matrix();
    ready[joint] = true;
  };
  for (std::size_t j = 0; j < result.size(); ++j)
    visit(int(j));
  return result;
}
// Independent homogeneous weighted sum, including morphs before skinning.
Matrix<double> surface(const SkinnedMesh &mesh, const Pose &pose) {
  const auto world = hierarchy(pose);
  auto points = mesh.positions;
  auto weights = mesh.morph_defaults;
  auto found = pose.morph_weights.find(mesh.mesh_node);
  if (found != pose.morph_weights.end())
    weights = found->second;
  if (weights.empty())
    weights.resize(mesh.morph_targets.size(), 0);
  check(weights.size() == mesh.morph_targets.size(), "Oracle morph layout mismatch");
  for (std::size_t i = 0; i < weights.size(); ++i)
    if (mesh.morph_targets[i].positions.size())
      points += weights[i] * mesh.morph_targets[i].positions;
  Matrix<double> result(points.rows(), 3);
  for (Eigen::Index v = 0; v < points.rows(); ++v) {
    Eigen::Vector4d point(points(v, 0), points(v, 1), points(v, 2), 1);
    Eigen::Vector4d deformed = Eigen::Vector4d::Zero();
    if (mesh.joint_nodes.empty())
      deformed = mesh.mesh_node >= 0 ? (world[mesh.mesh_node] * point).eval() : point;
    else
      for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
        deformed += mesh.weights(v, j) * world[mesh.joint_nodes[j]] * mesh.inverse_bind[j] * point;
    check(std::abs(deformed.w() - 1) < 1e-5, "Oracle homogeneous skin sum changed");
    result.row(v) = deformed.head<3>().transpose();
  }
  return result;
}
double maximum_distance(const Matrix<double> &a, const Matrix<double> &b) {
  check(a.rows() == b.rows() && a.cols() == b.cols(), "Surface row correspondence changed");
  return a.rows() ? (a - b).rowwise().norm().maxCoeff() : 0;
}
double extent(const Character &character) {
  double value = 1;
  const auto pose = rest_pose(character.skeleton);
  for (const auto &matrix : hierarchy(pose))
    value = std::max(value, matrix.block<3, 1>(0, 3).norm());
  for (const auto &mesh : character.meshes) {
    const auto points = surface(mesh, pose);
    if (points.rows())
      value = std::max(value, points.rowwise().norm().maxCoeff());
  }
  return value;
}
double verify_deformation(const Character &character, const Pose &pose, double tolerance) {
  const auto expected = hierarchy(pose);
  const auto actual = forward_kinematics(pose);
  for (std::size_t j = 0; j < expected.size(); ++j)
    check((expected[j] - actual[j]).cwiseAbs().maxCoeff() <= tolerance,
          "FK differs from recursive matrix oracle");
  double error = 0;
  for (const auto &mesh : character.meshes) {
    const double distance =
        maximum_distance(surface(mesh, pose), deform_mesh(mesh, pose).positions);
    check(distance <= tolerance, "Deformation differs from homogeneous skin/morph oracle");
    error = std::max(error, distance);
  }
  return error;
}
Character proportion_target(const Character &prepared) {
  Character target = prepared;
  auto joints = target.skeleton->joints();
  for (std::size_t j = 0; j < joints.size(); ++j)
    if (joints[j].parent >= 0)
      joints[j].rest.translation *= j % 2 ? 1.12 : .93;
  target.skeleton = std::make_shared<const Skeleton>(joints);
  target.clips.clear();
  const auto old_rest = hierarchy(rest_pose(prepared.skeleton));
  const auto new_rest = hierarchy(rest_pose(target.skeleton));
  for (auto &mesh : target.meshes)
    for (std::size_t k = 0; k < mesh.joint_nodes.size(); ++k) {
      const int joint = mesh.joint_nodes[k];
      mesh.inverse_bind[k] = new_rest[joint].inverse() * old_rest[joint] * mesh.inverse_bind[k];
    }
  validate(target);
  return target;
}
bool unit_motion(const SampledMotion &motion) {
  for (const auto &local : motion.local)
    if (!local.scale.isApprox(Vec3<double>::Ones(), 1e-6))
      return false;
  for (const auto &joint : motion.skeleton->joints())
    if (!joint.rest.scale.isApprox(Vec3<double>::Ones(), 1e-6))
      return false;
  return true;
}
void same_events(const std::vector<Event> &a, const std::vector<Event> &b, double tolerance) {
  check(a.size() == b.size(), "Event count changed during interchange");
  for (std::size_t i = 0; i < a.size(); ++i)
    check(a[i].name == b[i].name && std::abs(a[i].begin - b[i].begin) <= tolerance &&
              std::abs(a[i].end - b[i].end) <= tolerance,
          "Event identity/timing changed during interchange");
}
// Nominal joint orientation follows rotation channels. A hierarchy with
// anisotropic scale may shear its world matrix, whose polar rotation is a
// different quantity. Recurse independently of the library traversal/API.
std::vector<Mat3<double>> orientations(const Pose &pose) {
  std::vector<Mat3<double>> result(pose.local.size());
  std::vector<bool> ready(pose.local.size(), false);
  std::function<void(int)> visit = [&](int joint) {
    if (ready[joint])
      return;
    result[joint] = pose.local[joint].rotation.normalized().toRotationMatrix();
    const int parent = pose.skeleton->joints()[joint].parent;
    if (parent >= 0) {
      visit(parent);
      result[joint] = result[parent] * result[joint];
    }
    ready[joint] = true;
  };
  for (std::size_t j = 0; j < result.size(); ++j)
    visit(int(j));
  return result;
}
struct Case {
  std::filesystem::path path;
  AssetLoadOptions options;
};
void run(const Case &fixture, const std::filesystem::path &output, std::ofstream &report,
         std::size_t case_index) {
  context = fixture.path.filename().string() + " import";
  const auto imported = load_asset(fixture.path, fixture.options);
  check(imported.character.skeleton && !imported.character.clips.empty(),
        "Independent fixture must supply actual animation");
  const auto &source = imported.character;
  const double scale = extent(source), exact_tolerance = 2e-9 * scale,
               float_tolerance = 2e-5 * scale;
  context = fixture.path.filename().string() + " preparation";
  auto preparation = prepare_retarget_target(source);
  check(preparation.original_clips.size() == source.clips.size() &&
            preparation.character.clips.empty(),
        "Target preparation reassigned source clips");
  const auto target = proportion_target(preparation.character);
  double rest_error = 0;
  for (std::size_t m = 0; m < source.meshes.size(); ++m) {
    const auto before = surface(source.meshes[m], rest_pose(source.skeleton));
    rest_error =
        std::max(rest_error,
                 maximum_distance(before, surface(target.meshes[m], rest_pose(target.skeleton))));
  }
  check(rest_error <= exact_tolerance,
        "Prepared/proportioned target changed the bound rest surface");
  auto mapping = suggest_mapping(*source.skeleton, *target.skeleton);
  for (std::size_t j = 0; j < mapping.map.target_to_source.size(); ++j)
    check(mapping.map.target_to_source[j] == int(j),
          "Exact-name same-hierarchy mapping needs manual correction");
  // This fixture deliberately retains names and hierarchy. It does not establish
  // anatomical mapping between unrelated character rigs.
  RetargetOptions retarget_options;
  for (std::size_t j = 0; j < source.skeleton->size(); ++j)
    if (source.skeleton->joints()[j].parent < 0) {
      retarget_options.source_root = retarget_options.target_root = int(j);
      break;
    }
  retarget_options.root_scale = 1.12;
  for (std::size_t clip_index = 0; clip_index < source.clips.size(); ++clip_index) {
    context = fixture.path.filename().string() + " clip " + std::to_string(clip_index);
    const auto clip_context = context;
    context = clip_context + " resample";
    auto motion = resample(source.clips[clip_index], 30);
    verify_deformation(source, sample(motion, motion.start), exact_tolerance);
    const bool scaled_source = !unit_motion(motion);
    double retarget_rotation_error = 0;
    context = clip_context + " retarget";
    auto result = retarget(motion, target.skeleton, mapping.map, retarget_options);
    check(result.unmapped_target_joints.empty(),
          "Exact mapped source left unmapped target joints");
    SampledMotion transferred = std::move(result.motion);
    Character result_character = target;
    const auto source_reference = rest_pose(source.skeleton);
    const auto target_reference = rest_pose(target.skeleton);
    const auto source_rest = hierarchy(source_reference);
    const auto target_rest = hierarchy(target_reference);
    const auto source_orientations = orientations(source_reference);
    const auto target_orientations = orientations(target_reference);
    same_events(motion.events, transferred.events, 1e-12);
    for (const auto &track : motion.morph_weights) {
      auto found = transferred.morph_weights.find(track.first);
      check(found != transferred.morph_weights.end() && found->second == track.second,
            "Retarget changed mapped morph animation");
    }
    for (std::size_t f = 0; f < motion.frames(); ++f) {
      const double time = motion.start + f * motion.interval;
      const auto source_pose = sample(motion, time);
      const auto target_pose = sample(transferred, time);
      const auto old_world = hierarchy(source_pose), new_world = hierarchy(target_pose);
      const auto old_orientation = orientations(source_pose);
      const auto new_orientation = orientations(target_pose);
      for (std::size_t j = 0; j < old_world.size(); ++j) {
        const Mat3<double> expected = old_orientation[j] *
                                      source_orientations[j].transpose() * target_orientations[j];
        const double rotation_error = (expected - new_orientation[j]).norm();
        retarget_rotation_error = std::max(retarget_rotation_error, rotation_error);
        check(rotation_error < 1e-8, "Retarget nominal world orientation changed at joint " +
                                        std::to_string(j));
        const Vec3<double> expected_scale = target_reference.local[j].scale.cwiseProduct(
            source_pose.local[j].scale.cwiseQuotient(source_reference.local[j].scale));
        check((target_pose.local[j].scale - expected_scale).norm() <=
                  1e-10 * std::max(1., expected_scale.norm()),
              "Retarget dropped source relative scale animation");
      }
      const int root = retarget_options.source_root;
      const Vec3<double> desired =
          target_rest[root].block<3, 1>(0, 3) +
          1.12 * (old_world[root].block<3, 1>(0, 3) - source_rest[root].block<3, 1>(0, 3));
      check((desired - new_world[root].block<3, 1>(0, 3)).norm() < exact_tolerance,
            "Explicit root displacement scaling changed");
    }
    auto bad_map = mapping.map;
    bad_map.target_to_source[0] = int(source.skeleton->size());
    rejects([&] { retarget(motion, target.skeleton, bad_map, retarget_options); },
            "Invalid imported-rig mapping was accepted");
    transferred.events.push_back({"workflow-marker",
                                  transferred.start + .25 * transferred.duration(),
                                  transferred.start + .5 * transferred.duration()});
    context = clip_context + " retime";
    const auto edited = retime(transferred, .8);
    check(edited.frames() == transferred.frames() &&
              std::abs(edited.duration() * .8 - transferred.duration()) < 1e-9,
          "Retiming changed sample identity or timing ratio");
    context = clip_context + " to_clip";
    result_character.clips = {to_clip(edited)};
    const auto base =
        output / ("asset-" + std::to_string(case_index) + "-clip-" + std::to_string(clip_index));
    auto glb = base;
    glb += ".glb";
    context = clip_context + " glTF export";
    const auto saved = save_gltf(glb, result_character);
    check(saved.bytes > 0, "Empty character export");
    auto read_options = fixture.options;
    read_options.clip = 0;
    read_options.auto_bvh_up = false;
    context = clip_context + " glTF reload";
    const auto loaded = load_asset(glb, read_options);
    check(loaded.character.clips.size() == 1 &&
              loaded.character.meshes.size() == result_character.meshes.size() &&
              loaded.character.skeleton->size() == result_character.skeleton->size(),
          "Export changed hierarchy, mesh, or selected clip count");
    same_events(edited.events, loaded.character.clips[0].events, 1e-9);
    double joint_error = 0, surface_error = 0, oracle_error = 0;
    for (int step = 0; step <= 32; ++step) {
      const double time = edited.start + edited.duration() * step / 32.;
      const auto expected = sample(edited, time);
      const auto actual = sample(loaded.character.clips[0], time);
      const auto expected_world = hierarchy(expected), actual_world = hierarchy(actual);
      for (std::size_t j = 0; j < expected_world.size(); ++j) {
        const double error = (expected_world[j] - actual_world[j]).cwiseAbs().maxCoeff();
        joint_error = std::max(joint_error, error);
        check(error <= float_tolerance,
              "Export/reload changed a joint transform beyond float tolerance");
      }
      for (std::size_t m = 0; m < result_character.meshes.size(); ++m) {
        const double error = maximum_distance(surface(result_character.meshes[m], expected),
                                              surface(loaded.character.meshes[m], actual));
        surface_error = std::max(surface_error, error);
        check(error <= float_tolerance,
              "Export/reload changed surface motion beyond float tolerance");
      }
      oracle_error =
          std::max(oracle_error, verify_deformation(result_character, expected, exact_tolerance));
      verify_deformation(loaded.character, actual, exact_tolerance);
      const double source_time = transferred.start + .8 * (time - edited.start);
      const auto before_edit = hierarchy(sample(transferred, source_time));
      for (std::size_t j = 0; j < before_edit.size(); ++j)
        check((before_edit[j] - expected_world[j]).cwiseAbs().maxCoeff() <= exact_tolerance,
              "Retiming changed the corresponding spatial pose");
    }
    context = clip_context + " native bundle";
    MotionAsset bundle;
    bundle.id = fixture.path.filename().string();
    bundle.metadata["workflow"] =
        scaled_source ? "scaled-retarget-edit-export" : "retarget-edit-export";
    bundle.motion = edited;
    auto native = base;
    native += ".anima";
    save_motion(native, bundle);
    const auto reread = load_asset(native);
    check(reread.motion.id == bundle.id && reread.motion.metadata == bundle.metadata &&
              reread.motion.motion.frames() == edited.frames(),
          "Native bundle lost motion identity or metadata");
    same_events(edited.events, reread.motion.motion.events, 1e-12);
    for (std::size_t f = 0; f < edited.frames(); ++f)
      for (std::size_t j = 0; j < edited.skeleton->size(); ++j)
        check((edited.frame(f)[j].matrix() - reread.motion.motion.frame(f)[j].matrix()).norm() <=
                  exact_tolerance,
              "Native bundle changed an edited sample");
    for (const auto &morph : edited.morph_weights) {
      const auto found = reread.motion.motion.morph_weights.find(morph.first);
      check(found != reread.motion.motion.morph_weights.end() &&
                (found->second - morph.second).norm() <= 1e-10,
            "Native bundle lost a morph trajectory");
    }
    AssetLoadOptions budget;
    budget.gltf.max_nodes = 1;
    rejects([&] { load_asset(glb, budget); }, "Imported workflow ignored loader node budget");
    report << fixture.path.filename().string() << ',' << clip_index << ','
           << source.skeleton->size() << ',' << source.meshes.size() << ',' << motion.frames()
           << ','
           << (scaled_source ? "scaled-retarget-edit-export" : "retarget-edit-export")
           << ',' << rest_error << ',' << retarget_rotation_error << ',' << joint_error << ','
           << surface_error << ',' << oracle_error << ',' << float_tolerance << '\n';
    std::cout << context << ": "
              << (scaled_source ? "scaled retarget/edit/export" : "retarget/edit/export")
              << ", max surface error " << surface_error << '\n';
  }
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc < 3)
      throw std::invalid_argument(
          "Usage: asset_workflows ASSET_DIRECTORY OUTPUT [--fbx FILE] [--bvh-z FILE]");
    const std::filesystem::path assets = argv[1], output = argv[2];
    std::vector<Case> cases;
    for (const char *name : {"CesiumMan.glb", "RiggedSimple.glb", "Fox.glb"})
      cases.push_back({assets / "khronos" / name, {}});
    for (int i = 3; i < argc; i += 2) {
      if (i + 1 >= argc)
        throw std::invalid_argument("Missing asset path");
      Case c{argv[i + 1], {}};
      const std::string flag = argv[i];
      if (flag == "--bvh-z") {
        c.options.bvh.basis = up_axis_basis("z");
        c.options.bvh.unit_scale = .01; // Explicit test setting, not inferred physical units.
      } else if (flag != "--fbx")
        throw std::invalid_argument("Unknown workflow fixture option");
      cases.push_back(c);
    }
    std::filesystem::create_directories(output);
    std::ofstream report(output / "workflow-results.csv");
    check(bool(report), "Cannot create workflow results");
    report << "asset,clip,joints,meshes,source_frames,path,rest_surface_error,retarget_rotation_"
              "error,max_matrix_error,max_"
              "surface_error,oracle_error,float_tolerance\n"
           << std::setprecision(17);
    for (std::size_t i = 0; i < cases.size(); ++i)
      run(cases[i], output, report, i);
    report.close();
    check(bool(report), "Cannot finish workflow results");
    std::cout << checks << " independent asset workflow checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << context << ": " << error.what() << '\n';
    return 1;
  }
}
