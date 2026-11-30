// SPDX-License-Identifier: MPL-2.0
#pragma once
#include "retarget_ground_support.h"
#include <anima/retarget_setup.h>

namespace examples {
namespace surface_motion_detail {
using Vertex = std::pair<std::size_t, Eigen::Index>;
inline std::vector<std::vector<Vertex>> foot_vertices(
    const anima::Character &character, const std::vector<anima::FootLimb> &feet) {
  std::vector<std::vector<Vertex>> result(feet.size());
  for (std::size_t k = 0; k < feet.size(); ++k) {
    auto belongs = [&](int joint) {
      while (joint >= 0 && joint != feet[k].chain[2])
        joint = character.skeleton->joints()[joint].parent;
      return joint >= 0;
    };
    for (std::size_t m = 0; m < character.meshes.size(); ++m) {
      const auto &mesh = character.meshes[m];
      for (Eigen::Index v = 0; v < mesh.positions.rows(); ++v) {
        double weight = mesh.joint_nodes.empty() ? double(belongs(mesh.mesh_node)) : 0;
        for (std::size_t j = 0; j < mesh.joint_nodes.size(); ++j)
          if (belongs(mesh.joint_nodes[j]))
            weight += mesh.weights(v, j);
        if (weight >= .5)
          result[k].emplace_back(m, v);
      }
    }
    if (result[k].empty())
      throw std::invalid_argument("Source support needs foot-weighted surfaces on both characters");
  }
  return result;
}
inline std::vector<double> heights(const anima::Character &character, const anima::Pose &pose,
                                  const std::vector<std::vector<Vertex>> &vertices) {
  std::vector<anima::Matrix<double>> meshes;
  for (const auto &mesh : character.meshes)
    meshes.push_back(anima::deform_mesh(mesh, pose).positions);
  std::vector<double> result(vertices.size(), std::numeric_limits<double>::infinity());
  for (std::size_t k = 0; k < vertices.size(); ++k)
    for (const auto &[mesh, vertex] : vertices[k])
      result[k] = std::min(result[k], meshes[mesh](vertex, 1));
  return result;
}
} // namespace surface_motion_detail

struct SurfaceMotionFrame {
  std::vector<double> source_clearance, requested_clearance, clearance_error;
  double root_shift_y = 0, endpoint_error = 0;
};
struct SurfaceMotionResult {
  anima::SampledMotion motion;
  std::vector<SurfaceMotionFrame> frames;
  bool satisfied = true;
};

// Preserve source ankle trajectories relative to the hips, scaled by leg length,
// and each foot's deformed surface clearance. Reference-rotation transfer supplies
// ankle/body orientations. A shared vertical root calibration is selected inside
// both legs' reach bounds across the clip when their intersection exists. Otherwise
// the reported per-frame reach adjustments remain. Two-bone IK handles foot goals.
// This retains source rolling/toe motion and flight timing rather than inventing
// flat stance intervals from an ankle-local midpoint. It does not remove sliding
// already present in the source or infer a physically balanced trajectory.
inline SurfaceMotionResult transfer_surface_motion(
    const anima::Character &source_character, const anima::SampledMotion &source,
    const std::vector<anima::FootLimb> &source_feet,
    const anima::Character &target_character, const anima::SampledMotion &baseline,
    const std::vector<anima::FootLimb> &target_feet, int root,
    const Eigen::Quaterniond &alignment = Eigen::Quaterniond::Identity(),
    double ground = 0, double tolerance = 1e-4) {
  using namespace anima;
  using namespace surface_motion_detail;
  validate(source_character); validate(target_character); validate(source); validate(baseline);
  ground_support_detail::check_feet(*source.skeleton, source_feet);
  ground_support_detail::check_feet(*baseline.skeleton, target_feet);
  if (!compatible(*source_character.skeleton, *source.skeleton) ||
      !compatible(*target_character.skeleton, *baseline.skeleton) ||
      source_feet.size() != target_feet.size() || source.frames() != baseline.frames() ||
      source.start != baseline.start || source.interval != baseline.interval ||
      root < 0 || root >= int(baseline.skeleton->size()) ||
      baseline.skeleton->joints()[root].parent >= 0 || !std::isfinite(ground) ||
      !std::isfinite(tolerance) || tolerance <= 0 || !alignment.coeffs().allFinite() ||
      std::abs(alignment.squaredNorm()-1) > 1e-6 ||
      (alignment*Eigen::Vector3d::UnitY()-Eigen::Vector3d::UnitY()).norm() > 1e-6)
    throw std::invalid_argument("Surface motion needs aligned Y-up rigs and matching timelines");
  for (const auto &joint : baseline.skeleton->joints())
    if (joint.parent < 0 && &joint != &baseline.skeleton->joints()[root])
      throw std::invalid_argument("Surface motion needs one target root");
  for (const auto &local : baseline.local)
    if (!local.scale.isApprox(Eigen::Vector3d::Ones(), 1e-6))
      throw std::invalid_argument("Surface motion needs unit target scales");
  const auto sv = foot_vertices(source_character, source_feet);
  const auto tv = foot_vertices(target_character, target_feet);
  const auto sr = joint_positions(rest_pose(source.skeleton));
  const auto tr = joint_positions(rest_pose(baseline.skeleton));
  std::vector<double> scales(source_feet.size());
  for (std::size_t k = 0; k < scales.size(); ++k) {
    auto length = [](const auto &p, const auto &c) {
      return (p[c[1]]-p[c[0]]).norm()+(p[c[2]]-p[c[1]]).norm();
    };
    const double a=length(sr, source_feet[k].chain), b=length(tr, target_feet[k].chain);
    if (a < 1e-6 || b < 1e-6)
      throw std::invalid_argument("Surface motion needs nonzero leg lengths");
    scales[k]=b/a;
  }
  SurfaceMotionResult result;
  result.motion=baseline;
  std::vector<Eigen::Vector3d> bend_axes(scales.size(),Eigen::Vector3d::Zero());
  std::vector<double> bend_quality(scales.size(),0);
  // Infer the knee plane in the thigh's local rotation frame from the strongest
  // observed bend. Transporting this axis avoids a pole crossing a straight leg.
  for (std::size_t f=0; f<source.frames(); ++f) {
    const auto pose=sample(source,source.start+f*source.interval);
    const auto positions=joint_positions(pose);
    const auto rotations=forward_rotations(pose);
    for (std::size_t k=0; k<scales.size(); ++k) {
      const auto &c=source_feet[k].chain;
      const Eigen::Vector3d a=positions[c[2]]-positions[c[0]], b=positions[c[1]]-positions[c[0]];
      const Eigen::Vector3d normal=a.cross(b);
      const double quality=normal.norm()/std::max(1e-12,a.norm()*b.norm());
      if (quality>bend_quality[k]) {
        bend_quality[k]=quality;
        bend_axes[k]=rotations[c[0]].conjugate()*normal.normalized();
      }
    }
  }
  for (double quality:bend_quality)
    if (quality<1e-6)
      throw std::invalid_argument("Source support needs an observable knee bend to infer its plane");
  std::vector<std::vector<Eigen::Vector3d>> frame_goals, frame_normals;
  for (std::size_t f=0; f<baseline.frames(); ++f) {
    const double time=source.start+f*source.interval;
    const auto sp=sample(source,time), original=sample(baseline,time);
    const auto sx=joint_positions(sp), tx=joint_positions(original);
    const auto rotations=forward_rotations(original);
    const auto source_rotations=forward_rotations(sp);
    auto pose=original;
    SurfaceMotionFrame report;
    report.source_clearance=heights(source_character,sp,sv);
    std::vector<Eigen::Vector3d> goals(scales.size()), normals(scales.size());
    for (std::size_t k=0; k<scales.size(); ++k) {
      const auto &s=source_feet[k].chain, &t=target_feet[k].chain;
      goals[k]=tx[t[0]]+scales[k]*(alignment*(sx[s[2]]-sx[s[0]]));
      normals[k]=alignment*source_rotations[s[0]]*bend_axes[k];
      report.source_clearance[k]-=ground;
      report.requested_clearance.push_back(scales[k]*std::max(0.,report.source_clearance[k]));
    }
    auto solve = [&] {
      // Keep the chosen body height inside the vertical intersection of both
      // legs' reach spheres. Averaging sole offsets alone can overextend a leg.
      const auto current=joint_positions(pose);
      double lower=-std::numeric_limits<double>::infinity();
      double upper=std::numeric_limits<double>::infinity();
      for (std::size_t k=0; k<scales.size(); ++k) {
        const auto &c=target_feet[k].chain;
        const double length=(current[c[1]]-current[c[0]]).norm()+
                            (current[c[2]]-current[c[1]]).norm();
        const auto delta=(goals[k]-current[c[0]]).eval();
        const double horizontal=delta.x()*delta.x()+delta.z()*delta.z();
        if (horizontal>length*length+tolerance*tolerance) {
          result.satisfied=false;
          continue;
        }
        const double reach=std::sqrt(std::max(0.,length*length-horizontal));
        lower=std::max(lower,delta.y()-reach);
        upper=std::min(upper,delta.y()+reach);
      }
      if (lower<=upper) {
        const double shift=std::clamp(0.,lower,upper);
        pose.local[root].translation.y()+=shift;
      } else result.satisfied=false;
      for (std::size_t k=0; k<scales.size(); ++k) {
        const auto &chain=target_feet[k].chain;
        IKOptions options; options.method=IKMethod::TwoBone;
        options.chain.assign(chain.begin(),chain.end());
        options.position_tolerance=std::min(tolerance,1e-6);
        const auto hip=joint_positions(pose)[chain[0]];
        Eigen::Vector3d bend=normals[k].cross(goals[k]-hip);
        if (bend.norm()<1e-8)
          throw std::invalid_argument("Transferred knee plane is parallel to the leg goal");
        options.pole_target=hip+bend.normalized();
        IKTarget target; target.joint=chain[2]; target.position=goals[k];
        target.orientation=rotations[chain[2]];
        pose=solve_ik(pose,std::vector<IKTarget>{target},options).pose;
      }
    };
    solve();
    for (int pass=0; pass<5; ++pass) {
      const auto low=heights(target_character,pose,tv);
      double shift=0, worst=0;
      for (std::size_t k=0; k<scales.size(); ++k) {
        const double delta=ground+report.requested_clearance[k]-low[k];
        goals[k].y()+=delta; shift+=delta; worst=std::max(worst,std::abs(delta));
      }
      if (worst<=tolerance) break;
      shift/=double(scales.size());
      pose.local[root].translation.y()+=shift;
      solve();
    }
    const auto low=heights(target_character,pose,tv);
    const auto positions=joint_positions(pose);
    for (std::size_t k=0; k<scales.size(); ++k) {
      const double error=low[k]-ground-report.requested_clearance[k];
      report.clearance_error.push_back(error);
      report.endpoint_error=std::max(report.endpoint_error,
                                    (positions[target_feet[k].chain[2]]-goals[k]).norm());
      result.satisfied &= std::abs(error)<=tolerance;
    }
    result.satisfied &= report.endpoint_error<=tolerance;
    report.root_shift_y=pose.local[root].translation.y()-original.local[root].translation.y();
    std::copy(pose.local.begin(),pose.local.end(),result.motion.frame(f).begin());
    result.frames.push_back(std::move(report));
    frame_goals.push_back(goals);
    frame_normals.push_back(normals);
  }
  // Use one feasible height offset for the cycle when possible. This preserves
  // the source-derived vertical root curve, rather than introducing a new bob
  // as the two feet exchange support. A lower/upper interval is retained per leg.
  double lower=-std::numeric_limits<double>::infinity();
  double upper=std::numeric_limits<double>::infinity();
  for (std::size_t f=0; f<baseline.frames(); ++f) {
    const auto positions=joint_positions(sample(baseline,baseline.start+f*baseline.interval));
    for (std::size_t k=0; k<scales.size(); ++k) {
      const auto &c=target_feet[k].chain;
      const double length=(positions[c[1]]-positions[c[0]]).norm()+
                          (positions[c[2]]-positions[c[1]]).norm();
      const Eigen::Vector3d delta=frame_goals[f][k]-positions[c[0]];
      const double horizontal=delta.x()*delta.x()+delta.z()*delta.z();
      const double reach=std::sqrt(std::max(0.,length*length-horizontal));
      lower=std::max(lower,delta.y()-reach);
      upper=std::min(upper,delta.y()+reach);
    }
  }
  if (lower<=upper) {
    const double shift=std::clamp(0.,lower,upper);
    for (std::size_t f=0; f<baseline.frames(); ++f) {
      const double time=baseline.start+f*baseline.interval;
      const auto original=sample(baseline,time);
      const auto rotations=forward_rotations(original);
      auto pose=original;
      pose.local[root].translation.y()+=shift;
      for (std::size_t k=0; k<scales.size(); ++k) {
        const auto &c=target_feet[k].chain;
        const auto hip=joint_positions(pose)[c[0]];
        Eigen::Vector3d bend=frame_normals[f][k].cross(frame_goals[f][k]-hip);
        if (bend.norm()<1e-8)
          throw std::invalid_argument("Transferred knee plane is parallel to the leg goal");
        IKOptions options; options.method=IKMethod::TwoBone;
        options.chain.assign(c.begin(),c.end()); options.position_tolerance=std::min(tolerance,1e-6);
        options.pole_target=hip+bend.normalized();
        IKTarget target; target.joint=c[2]; target.position=frame_goals[f][k];
        target.orientation=rotations[c[2]];
        pose=solve_ik(pose,std::vector<IKTarget>{target},options).pose;
      }
      const auto low=heights(target_character,pose,tv);
      const auto positions=joint_positions(pose);
      auto &report=result.frames[f];
      report.root_shift_y=shift; report.endpoint_error=0;
      for (std::size_t k=0; k<scales.size(); ++k) {
        report.clearance_error[k]=low[k]-ground-report.requested_clearance[k];
        report.endpoint_error=std::max(report.endpoint_error,
                                      (positions[target_feet[k].chain[2]]-frame_goals[f][k]).norm());
        result.satisfied &= std::abs(report.clearance_error[k])<=tolerance;
      }
      result.satisfied &= report.endpoint_error<=tolerance;
      std::copy(pose.local.begin(),pose.local.end(),result.motion.frame(f).begin());
    }
  }
  return result;
}
} // namespace examples
