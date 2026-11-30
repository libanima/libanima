// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once
#include <anima/anima.h>
namespace deformation_test {
template <class S> struct Fixture {
  std::shared_ptr<const anima::SkeletonT<S>> skeleton;
  anima::SkinnedMeshT<S> mesh;
  anima::PoseT<S> pose;
  Fixture(int joints = 2) {
    std::vector<anima::JointT<S>> js(static_cast<std::size_t>(joints));
    for (int j = 0; j < joints; ++j)
      js[j].name = "joint" + std::to_string(j);
    skeleton = std::make_shared<const anima::SkeletonT<S>>(js);
    pose = anima::rest_pose(skeleton);
    mesh.mesh_node = 0;
    mesh.positions.resize(3, 3);
    mesh.positions << 1, 0, 0, 1, 1, 0, 1, 0, 1;
    mesh.normals.resize(3, 3);
    mesh.normals.rowwise() = anima::Vec3<S>::UnitX().transpose();
    mesh.tangents.resize(3, 4);
    mesh.tangents.rowwise() = Eigen::Matrix<S, 1, 4>(0, 1, 0, -1);
    mesh.triangles.resize(1, 3);
    mesh.triangles << 0, 1, 2;
    mesh.weights =
        Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>::Constant(3, joints, S(1) / S(joints));
    for (int j = 0; j < joints; ++j) {
      mesh.joint_nodes.push_back(j);
      mesh.inverse_bind.push_back(anima::Mat4<S>::Identity());
    }
  }
};
} // namespace deformation_test
