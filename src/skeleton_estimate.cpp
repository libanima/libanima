// SPDX-License-Identifier: MPL-2.0
#include <algorithm>
#include <anima/skin_binding.h>
#include <limits>
#include <queue>
#include <set>
namespace anima {
template <class S>
SkeletonEstimateT<S>
estimate_skeleton(const Matrix<S> &vertices,
                  const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &triangles,
                  const SkeletonEstimateOptions &options) {
  if (vertices.cols() != 3 || !vertices.rows() ||
      vertices.rows() > std::numeric_limits<int>::max() || !vertices.allFinite() ||
      !options.bands || options.bands > 65536 || !options.max_joints ||
      (options.slice_axis &&
       (!options.slice_axis->allFinite() || options.slice_axis->norm() < 1e-10)))
    throw std::invalid_argument("Invalid skeleton estimation surface or slice options");
  const int n = int(vertices.rows());
  std::vector<std::set<int>> edges(n);
  for (Eigen::Index t = 0; t < triangles.rows(); ++t) {
    for (int i = 0; i < 3; ++i) {
      const int a = triangles(t, i), b = triangles(t, (i + 1) % 3);
      if (a < 0 || a >= n || b < 0 || b >= n)
        throw std::out_of_range("Invalid skeletal estimation triangle");
      if (a != b) {
        edges[a].insert(b);
        edges[b].insert(a);
      }
    }
  }
  std::set<int> seeds;
  for (int v : options.root_vertices)
    if (v < 0 || v >= n || !seeds.insert(v).second)
      throw std::invalid_argument("Invalid skeleton root seed");
  SkeletonEstimateT<S> result;
  result.vertex_joints.assign(n, -1);
  std::vector<JointT<S>> bones;
  std::vector<bool> seen(n, false);
  std::vector<double> field(n, std::numeric_limits<double>::infinity());
  std::vector<int> band(n, -1);
  const Eigen::Vector3d axis = options.slice_axis.value_or(Eigen::Vector3d::UnitY()).normalized();
  auto flood = [&](int source, auto visit) {
    std::vector<int> queue{source};
    for (std::size_t i = 0; i < queue.size(); ++i)
      for (int next : edges[queue[i]])
        if (visit(next))
          queue.push_back(next);
    return queue;
  };
  for (int start = 0; start < n; ++start) {
    if (seen[start])
      continue;
    seen[start] = true;
    auto component = flood(start, [&](int j) {
      if (seen[j])
        return false;
      seen[j] = true;
      return true;
    });
    std::sort(component.begin(), component.end());
    int root = -1;
    for (int j : component)
      if (seeds.count(j)) {
        if (root >= 0)
          throw std::invalid_argument("Choose one root seed per connected component");
        root = j;
      }
    if (root < 0)
      root = *std::min_element(component.begin(), component.end(), [&](int a, int b) {
        return vertices.row(a).template cast<double>().dot(axis) <
               vertices.row(b).template cast<double>().dot(axis);
      });
    if (options.slice_axis) {
      for (int j : component)
        field[j] = vertices.row(j).template cast<double>().dot(axis);
    } else {
      using QueueItem = std::pair<double, int>;
      std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> queue;
      field[root] = 0;
      queue.emplace(0., root);
      while (!queue.empty()) {
        auto [distance, from] = queue.top();
        queue.pop();
        if (distance != field[from])
          continue;
        for (int to : edges[from]) {
          const double d =
              distance +
              (vertices.row(from) - vertices.row(to)).template cast<double>().stableNorm();
          if (d < field[to]) {
            field[to] = d;
            queue.emplace(d, to);
          }
        }
      }
    }
    double low = field[root], high = field[root];
    for (int j : component) {
      low = std::min(low, field[j]);
      high = std::max(high, field[j]);
    }
    if (!std::isfinite(high - low))
      throw std::invalid_argument("Skeleton distance field exceeds numerical range");
    for (int j : component)
      band[j] = low == high ? 0
                            : std::min<int>(options.bands - 1,
                                            int((field[j] - low) / (high - low) * options.bands));
    const int base = int(bones.size());
    std::vector<Vec3<S>> centers;
    std::vector<std::vector<int>> regions;
    for (int j : component) {
      if (result.vertex_joints[j] >= 0)
        continue;
      if (bones.size() + regions.size() >= options.max_joints ||
          bones.size() + regions.size() >= std::size_t(std::numeric_limits<int>::max()))
        throw std::length_error("Estimated skeleton exceeds joint budget");
      const int region = base + int(regions.size());
      result.vertex_joints[j] = region;
      auto members = flood(j, [&](int k) {
        if (band[k] != band[j] || result.vertex_joints[k] >= 0)
          return false;
        result.vertex_joints[k] = region;
        return true;
      });
      Eigen::Vector3d center = Eigen::Vector3d::Zero();
      for (int v : members)
        center += vertices.row(v).template cast<double>().transpose() / double(members.size());
      centers.push_back(center.template cast<S>());
      regions.push_back(std::move(members));
    }
    const auto count = regions.size();
    std::vector<std::set<int>> adjacent(count);
    for (int j : component)
      for (int k : edges[j]) {
        const int a = result.vertex_joints[j] - base, b = result.vertex_joints[k] - base;
        if (a != b)
          adjacent[a].insert(b);
      }
    const int first = result.vertex_joints[root] - base;
    std::vector<int> parents(count, -2), queue{first};
    parents[first] = -1;
    for (std::size_t i = 0; i < queue.size(); ++i)
      for (int child : adjacent[queue[i]])
        if (parents[child] == -2) {
          parents[child] = queue[i];
          queue.push_back(child);
        }
    for (std::size_t i = 0; i < count; ++i) {
      JointT<S> joint;
      joint.name = "joint_" + std::to_string(base + i);
      joint.parent = parents[i] < 0 ? -1 : base + parents[i];
      joint.rest.translation = centers[i];
      if (parents[i] >= 0)
        joint.rest.translation -= centers[parents[i]];
      bones.push_back(std::move(joint));
    }
  }
  result.skeleton = std::make_shared<SkeletonT<S>>(std::move(bones));
  return result;
}
#define EST(S)                                                                                     \
  template SkeletonEstimateT<S> estimate_skeleton(                                                 \
      const Matrix<S> &, const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor> &,           \
      const SkeletonEstimateOptions &);
EST(float)
EST(double)
} // namespace anima
