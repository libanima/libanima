// SPDX-License-Identifier: MPL-2.0
// Included in the private USD adapter. Preserve USD primvar topology, including indexed seams.
namespace far = OpenSubdiv::Far;
namespace sdc = OpenSubdiv::Sdc;

template <class T> struct SubdivisionValue {
  T value = T(0.f);
  void Clear() { value = T(0.f); }
  void AddWithWeight(const SubdivisionValue &v, float w) { value += v.value * w; }
};

template <class Array>
void refine_primvar(AttributeData<Array> &a, const far::TopologyRefiner &topology,
                    const std::vector<int> &coarse_indices, int channel) {
  if (a.values.empty() || a.interpolation == UsdGeomTokens->constant)
    return;
  using Value = SubdivisionValue<typename Array::value_type>;
  const auto &base = topology.GetLevel(0);
  const bool uniform = a.interpolation == UsdGeomTokens->uniform;
  const bool varying = a.interpolation == UsdGeomTokens->varying;
  const bool fvar = a.interpolation == UsdGeomTokens->faceVarying;
  require(uniform || varying || fvar || a.interpolation == UsdGeomTokens->vertex,
          "unknown refined primvar interpolation");
  const int count = uniform ? base.GetNumFaces()
                    : fvar  ? base.GetNumFVarValues(channel)
                            : base.GetNumVertices();
  std::vector<Value> values(count);
  if (fvar) {
    require(a.values.size() == coarse_indices.size(),
            "face-varying primvar does not cover coarse corners");
    for (size_t i = 0; i < a.values.size(); ++i)
      values.at(coarse_indices[i]).value = a.values[i];
  } else {
    require(a.values.size() == values.size(), "wrong number of coarse primvar values");
    for (int i = 0; i < count; ++i)
      values[i].value = a.values[i];
  }
  far::PrimvarRefiner refiner(topology);
  for (int l = 1; l <= topology.GetMaxLevel(); ++l) {
    const auto &level = topology.GetLevel(l);
    std::vector<Value> next(uniform ? level.GetNumFaces()
                            : fvar  ? level.GetNumFVarValues(channel)
                                    : level.GetNumVertices());
    if (uniform)
      refiner.InterpolateFaceUniform(l, values, next);
    else if (fvar)
      refiner.InterpolateFaceVarying(l, values, next, channel);
    else if (varying)
      refiner.InterpolateVarying(l, values, next);
    else
      refiner.Interpolate(l, values, next);
    values.swap(next);
  }
  const auto &level = topology.GetLevel(topology.GetMaxLevel());
  if (!uniform && !varying) {
    auto limit = values;
    if (fvar)
      refiner.LimitFaceVarying(values, limit, channel);
    else
      refiner.Limit(values, limit);
    values.swap(limit);
  }
  a.values.clear();
  if (fvar || uniform) {
    for (int f = 0; f < level.GetNumFaces(); ++f) {
      if (level.IsFaceHole(f))
        continue;
      if (uniform)
        a.values.push_back(values[f].value);
      else
        for (int i : level.GetFaceFVarValues(f, channel))
          a.values.push_back(values[i].value);
    }
  } else
    for (const auto &v : values)
      a.values.push_back(v.value);
}

void refine_usd_mesh(const UsdGeomMesh &mesh, UsdTimeCode time, const TfToken &scheme,
                     unsigned depth, Budget &budget, VtVec3fArray &points, VtIntArray &counts,
                     VtIntArray &indices, const VtIntArray &holes, std::vector<int> &assignment,
                     AttributeData<VtVec2fArray> &uv, AttributeData<VtVec3fArray> &color,
                     AttributeData<VtFloatArray> &opacity) {
  const auto i_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
  require(depth <= 10 && points.size() <= i_max && counts.size() <= i_max &&
              indices.size() <= i_max,
          "subdivision exceeds index or level budget");
  const bool loop = scheme == UsdGeomTokens->loop;
  require(loop || scheme == UsdGeomTokens->catmullClark || scheme == UsdGeomTokens->bilinear,
          "unknown subdivision scheme");
  auto corners = indices.size();
  size_t n = 0;
  for (auto count : counts) {
    require(count >= 3 && (!loop || count == 3) && size_t(count) <= corners - n,
            "invalid subdivision face");
    std::set<int> face;
    for (int j = 0; j < count; ++j) {
      const int v = indices[n++];
      require(v >= 0 && size_t(v) < points.size() && face.insert(v).second,
              "invalid subdivision vertex");
    }
  }
  require(n == corners, "excess subdivision indices");
  for (unsigned l = 0; l < depth; ++l) {
    require(corners <= i_max / 4 && corners <= (budget.options.max_vertices - budget.vertices) / 4,
            "subdivision exceeds snapshot vertex budget");
    corners *= 4;
    budget.add(corners, 4 + (uv.values.empty() ? 0 : 2) + (color.values.empty() ? 0 : 3) +
                            (opacity.values.empty() ? 0 : 1));
  }
  far::TopologyDescriptor d;
  d.numVertices = int(points.size());
  d.numFaces = int(counts.size());
  d.numVertsPerFace = counts.cdata();
  d.vertIndicesPerFace = indices.cdata();
  d.numHoles = int(holes.size());
  d.holeIndices = holes.cdata();
  VtIntArray lengths, crease_indices, corner_indices;
  VtFloatArray sharp, corners_sharp;
  mesh.GetCreaseLengthsAttr().Get(&lengths, time);
  mesh.GetCreaseIndicesAttr().Get(&crease_indices, time);
  mesh.GetCreaseSharpnessesAttr().Get(&sharp, time);
  mesh.GetCornerIndicesAttr().Get(&corner_indices, time);
  mesh.GetCornerSharpnessesAttr().Get(&corners_sharp, time);
  require(corner_indices.size() == corners_sharp.size(), "corner sharpness count mismatch");
  for (size_t i = 0; i < corner_indices.size(); ++i)
    require(corner_indices[i] >= 0 && size_t(corner_indices[i]) < points.size() &&
                std::isfinite(corners_sharp[i]) && corners_sharp[i] >= 0,
            "invalid sharp corner");
  d.numCorners = int(corner_indices.size());
  d.cornerVertexIndices = corner_indices.cdata();
  d.cornerWeights = corners_sharp.cdata();
  std::vector<int> edges;
  std::vector<float> weights;
  size_t start = 0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    const int length = lengths[i];
    require(length >= 2 && size_t(length) <= crease_indices.size() - start,
            "invalid crease length");
    for (int j = 1; j < length; ++j) {
      int a = crease_indices[start + j - 1], b = crease_indices[start + j];
      const size_t k = sharp.size() == lengths.size() ? i : weights.size();
      require(a >= 0 && b >= 0 && a != b && size_t(a) < points.size() &&
                  size_t(b) < points.size() && k < sharp.size() && std::isfinite(sharp[k]) &&
                  sharp[k] >= 0,
              "invalid crease");
      edges.push_back(a);
      edges.push_back(b);
      weights.push_back(sharp[k]);
    }
    start += length;
  }
  require(start == crease_indices.size() &&
              (sharp.size() == lengths.size() || sharp.size() == weights.size()),
          "crease data size mismatch");
  d.numCreases = int(weights.size());
  d.creaseVertexIndexPairs = edges.data();
  d.creaseWeights = weights.data();
  sdc::Options options;
  TfToken boundary, linear, triangle;
  mesh.GetInterpolateBoundaryAttr().Get(&boundary, time);
  mesh.GetFaceVaryingLinearInterpolationAttr().Get(&linear, time);
  mesh.GetTriangleSubdivisionRuleAttr().Get(&triangle, time);
  const std::map<std::string, sdc::Options::VtxBoundaryInterpolation> boundary_modes = {
      {"edgeAndCorner", sdc::Options::VTX_BOUNDARY_EDGE_AND_CORNER},
      {"edgeOnly", sdc::Options::VTX_BOUNDARY_EDGE_ONLY},
      {"none", sdc::Options::VTX_BOUNDARY_NONE}};
  const std::map<std::string, sdc::Options::FVarLinearInterpolation> seams = {
      {"none", sdc::Options::FVAR_LINEAR_NONE},
      {"cornersOnly", sdc::Options::FVAR_LINEAR_CORNERS_ONLY},
      {"cornersPlus1", sdc::Options::FVAR_LINEAR_CORNERS_PLUS1},
      {"cornersPlus2", sdc::Options::FVAR_LINEAR_CORNERS_PLUS2},
      {"boundaries", sdc::Options::FVAR_LINEAR_BOUNDARIES},
      {"all", sdc::Options::FVAR_LINEAR_ALL}};
  require(boundary_modes.count(boundary.GetString()) && seams.count(linear.GetString()),
          "invalid subdivision boundary mode");
  options.SetVtxBoundaryInterpolation(boundary_modes.at(boundary.GetString()));
  options.SetFVarLinearInterpolation(seams.at(linear.GetString()));
  require(triangle == UsdGeomTokens->smooth || triangle == UsdGeomTokens->catmullClark,
          "invalid triangle subdivision rule");
  options.SetTriangleSubdivision(triangle == UsdGeomTokens->smooth ? sdc::Options::TRI_SUB_SMOOTH
                                                                   : sdc::Options::TRI_SUB_CATMARK);
  std::array<std::vector<int>, 3> ids;
  std::vector<far::TopologyDescriptor::FVarChannel> channels;
  auto channel = [&](const auto &a, const char *name, size_t i) {
    if (a.values.empty() || a.interpolation != UsdGeomTokens->faceVarying)
      return -1;
    require(a.values.size() == indices.size(), "invalid face-varying data");
    auto pv = UsdGeomPrimvarsAPI(mesh.GetPrim()).FindPrimvarWithInheritance(TfToken(name));
    VtIntArray index;
    if (pv.IsIndexed())
      require(pv.GetIndices(&index, time) && index.size() == indices.size(),
              "invalid face-varying indices");
    // Compact the authored index space while preserving seams, even for equal values.
    std::map<int, int> remap;
    for (size_t c = 0; c < indices.size(); ++c) {
      auto key = index.empty() ? int(c) : index[c];
      require(key >= 0, "negative face-varying index");
      ids[i].push_back(remap.emplace(key, int(remap.size())).first->second);
    }
    far::TopologyDescriptor::FVarChannel ch;
    ch.numValues = int(remap.size());
    ch.valueIndices = ids[i].data();
    channels.push_back(ch);
    return int(channels.size()) - 1;
  };
  const int u = channel(uv, "st", 0), c = channel(color, "displayColor", 1),
            a = channel(opacity, "displayOpacity", 2);
  d.numFVarChannels = int(channels.size());
  d.fvarChannels = channels.data();
  using Factory = far::TopologyRefinerFactory<far::TopologyDescriptor>;
  Factory::Options setup(loop                                ? sdc::SCHEME_LOOP
                         : scheme == UsdGeomTokens->bilinear ? sdc::SCHEME_BILINEAR
                                                             : sdc::SCHEME_CATMARK,
                         options);
  setup.validateFullTopology = true;
  std::unique_ptr<far::TopologyRefiner> topology(Factory::Create(d, setup));
  require(bool(topology), "invalid subdivision topology");
  far::TopologyRefiner::UniformOptions refine(depth);
  refine.fullTopologyInLastLevel = true;
  topology->RefineUniform(refine);
  AttributeData<VtVec3fArray> geometry{std::move(points), UsdGeomTokens->vertex};
  refine_primvar(geometry, *topology, {}, -1);
  points = std::move(geometry.values);
  refine_primvar(uv, *topology, ids[0], u);
  refine_primvar(color, *topology, ids[1], c);
  refine_primvar(opacity, *topology, ids[2], a);
  const auto &level = topology->GetLevel(int(depth));
  auto base_assignment = std::move(assignment);
  assignment.clear();
  counts.clear();
  indices.clear();
  for (int f = 0; f < level.GetNumFaces(); ++f) {
    if (level.IsFaceHole(f))
      continue;
    auto verts = level.GetFaceVertices(f);
    counts.push_back(verts.size());
    for (int v : verts)
      indices.push_back(v);
    int parent = f;
    for (int l = int(depth); l > 0; --l)
      parent = topology->GetLevel(l).GetFaceParentFace(parent);
    assignment.push_back(base_assignment.at(parent));
  }
}
