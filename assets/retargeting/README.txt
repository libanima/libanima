Named retargeting setups

These JSON files are example configurations consumed by
examples/retarget_setup_file.h. They contain names and settings, not character
geometry or motion. They are separate from the core's RetargetProfile JSON
format. The helper resolves names against assets already loaded by the caller,
creates a profile, and returns mapping and calibration diagnostics.

Available pairings

humanoid-hands-to-cesium.json
  Source: assets/humanoid-hands.bvh, metres and Y up.
  Target: assets/khronos/CesiumMan.glb.
  Seventeen named body joints are mapped. Cesium's toe joints are explicitly
  excluded because the source BVH represents toe offsets as End Sites with
  importer-generated names. Fingers have no counterparts on the Cesium rig.

cesium-to-rocketbox.json
  Source: CesiumMan.glb, clip 0, retaining its original start time.
  Target: Rocketbox Male_Adult_01 or Female_Adult_02 FBX.
  Nineteen body and toe correspondences connect distinct rig conventions.
  Rocketbox's face, fingers, and unmatched helper joints retain local reference
  transforms. The male and female models have the same hierarchy topology and
  different proportions; they are geometry variants of one rig family.

rocketbox-to-cesium.json
  Source: Rocketbox Locomotion/m_walk_neutral.max.fbx.
  Target: CesiumMan.glb. Nineteen body and toe correspondences are supplied.
  The source includes a scaled helper root and reflected terminal helpers.
  Load it directly; target preparation is not a source-animation conversion.

These setups map joints between rigs. After transferring a motion, check foot
contact, joint bends, and mesh clearance on the target character. Use the
returned reports to investigate discrepancies.

Loading and asset notices

Import units, axes, clip selection, and texture directories are caller settings.
Do not add a second Z-up conversion to CesiumMan: its GLB hierarchy already
contains the required transforms. FBX loading converts the file's declared
units and axes to right-handed Y-up metres. For Rocketbox textures, supply the
model's Textures directory through AssetLoadOptions::fbx.texture_directory;
strict_textures requests failure if an expected image cannot be loaded.

The original procedural BVH is covered by the project license (see ../README.txt).
CesiumMan credits and source links are in ../khronos/ATTRIBUTION.txt.
Obtain Rocketbox FBX models and textures from Microsoft's repository:
https://github.com/microsoft/Microsoft-Rocketbox
Retain its Microsoft MIT copyright/license notice with reused assets.

Schema and behavior

Required fields:
  format: "libanima.retarget-setup"
  version: 1 (integer)
  source_root, target_root: unique exact joint names

Optional fields:
  source_roles, target_roles: arrays of {"joint": name, "role": role}.
    An empty role string suppresses that joint's semantic alias. Repeated joints
    are errors; repeated roles remain ambiguous and are reported by the mapper.
  pairs: array of {"source": name, "target": name}. Explicit pairs take priority
    over suggestions. Source null explicitly excludes a target. A source cannot
    be assigned twice, and a target cannot appear in two pairs.
  root_scale: finite positive root-displacement multiplier, default 1.
  root_scale_chains: nonempty array of {"source_root": name, "source_tip": name,
    "target_root": name, "target_tip": name}. Ancestor paths expand through
    make_rotation_chain(); chain_scale() supplies the median target/source rest
    arc-length ratio. Do not combine this field with root_scale.
  world_alignment: unit quaternion [w,x,y,z], default identity.
  scale_mode: "relative_local" (default) or "target_rest". The former multiplies
    target reference scale by the mapped source sample/reference scale ratio on
    corresponding local axes. The latter retains target reference scales.
  source_reference_root: "rest" (default) uses the calibrated reference origin.
    "first_frame" places the selected source reference motion root at its first
    sampled world position, after calibration. Only its top-level ancestor's
    translation changes; nonroot offsets and scale channels remain unchanged.
  calibration_joints: unique mapped target joint names. Omitted or empty selects
    every mapped joint, following calibrate_reference(). This changes a separate
    source reference pose; source samples and skin bindings are retained.
  rotation_chains: array of {"source_root": name, "source_tip": name,
    "target_root": name, "target_tip": name, "mode": "full" or "twist"}.
    These paths are created after reference calibration. Core chain constraints,
    including disjoint target paths and straight reference chains for twist,
    still apply.

Unknown fields, unsupported versions, missing/ambiguous names, wrong JSON types,
and duplicate pairs are rejected. Mapping suggestions may leave other joints
unmapped; inspect suggestions and calibration rather than assuming anatomical
meaning from a name. Explicit pairs are never silently replaced by suggestions.

Canonical roles in these files are pelvis, spine, chest, neck, and head, plus
left/right upper_arm, forearm, hand, thigh, shin, foot, and toe, separated by a
dot (for example, left.upper_arm). These role declarations also provide named
limbs for diagnostics without inferring anatomy from unrelated naming schemes.

C++ use (link anima::io):
  #include "retarget_setup_file.h"
  auto setup = examples::load_retarget_setup(path, source_motion, target.skeleton);
  auto result = anima::retarget(source_motion, setup.profile);

The returned examples::RetargetSetupFile exposes profile, suggestions, and
calibration. decode_retarget_setup(document, source_motion, target.skeleton)
accepts a Json value directly for tests or application-supplied configuration.
