// SPDX-License-Identifier: MPL-2.0
#ifndef ANIMA_MOTION_PLUGIN_ABI_H
#define ANIMA_MOTION_PLUGIN_ABI_H
#include <stdint.h>

#if defined(_WIN32)
#define ANIMA_PLUGIN_EXPORT __declspec(dllexport)
#define ANIMA_PLUGIN_CALL __cdecl
#else
#define ANIMA_PLUGIN_EXPORT __attribute__((visibility("default")))
#define ANIMA_PLUGIN_CALL
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Native ABI v1, for a common OS, architecture and C calling convention.
   The host owns every buffer. Only transforms and morph weights are writable.
   A module must not retain any pointer after process returns or throw across this ABI. */
typedef struct AnimaTransformV1 {
  double translation[3], rotation_xyzw[4], scale[3];
} AnimaTransformV1;
typedef struct AnimaEventV1 {
  const char *name;
  double begin, end;
  uint64_t name_bytes;
} AnimaEventV1;
typedef struct AnimaMorphsV1 {
  int32_t joint;
  uint32_t reserved;
  uint64_t targets;
  double *weights; /* Frame-major [frames][targets]. */
} AnimaMorphsV1;
typedef struct AnimaMotionV1 {
  uint32_t struct_bytes, reserved;
  uint64_t frames, joints;
  double start, interval; /* Absolute seconds, last time = start + (frames-1)*interval. */
  const char *const *joint_names;
  const uint64_t *joint_name_bytes;
  const int32_t *parents; /* -1 is a root. Joints need not be in traversal order. */
  const AnimaTransformV1 *rest;
  AnimaTransformV1 *local; /* Frame-major local TRS in metres, unit quaternion, diagonal scale. */
  uint64_t events_count, morph_tracks_count;
  const AnimaEventV1 *events;
  const AnimaMorphsV1 *morph_tracks;
} AnimaMotionV1;
typedef struct AnimaMotionPluginV1 {
  uint32_t abi_version, struct_bytes; /* v1 is 1. */
  const char *name;                   /* Persistent, nonempty UTF-8. */
  /* Zero means success. Write a message into the bounded error buffer on failure.
     The parameter string is host-supplied UTF-8. C++ workflow callers pass JSON.
     Concurrent calls may use separate motion buffers. */
  int32_t(ANIMA_PLUGIN_CALL *process)(const AnimaMotionV1 *motion, const char *parameters,
                                      char *error, uint64_t error_capacity);
} AnimaMotionPluginV1;
typedef const AnimaMotionPluginV1 *(ANIMA_PLUGIN_CALL *AnimaQueryMotionPluginV1)(void);
/* Define the native entry point as ANIMA_PLUGIN_ENTRY { return &descriptor; }. */
#ifdef __cplusplus
}
#define ANIMA_PLUGIN_LINKAGE extern "C"
#else
#define ANIMA_PLUGIN_LINKAGE
#endif
#define ANIMA_PLUGIN_ENTRY                                                                         \
  ANIMA_PLUGIN_LINKAGE ANIMA_PLUGIN_EXPORT const AnimaMotionPluginV1 *ANIMA_PLUGIN_CALL            \
  anima_get_motion_plugin_v1(void)
#endif
