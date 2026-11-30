The two sample motions were generated for libanima. Both use metres and a
right-handed coordinate system with Y up and Z forward.

reach.bvh is a two-second reaching motion sampled at 60 Hz (121 poses including
both endpoints). The feet stay planted while the arm and wrist move. Use it to
compare the original and smoothed motion.

humanoid-hands.bvh is a three-second walk sampled at 60 Hz (181 poses including
both endpoints). The fingers open and partially curl as the character walks.
libanima imports 62 joints including end sites. Each of the ten digits has three
articulated joints and a tip. To regenerate the BVH, run
  anima_procedural humanoid-hands --export assets/humanoid-hands.bvh
The BVH stores the skeletal motion. The stance events are available from the C++
generator. The humanoid-hands sample is provided under MPL-2.0.
