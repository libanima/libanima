# Method extension starter

Build against an installed libanima package. This directory can live outside the
library checkout. It needs no assets and opens no window unless `--view` is given.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libanima-install
cmake --build build
ctest --test-dir build --output-on-failure
./build/method_starter
```

For the comparison window, install the viewer target, configure with
`-DEXTENSION_WITH_VIEWER=ON`, rebuild, and run `./build/method_starter --view`.

`Settings` and its parameter schema expose one validated value. `make_method()`
retains the existing DLS implementation with a different damping setting. Replace
its callable with your algorithm and give it its own descriptor, truthful
capabilities, reference, and adaptation description. The adapter independently
recomputes IK residuals and rejects unsupported requirements before dispatch.

The program exercises the library's reachable and unreachable reference cases,
checks an analytic reach bound, repeats identical requests, and checks capability
rejection. Add cases for the claims and assumptions of your own method. These
small fixtures do not establish performance or perceptual quality. A stateful
controller also needs reset/replay checks; the stateless IK example owns no
controller state.

The optional viewer shows the initial and resulting pose in gray and blue. The
same typed result remains accessible to your application without the viewer.
