// SPDX-License-Identifier: MPL-2.0
#include "procedural.h"
#include <anima/viewer.h>
#include <iostream>
using namespace anima;
int main(int argc, char **argv) {
  try {
    auto fixture = examples::locomotion("humanoid", .2, 2, 30);
    Viewer viewer;
    viewer.add_motion(fixture.motion, "Character");
    viewer.add_plane(5, 5);
    Transform placement;
    placement.translation = {.65, 0, .2};
    auto prop = viewer.add_object(examples::box({.35, .55, .35}), "Prop", placement);
    viewer.set_camera({{.2f, .8f, .2f}, .65f, .2f, 3.7f});
    viewer.set_time(.4);
    viewer.set_playing(false);
    viewer.select({ViewerSelectionKind::Object, 0, prop});
    // Custom commands use the same history as the native panel and mouse widgets.
    viewer.begin_edit("Place prop");
    auto transform = viewer.selection_transform();
    transform.translation.z() += .1;
    viewer.transform_selection(transform, ViewerTransformMode::Translate);
    viewer.commit_edit();
    ViewerOptions options;
    options.width = 1450;
    options.height = 900;
    options.title = "libanima | Viewport editing";
    if (argc == 3 && std::string(argv[1]) == "--capture") {
      options.visible = false;
      options.frame_limit = 3;
      options.capture = argv[2];
      options.throw_on_render_error = true;
    } else if (argc != 1 && !(argc == 2 && std::string(argv[1]) == "--view"))
      throw std::invalid_argument("Use --view or --capture output.png");
    viewer.launch(options);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
