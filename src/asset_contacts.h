// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <anima/character.h>
#include <anima/io.h>

namespace anima::detail {
/// Keep the selected character take usable independently of its sampled motion view.
template <class S>
void write_take_contacts(CharacterT<S> &character, std::size_t take,
                         const std::optional<ContactTrackT<S>> &contacts) {
  if (!contacts) {
    character.clip_contact_annotations.erase(take);
    return;
  }
  if (!character.skeleton || !contacts->skeleton ||
      !compatible(*character.skeleton, *contacts->skeleton))
    throw std::invalid_argument("Character and contact rigs differ");
  character.clip_contact_annotations[take] = encode(*contacts).dump();
}
} // namespace anima::detail
