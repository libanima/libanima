// SPDX-License-Identifier: MPL-2.0
// Private to the source-preserving FBX editor. Object IDs refer to the original file.
struct TakeFork {
  std::map<Id, Id> copy;
  std::set<Id> selected, animation;
  std::map<std::string, size_t> additions;

  explicit TakeFork(const ufbx_scene &scene, size_t take, const std::set<Id> *requested = nullptr) {
    std::set<Id> occupied, others, affected;
    for (auto e : scene.elements)
      if (e->dom_node && e->dom_node->values.count)
        occupied.insert(id(*e));
    std::map<Id, std::string> types;
    for (size_t k = 0; k < scene.anim_stacks.count; ++k) {
      auto &members = k == take ? selected : others;
      auto add = [&](const ufbx_element &e, const char *name) {
        const Id key = id(e);
        members.insert(key);
        animation.insert(key);
        types.emplace(key, name);
      };
      const auto *stack = scene.anim_stacks[k];
      add(stack->element, "AnimationStack");
      for (auto layer : stack->layers) {
        add(layer->element, "AnimationLayer");
        for (auto v : layer->anim_values) {
          add(v->element, "AnimationCurveNode");
          for (auto curve : v->curves) {
            if (!curve)
              continue;
            add(curve->element, "AnimationCurve");
            if (k == take && requested && requested->count(id(curve->element))) {
              affected.insert(id(curve->element));
              affected.insert(id(v->element));
              affected.insert(id(layer->element));
            }
          }
        }
      }
    }
    Id fresh = 1;
    for (Id old : selected)
      if (others.count(old) && (!requested || affected.count(old))) {
        while (occupied.count(fresh)) {
          need(fresh < std::numeric_limits<Id>::max(), "no unused object ID");
          ++fresh;
        }
        copy.emplace(old, fresh);
        occupied.insert(fresh);
        ++additions[types.at(old)];
        ++additions["Definitions"];
      }
  }
  using Link = std::pair<Id, Id>;
  std::vector<Link> links(Id src, Id dst) const {
    const auto a = copy.find(src), b = copy.find(dst);
    const Link original{src, dst};
    const Link forked{a == copy.end() ? src : a->second, b == copy.end() ? dst : b->second};
    if (original == forked)
      return {original};
    // A selected curve or layer must feed its own owner. A model/property may
    // legitimately be driven by different curve nodes on different takes.
    if (animation.count(dst) && !selected.count(dst))
      return {original};
    if (animation.count(src) && !selected.count(src))
      return {original};
    if (animation.count(dst) && b == copy.end())
      return {forked};
    return {original, forked};
  }
};
bool forkable(std::string_view name) {
  return name == "AnimationLayer" || name == "AnimationCurveNode" || name == "AnimationCurve";
}
Bytes fork_ascii(const Bytes &input, const TakeFork &fork, size_t budget) {
  Lexer lex{{reinterpret_cast<const char *>(input.data()), input.size()}};
  struct Patch {
    size_t a, b;
    std::string value;
  };
  std::vector<Patch> patches;
  auto patch = [&](size_t a, size_t b, std::string v) { patches.push_back({a, b, std::move(v)}); };
  struct Region {
    std::string section;
  };
  std::vector<Region> stack{{""}};
  std::string next_region;
  for (Token tok = lex.next(); tok.a != tok.b; tok = lex.next()) {
    const auto name = lex.val(tok);
    if (name == "{") {
      need(stack.size() < 256, "too many nested records");
      stack.push_back({next_region});
      next_region.clear();
      continue;
    }
    if (name == "}") {
      need(stack.size() > 1, "unexpected closing brace");
      stack.pop_back();
      continue;
    }
    Lexer look = lex;
    if (look.val(look.next()) != ":")
      continue;
    if (stack.size() == 1 &&
        (name == "Objects" || name == "Definitions" || name == "Connections")) {
      next_region = std::string(name);
      continue;
    }
    if (stack.back().section == "Definitions" && name == "ObjectType") {
      auto type = look.val(look.next());
      if (type.size() >= 2)
        next_region = std::string(type.substr(1, type.size() - 2));
      continue;
    }
    if (name == "Count") {
      auto inc = fork.additions.find(stack.back().section);
      if (inc != fork.additions.end()) {
        auto v = look.next();
        patch(v.a, v.b, std::to_string(integer(look.val(v)) + Id(inc->second)));
      }
    }
    if (stack.back().section == "Objects" && forkable(name)) {
      auto token = look.next();
      auto it = fork.copy.find(integer(look.val(token)));
      if (it == fork.copy.end())
        continue;
      Token close = token, next = look.next();
      while (look.val(next) == ",") {
        close = look.next();
        need(close.b > close.a, "missing animation object property");
        next = look.next();
      }
      if (look.val(next) == "{") {
        unsigned depth = 1;
        while (depth) {
          close = look.next();
          need(close.a != close.b, "unterminated animation object");
          if (look.val(close) == "{")
            ++depth;
          else if (look.val(close) == "}")
            --depth;
        }
      }
      look.pos = close.b;
      std::string clone = "\n\t" + std::string(lex.s.substr(tok.a, token.a - tok.a)) +
                          std::to_string(it->second) +
                          std::string(lex.s.substr(token.b, close.b - token.b));
      patch(close.b, close.b, std::move(clone));
      lex = look;
    }
    if (stack.back().section == "Connections" && name == "C") {
      (void)look.next();
      need(look.val(look.next()) == ",", "missing connection source");
      auto a = look.next();
      need(look.val(look.next()) == ",", "missing connection destination");
      auto b = look.next();
      const TakeFork::Link orig{integer(look.val(a)), integer(look.val(b))};
      auto pairs = fork.links(orig.first, orig.second);
      if (pairs.size() == 1 && orig == pairs[0])
        continue;
      auto end = lex.s.find_first_of("\r\n", b.b);
      if (end == lex.s.npos)
        end = lex.s.size();
      auto text = [&](const TakeFork::Link &p) {
        return std::string(lex.s.substr(tok.a, a.a - tok.a)) + std::to_string(p.first) +
               std::string(lex.s.substr(a.b, b.a - a.b)) + std::to_string(p.second) +
               std::string(lex.s.substr(b.b, end - b.b));
      };
      if (pairs.size() == 1)
        patch(tok.a, end, text(pairs[0]));
      else
        patch(end, end, "\n\t" + text(pairs.back()));
      lex.pos = end;
    }
  }
  Bytes out;
  size_t pos = 0;
  for (const auto &p : patches) {
    need(p.a >= pos && p.a - pos <= budget - out.size() &&
             p.value.size() <= budget - out.size() - (p.a - pos),
         "object fork exceeds budget");
    out.insert(out.end(), input.begin() + pos, input.begin() + p.a);
    out.insert(out.end(), p.value.begin(), p.value.end());
    pos = p.b;
  }
  need(input.size() - pos <= budget - out.size(), "object fork exceeds budget");
  out.insert(out.end(), input.begin() + pos, input.end());
  return out;
}
struct BinaryFork {
  Binary raw;
  const TakeFork &fork;
  std::string_view string_at(size_t p, size_t limit) const {
    need(p < limit && raw.source[p] == 'S', "invalid FBX string");
    need(limit - p >= 5, "truncated string");
    auto n = number(raw.source, p + 1, 4);
    need(n <= limit - p - 5, "invalid string size");
    return {reinterpret_cast<const char *>(raw.source.data() + p + 5), size_t(n)};
  }
  void emit(size_t &p, size_t limit, std::string_view parent, unsigned depth) {
    need(depth < 256, "too many nested records");
    const size_t start = p, head = 3 * raw.word + 1;
    size_t end = number(raw.source, p, raw.word);
    if (!end) {
      need(head <= limit - p, "truncated terminator");
      raw.copy(p, p + head);
      p += head;
      return;
    }
    auto count = number(raw.source, p + raw.word, raw.word),
         bytes = number(raw.source, p + 2 * raw.word, raw.word);
    size_t n = number(raw.source, p + 3 * raw.word, 1);
    p += head;
    need(p <= end && end <= limit && n <= end - p && bytes <= end - p - n, "invalid record size");
    std::string_view name(reinterpret_cast<const char *>(raw.source.data() + p), n);
    const size_t first = p + n, after = first + bytes;
    std::string_view region = name;
    if (parent == "Definitions" && name == "ObjectType")
      region = string_at(first, after);
    struct Change {
      size_t pos;
      Id value;
      int width;
    };
    std::vector<std::vector<Change>> variants(1);
    auto id_at = [&](size_t x) {
      need(x < after && after - x >= 9 && raw.source[x] == 'L', "invalid object identity");
      return Id(number(raw.source, x + 1, 8));
    };
    if (parent == "Objects" && forkable(name)) {
      if (auto it = fork.copy.find(id_at(first)); it != fork.copy.end())
        variants.push_back({{first + 1, it->second, 8}});
    } else if (parent == "Connections" && name == "C" && count >= 3) {
      auto a = raw.field(first, after), b = raw.field(a, after);
      const auto src = id_at(a), dst = id_at(b);
      variants.clear();
      for (auto [s, d] : fork.links(src, dst))
        variants.push_back({{a + 1, s, 8}, {b + 1, d, 8}});
    } else if (name == "Count") {
      if (auto it = fork.additions.find(std::string(parent)); it != fork.additions.end()) {
        need(after - first == 5 && raw.source[first] == 'I', "invalid definition count");
        variants[0].push_back({first + 1, Id(number(raw.source, first + 1, 4) + it->second), 4});
      }
    }
    for (const auto &v : variants) {
      const auto output = raw.out.size();
      raw.copy(start, after);
      for (const auto &change : v)
        put(raw.out, output + change.pos - start, change.value, change.width);
      p = after;
      while (p < end)
        emit(p, end, region, depth + 1);
      put(raw.out, output, raw.out.size(), raw.word);
    }
    p = end;
  }
  Bytes run() {
    size_t p = 27;
    raw.copy(0, p);
    while (number(raw.source, p, raw.word))
      emit(p, raw.source.size(), {}, 0);
    raw.footer(p);
    return std::move(raw.out);
  }
};
Bytes fork_take(const Bytes &input, const ufbx_scene &scene, const TakeFork &fork, size_t budget) {
  if (scene.metadata.ascii)
    return fork_ascii(input, fork, budget);
  Changes unused{{}, {}, {}, budget};
  BinaryFork f{{input, unused, scene.metadata.version >= 7500 ? 8 : 4, {}}, fork};
  return f.run();
}
