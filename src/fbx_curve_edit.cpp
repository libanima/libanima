// SPDX-License-Identifier: MPL-2.0
#include "file_edit.h"
#include "staged_output.h"
#include <algorithm>
#include <anima/fbx.h>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string_view>
#include <ufbx.h>
namespace anima {
namespace {
using Bytes = std::vector<unsigned char>;
using Id = std::int64_t;
using Scene = std::unique_ptr<ufbx_scene, decltype(&ufbx_free_scene)>;
void need(bool ok, const char *why) {
  if (!ok)
    throw std::invalid_argument(std::string("FBX curve edit: ") + why);
}
Bytes read(const std::filesystem::path &p, size_t budget) {
  auto n = std::filesystem::file_size(p);
  need(n <= budget && n <= std::size_t(std::numeric_limits<std::streamsize>::max()),
       "file exceeds budget");
  Bytes b(n);
  std::ifstream f(p, std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  if (n)
    f.read(reinterpret_cast<char *>(b.data()), n);
  return b;
}
Scene decode(const Bytes &b, size_t budget) {
  ufbx_load_opts o{};
  o.retain_dom = true;
  o.load_external_files = false;
  o.temp_allocator.memory_limit = o.result_allocator.memory_limit =
      std::max<size_t>(16 * 1024 * 1024, budget);
  ufbx_error e{};
  Scene scene(ufbx_load_memory(b.data(), b.size(), &o, &e), ufbx_free_scene);
  need(bool(scene) && scene->metadata.file_format == UFBX_FILE_FORMAT_FBX &&
           scene->metadata.version >= 7000,
       "expected an FBX 7.x scene");
  return scene;
}
Id id(const ufbx_element &e) {
  need(e.dom_node && e.dom_node->values.count, "missing source object identity");
  return e.dom_node->values[0].value_int;
}
std::string str(ufbx_string s) {
  return {s.data ? s.data : "", s.length};
}
std::map<Id, const ufbx_anim_curve *> curves(const ufbx_anim_stack &stack) {
  std::map<Id, const ufbx_anim_curve *> out;
  for (auto layer : stack.layers)
    for (auto v : layer->anim_values)
      for (auto c : v->curves)
        if (c)
          out[id(c->element)] = c;
  return out;
}
struct Array {
  char type = 0;
  size_t width = 0;
  Bytes raw;
  size_t size() const { return raw.size() / width; }
  template <class T> void add(T v) {
    if (sizeof(T) != width)
      throw std::logic_error("Wrong FBX field size");
    const auto *p = reinterpret_cast<const unsigned char *>(&v);
    raw.insert(raw.end(), p, p + sizeof(T));
  }
  std::string ascii(bool integer_bits) const {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (size_t k = 0; k < size(); ++k) {
      if (k)
        s << ',';
      if (type == 'l') {
        Id n;
        std::memcpy(&n, &raw[k * width], 8);
        s << n;
      } else if (integer_bits) {
        std::int32_t n;
        std::memcpy(&n, &raw[k * width], 4);
        s << n;
      } else {
        float n;
        std::memcpy(&n, &raw[k * width], 4);
        s << n;
      }
    }
    return s.str();
  }
};
struct Changes {
  std::map<std::pair<Id, std::string>, Array> arrays;
  std::map<std::pair<Id, std::string>, Id> clocks;
  std::set<std::pair<Id, std::string>> found;
  size_t budget;
};
std::uint64_t number(const Bytes &b, size_t at, int width) {
  need(at <= b.size() && size_t(width) <= b.size() - at, "truncated record");
  std::uint64_t v = 0;
  for (int i = 0; i < width; ++i)
    v |= std::uint64_t(b[at + i]) << (i * 8);
  return v;
}
void put(Bytes &b, size_t at, std::uint64_t v, int width) {
  if (width == 4)
    need(v <= UINT32_MAX, "32-bit FBX record overflow");
  for (int i = 0; i < width; ++i)
    b.at(at + i) = static_cast<unsigned char>(v >> (i * 8));
}
struct Binary {
  const Bytes &source;
  Changes &changes;
  int word;
  Bytes out;
  void copy(size_t a, size_t b) {
    need(a <= b && b <= source.size() && b - a <= changes.budget - out.size(),
         "record exceeds budget");
    out.insert(out.end(), source.begin() + a, source.begin() + b);
  }
  void append(std::uint64_t v, int w) {
    need(size_t(w) <= changes.budget - out.size(), "output exceeds budget");
    auto a = out.size();
    out.resize(a + w);
    put(out, a, v, w);
  }
  size_t field(size_t p, size_t end) const {
    need(p < end, "missing property");
    const char t = source[p++];
    size_t n = 0;
    switch (t) {
    case 'S':
    case 'R':
      n = 4 + number(source, p, 4);
      break;
    case 'Y':
      n = 2;
      break;
    case 'C':
    case 'B':
      n = 1;
      break;
    case 'I':
    case 'F':
      n = 4;
      break;
    case 'L':
    case 'D':
      n = 8;
      break;
    default:
      need(false, "unexpected stack time property");
    }
    need(n <= end - p, "truncated property");
    return p + n;
  }
  void node(size_t &at, size_t parent, Id owner, unsigned depth) {
    need(depth < 256, "too many nested records");
    const auto start = at;
    auto end = number(source, at, word);
    const int header = 3 * word + 1;
    if (end == 0) {
      need(size_t(header) <= parent - at, "truncated terminator");
      copy(at, at + header);
      at += header;
      return;
    }
    const auto count = number(source, at + word, word), len = number(source, at + 2 * word, word);
    const auto name_len = number(source, at + 3 * word, 1);
    at += header;
    need(at <= end && end <= parent && name_len <= end - at && len <= end - at - name_len,
         "invalid record extent");
    std::string name(reinterpret_cast<const char *>(&source[at]), name_len);
    at += name_len;
    const size_t props = at, after = at + len, dest = out.size();
    copy(start, props);
    if ((name == "AnimationCurve" || name == "AnimationStack") && count && at < after &&
        source[at] == 'L')
      owner = Id(number(source, at + 1, 8));
    auto key = std::make_pair(owner, name);
    auto array = changes.arrays.find(key);
    if (array != changes.arrays.end()) {
      const auto &a = array->second;
      need(count == 1 && len >= 13 && number(source, at + 1, 4) == a.size() &&
               !changes.found.count(key),
           "unexpected key array layout");
      changes.found.insert(key);
      append(a.type, 1);
      append(a.size(), 4);
      append(0, 4);
      append(a.raw.size(), 4);
      need(a.raw.size() <= changes.budget - out.size(), "output exceeds budget");
      out.insert(out.end(), a.raw.begin(), a.raw.end());
    } else if (owner && name == "P" && count >= 5 && source[at] == 'S') {
      const size_t next = field(at, after);
      std::string prop(reinterpret_cast<const char *>(&source[at + 5]), next - at - 5);
      auto change = changes.clocks.find({owner, prop});
      if (change == changes.clocks.end())
        copy(at, after);
      else {
        size_t last = next;
        for (size_t i = 1; i + 1 < count; ++i)
          last = field(last, after);
        need(last + 9 == after && source[last] == 'L', "unsupported stack time encoding");
        copy(at, last + 1);
        append(static_cast<std::uint64_t>(change->second), 8);
      }
    } else
      copy(at, after);
    put(out, dest + 2 * word, out.size() - dest - header - name_len, word);
    at = after;
    while (at < end)
      node(at, end, owner, depth + 1);
    put(out, dest, out.size(), word);
  }
  void footer(size_t terminator) {
    // Preserve the source identifier and trailer. Resize only the zero padding
    // between them so the version field keeps its original alignment.
    static constexpr unsigned char magic[] = {0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e,
                                              0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b};
    const size_t head = 3 * word + 1, prefix = head + 16 + 4;
    if (source.size() - terminator < prefix + 140 ||
        !std::equal(std::begin(magic), std::end(magic), source.end() - 16)) {
      copy(terminator, source.size());
      return;
    }
    const size_t version_at = source.size() - 140, padding_start = terminator + prefix;
    if (number(source, version_at, 4) != number(source, 23, 4) ||
        !std::all_of(source.begin() + padding_start, source.begin() + version_at,
                     [](auto x) { return x == 0; })) {
      copy(terminator, source.size());
      return;
    }
    copy(terminator, padding_start);
    size_t pad = (version_at % 16 + 16 - out.size() % 16) % 16;
    if (!pad && version_at > padding_start)
      pad = 16;
    need(pad <= changes.budget - out.size(), "output exceeds budget");
    out.insert(out.end(), pad, 0);
    copy(version_at, source.size());
  }
  Bytes run() {
    size_t at = 27;
    copy(0, at);
    while (number(source, at, word) != 0)
      node(at, source.size(), 0, 0);
    footer(at);
    return std::move(out);
  }
};
struct Token {
  size_t a = 0, b = 0;
};
struct Lexer {
  std::string_view s;
  size_t pos = 0;
  Token next() {
    while (pos < s.size()) {
      if (s[pos] == ';') {
        while (pos < s.size() && s[pos] != '\n')
          ++pos;
      } else if (std::isspace((unsigned char)s[pos]))
        ++pos;
      else
        break;
    }
    size_t a = pos;
    if (pos == s.size())
      return {a, a};
    char c = s[pos++];
    if (c == '"') {
      while (pos < s.size() && s[pos] != '"')
        ++pos;
      need(pos < s.size(), "unterminated quoted text");
      ++pos;
    } else if (c != '{' && c != '}' && c != ':' && c != ',' && c != '*')
      while (pos < s.size() && !std::isspace((unsigned char)s[pos]) &&
             std::string_view("{}:,;*\"").find(s[pos]) == std::string_view::npos)
        ++pos;
    return {a, pos};
  }
  std::string_view val(Token t) const { return s.substr(t.a, t.b - t.a); }
};
Id integer(std::string_view s) {
  Id n = 0;
  auto r = std::from_chars(s.data(), s.data() + s.size(), n);
  need(r.ec == std::errc{} && r.ptr == s.data() + s.size(), "invalid integer");
  return n;
}
Bytes ascii(const Bytes &input, Changes &changes, unsigned version) {
  Lexer lex{{reinterpret_cast<const char *>(input.data()), input.size()}};
  Bytes out;
  size_t copied = 0;
  std::vector<Id> owners{0};
  Id pending = 0;
  auto splice = [&](size_t a, size_t b, const std::string &s) {
    need(a >= copied && out.size() <= changes.budget && a - copied <= changes.budget - out.size() &&
             s.size() <= changes.budget - out.size() - (a - copied),
         "output exceeds budget");
    out.insert(out.end(), input.begin() + copied, input.begin() + a);
    out.insert(out.end(), s.begin(), s.end());
    copied = b;
  };
  for (Token tok = lex.next(); tok.a != tok.b; tok = lex.next()) {
    auto name = lex.val(tok);
    if (name == "{") {
      need(owners.size() < 256, "too many nested records");
      owners.push_back(pending ? pending : owners.back());
      pending = 0;
      continue;
    }
    if (name == "}") {
      need(owners.size() > 1, "unexpected closing brace");
      owners.pop_back();
      continue;
    }
    if (name == "AnimationCurve" || name == "AnimationStack") {
      Lexer look = lex;
      if (look.val(look.next()) == ":") {
        auto n = look.val(look.next());
        pending = integer(n);
        lex = look;
      }
      continue;
    }
    if (!owners.back())
      continue;
    auto key = std::make_pair(owners.back(), std::string(name));
    if (auto it = changes.arrays.find(key); it != changes.arrays.end()) {
      need(lex.val(lex.next()) == ":" && lex.val(lex.next()) == "*", "expected counted key array");
      need(integer(lex.val(lex.next())) == Id(it->second.size()), "key count changed");
      need(lex.val(lex.next()) == "{" && lex.val(lex.next()) == "a" && lex.val(lex.next()) == ":",
           "invalid key array");
      size_t lo = lex.pos;
      Token t = lex.next();
      while (t.a != t.b && lex.val(t) != "}")
        t = lex.next();
      need(t.a != t.b && changes.found.insert(key).second, "malformed or duplicate array");
      splice(lo, t.a, it->second.ascii(name == "KeyAttrDataFloat" && version >= 7200));
      continue;
    }
    if (name == "P") {
      Lexer look = lex;
      if (look.val(look.next()) != ":")
        continue;
      auto prop = look.val(look.next());
      if (prop.size() < 2 || prop.front() != '"')
        continue;
      auto it = changes.clocks.find({owners.back(), std::string(prop.substr(1, prop.size() - 2))});
      if (it != changes.clocks.end()) {
        Token t;
        for (int i = 0; i < 4; ++i) {
          need(look.val(look.next()) == ",", "invalid time property");
          t = look.next();
        }
        (void)integer(look.val(t));
        splice(t.a, t.b, std::to_string(it->second));
        lex = look;
      }
    }
  }
  need(owners.size() == 1, "unclosed record");
  splice(input.size(), input.size(), "");
  return out;
}
Bytes rewrite(const Bytes &b, Changes &c, const ufbx_scene &scene) {
  Bytes out;
  if (scene.metadata.ascii)
    out = ascii(b, c, scene.metadata.version);
  else {
    Binary parser{b, c, scene.metadata.version >= 7500 ? 8 : 4, {}};
    out = parser.run();
  }
  need(c.found.size() == c.arrays.size(), "a selected curve field is absent");
  return out;
}
void publish(const std::filesystem::path &p, const Bytes &out) {
  detail::StagedOutput staged(p);
  detail::write_file(staged.path(), out.data(), out.size());
  staged.commit();
}
Id tick(double t, Id rate) {
  long double v = static_cast<long double>(t) * rate;
  need(std::isfinite(t) && std::abs(v) < std::ldexp(1.L, 63) - 1.L, "time exceeds FBX clock");
  return static_cast<Id>(std::llround(v));
}
#include "fbx_take_fork.inc"
std::map<Id, Id> isolate_take(Bytes &b, Scene &before, size_t take, size_t budget,
                              const std::set<Id> *requested = nullptr) {
  TakeFork fork(*before, take, requested);
  if (!fork.copy.empty()) {
    auto forked = fork_take(b, *before, fork, budget);
    auto separate = decode(forked, budget);
    need(separate->anim_stacks.count == before->anim_stacks.count,
         "isolating the shared animation changed the takes");
    for (size_t k = 0; k < before->anim_stacks.count; ++k) {
      const auto old_curves = curves(*before->anim_stacks[k]),
                 new_curves = curves(*separate->anim_stacks[k]);
      need(old_curves.size() == new_curves.size(),
           "isolating shared curves changed the take bindings");
      for (const auto &[old_id, v] : old_curves) {
        const Id expected = (k == take && fork.copy.count(old_id)) ? fork.copy.at(old_id) : old_id;
        const auto at = new_curves.find(expected);
        need(at != new_curves.end() && at->second->keyframes.count == v->keyframes.count,
             "isolated curve no longer binds to its take");
      }
    }
    b = std::move(forked);
    before = std::move(separate);
  }
  return std::move(fork.copy);
}
} // namespace
std::vector<FbxSourceCurve> fbx_source_curves(const std::filesystem::path &p, size_t take,
                                              size_t budget) {
  const auto scene = decode(read(p, budget), budget);
  need(take < scene->anim_stacks.count, "unknown take");
  std::vector<FbxSourceCurve> result;
  for (auto layer : scene->anim_stacks[take]->layers)
    for (const auto &prop : layer->anim_props)
      for (int dim = 0; dim < 3; ++dim)
        if (auto curve = prop.anim_value->curves[dim]) {
          FbxSourceCurve row{
              id(curve->element), str(prop.element->name), str(prop.prop_name), dim, {}, {}};
          for (const auto &k : curve->keyframes) {
            row.times.push_back(k.time);
            row.values.push_back(k.value);
          }
          result.push_back(std::move(row));
        }
  return result;
}
namespace {
void edit_values(const std::filesystem::path &p, const std::vector<FbxCurveValues> &edits,
                 std::optional<size_t> take, size_t budget) {
  auto b = read(p, budget);
  auto before = decode(b, budget);
  std::map<Id, Id> copies;
  if (take) {
    need(*take < before->anim_stacks.count, "unknown take");
    const auto bound = curves(*before->anim_stacks[*take]);
    std::set<Id> requested;
    for (const auto &edit : edits) {
      need(bound.count(edit.id), "curve does not belong to the selected take");
      requested.insert(edit.id);
    }
    if (!requested.empty())
      copies = isolate_take(b, before, *take, budget, &requested);
  }
  Changes c{{}, {}, {}, budget};
  std::map<Id, const ufbx_anim_curve *> by_id;
  for (auto v : before->anim_curves)
    by_id[id(v->element)] = v;
  for (const auto &edit : edits) {
    const auto copy = copies.find(edit.id);
    const Id object = copy == copies.end() ? edit.id : copy->second;
    auto it = by_id.find(object);
    need(it != by_id.end() && it->second->keyframes.count == edit.values.size(),
         "unknown curve or wrong key count");
    auto entry = c.arrays.emplace(std::make_pair(object, "KeyValueFloat"), Array{'f', 4, {}});
    need(entry.second, "curve was specified twice");
    for (double v : edit.values) {
      float f = static_cast<float>(v);
      need(std::isfinite(f), "value exceeds FBX precision");
      entry.first->second.add(f);
    }
  }
  if (edits.empty())
    return;
  const auto out = rewrite(b, c, *before);
  const auto after = decode(out, budget);
  need(after->elements.count == before->elements.count &&
           after->anim_curves.count == before->anim_curves.count,
       "unexpected scene structure change");
  for (auto v : after->anim_curves)
    if (auto it = c.arrays.find({id(v->element), "KeyValueFloat"}); it != c.arrays.end())
      for (size_t k = 0; k < v->keyframes.count; ++k) {
        float x;
        std::memcpy(&x, &it->second.raw[k * 4], 4);
        need(v->keyframes[k].value == x, "edited curve readback differs");
      }
  publish(p, out);
}
} // namespace
void edit_fbx_curve_values(const std::filesystem::path &p, const std::vector<FbxCurveValues> &edits,
                           size_t budget) {
  detail::edit_existing_file(p, [&] { edit_values(p, edits, std::nullopt, budget); });
}
void edit_fbx_curve_values(const std::filesystem::path &p, size_t take,
                           const std::vector<FbxCurveValues> &edits, size_t budget) {
  detail::edit_existing_file(p, [&] { edit_values(p, edits, take, budget); });
}
static void retime_source(const std::filesystem::path &p, size_t take, double speed,
                          size_t budget) {
  need(std::isfinite(speed) && speed > 0, "invalid speed");
  auto b = read(p, budget);
  auto before = decode(b, budget);
  need(take < before->anim_stacks.count, "unknown take");
  if (speed == 1)
    return;
  isolate_take(b, before, take, budget);
  const auto *stack = before->anim_stacks[take];
  const double origin = stack->time_begin;
  const auto selected = curves(*stack);
  const Id rate = before->metadata.ktime_second;
  auto clock = [&](double t) { return origin + (t - origin) / speed; };
  Changes c{{}, {}, {}, budget};
  for (const auto &[object, v] : selected) {
    if (!v->keyframes.count)
      continue;
    auto &times = c.arrays[{object, "KeyTime"}];
    times = {'l', 8, {}};
    Id prev = std::numeric_limits<Id>::min();
    for (const auto &k : v->keyframes) {
      auto t = tick(clock(k.time), rate);
      need(t > prev, "distinct keys collapse on the FBX clock");
      times.add(t);
      prev = t;
    }
    auto field = [curve = v](const char *n) { return ufbx_dom_find(curve->element.dom_node, n); };
    const auto flags = ufbx_dom_as_int32_list(field("KeyAttrFlags"));
    const auto *attrs = field("KeyAttrDataFloat");
    need(attrs && attrs->values.count == 1 && attrs->values[0].value_blob.size == flags.count * 16,
         "opaque tangent encoding");
    Array derivatives{'f', 4, {}};
    const auto *raw = static_cast<const unsigned char *>(attrs->values[0].value_blob.data);
    if (flags.count)
      derivatives.raw.assign(raw, raw + 16 * flags.count);
    bool changed = false;
    for (size_t i = 0; i < flags.count; ++i)
      if ((flags[i] & 0x8) && (flags[i] & 0x400)) {
        for (int j = 0; j < 2; ++j) {
          float f;
          auto ptr = &derivatives.raw[16 * i + 4 * j];
          std::memcpy(&f, ptr, 4);
          f = static_cast<float>(f * speed);
          need(std::isfinite(f), "tangent exceeds FBX precision");
          std::memcpy(ptr, &f, 4);
        }
        changed = true;
      }
    if (changed)
      c.arrays[{object, "KeyAttrDataFloat"}] = std::move(derivatives);
  }
  for (const char *n : {"LocalStart", "LocalStop", "ReferenceStart", "ReferenceStop"})
    if (const auto *prop = ufbx_find_prop(&stack->props, n))
      c.clocks[{id(stack->element), n}] = tick(clock(double(prop->value_int) / rate), rate);
  const auto out = rewrite(b, c, *before);
  const auto after = decode(out, budget);
  need(after->elements.count == before->elements.count &&
           after->anim_stacks.count == before->anim_stacks.count,
       "unexpected scene structure change");
  const auto *result = after->anim_stacks[take];
  auto actual = curves(*result);
  need(std::abs(result->time_end - clock(stack->time_end)) <= 2. / rate,
       "selected take bounds could not be retimed");
  for (const auto &[key, v] : selected) {
    auto w = actual.at(key);
    need(w->keyframes.count == v->keyframes.count, "retimed key count changed");
    for (size_t i = 0; i < v->keyframes.count; ++i) {
      const auto &src = v->keyframes[i], &dst = w->keyframes[i];
      need(std::abs(dst.time - clock(src.time)) <= 2. / rate && dst.value == src.value &&
               dst.interpolation == src.interpolation,
           "retimed key readback differs");
      if (i + 1 < v->keyframes.count)
        for (double u : {.25, .5, .75}) {
          const double a = src.time + u * (v->keyframes[i + 1].time - src.time),
                       btime = dst.time + u * (w->keyframes[i + 1].time - dst.time);
          const double x = ufbx_evaluate_curve(v, a, 0), y = ufbx_evaluate_curve(w, btime, 0);
          need(std::abs(y - x) <= 1e-4 * std::max(1., std::abs(x)),
               "retime changes the interpolated curve");
        }
    }
  }
  publish(p, out);
}
void retime_fbx_animation(const std::filesystem::path &p, size_t take, double speed,
                          size_t budget) {
  detail::edit_existing_file(p, [&] { retime_source(p, take, speed, budget); });
}
} // namespace anima
