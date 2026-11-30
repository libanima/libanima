# SPDX-License-Identifier: MPL-2.0
"""An original two-take scene with a shared, independently keyed translation."""
import struct


def shared_scene(encoding, version):
    tick = 46186158000
    def node(name, *props, children=()):
        return (name, props, children)
    def field(name, kind, value):
        return node("P", name, kind, "", "A", value)
    def obj(kind, ident, name, tag="", children=()):
        return node(kind, ("L", ident), name + "\x00\x01" + kind, tag, children=children)
    def stack(ident, name):
        return obj("AnimationStack", ident, name, children=[
            node("Properties70", children=[field("LocalStop", "KTime", ("L", tick))])])

    def curve(ident, component, values):
        return obj("AnimationCurve", ident, component, children=[
            node("KeyVer", 4009), node("KeyTime", ("l", [0, tick//2, tick])),
            node("KeyValueFloat", ("f", values)), node("KeyAttrFlags", ("i", [4])),
            node("KeyAttrDataFloat", ("f", [0., 0., 0., 0.])), node("KeyAttrRefCount", ("i", [3]))])

    objects = [
        obj("Model", 10, "Root", "Null", [
            node("Properties70", children=[node("P", "Lcl Translation", "Lcl Translation", "", "A", 0., 0., 0.)])]),
        stack(11, "A"), stack(12, "B"), obj("AnimationLayer", 13, "Current"),
        obj("AnimationCurveNode", 14, "T", children=[node("Properties70", children=[
            field("d|X", "Number", 0.), field("d|Y", "Number", 0.)])]),
        curve(15, "X", [0., 2., 1.]), curve(16, "Y", [.5, -.25, 1.5])]

    def link(src, dst, prop=None):
        return node("C", "OP" if prop else "OO", ("L", src), ("L", dst), *((prop,) if prop else ()))
    links = [link(10, 0), link(13, 11), link(13, 12), link(14, 13), link(14, 10, "Lcl Translation"), link(15, 14, "d|X"), link(16, 14, "d|Y")]
    roots = [node("FBXHeaderExtension", children=[node("FBXHeaderVersion", 1003), node("FBXVersion", version)]),
             node("Objects", children=objects), node("Connections", children=links), node("SourceNote", "retain-this-property")]

    if encoding == "ascii":
        def literal(v):
            if isinstance(v, str):
                fields = v.split("\x00\x01")
                return '"' + ("::".join(reversed(fields))) + '"'
            if isinstance(v, tuple):
                code, value = v
                if code.islower():
                    return "*" + str(len(value)) + " { a: " + ",".join(map(str, value)) + " }"
                return str(value)
            return str(v)
        def emit_text(row, indent=""):
            name, props, children = row
            prefix = indent + name + ": " + ", ".join(map(literal, props))
            if not children:
                return prefix + "\n"
            return prefix + " {\n" + "".join(emit_text(c, indent + "  ") for c in children) + indent + "}\n"
        return ("; FBX 7.4.0 project file\n" + "".join(map(emit_text, roots))).encode()

    def binary_value(v):
        if isinstance(v, str):
            b = v.encode()
            return b"S" + struct.pack("<I", len(b)) + b
        if isinstance(v, tuple):
            code, v = v
        else:
            code = "D" if isinstance(v, float) else "I"
        if code.islower():
            b = struct.pack("<" + {"i":"i", "l":"q", "f":"f"}[code]*len(v), *v)
            return code.encode() + struct.pack("<III", len(v), 0, len(b)) + b
        return code.encode() + struct.pack({"L":"<q", "I":"<i", "D":"<d"}[code], v)
    form = "<QQQB" if version >= 7500 else "<IIIB"
    header = struct.calcsize(form)
    data = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", version))
    def emit(row):
        name, props, children = row
        b = name.encode()
        start = len(data)
        values = b"".join(map(binary_value, props))
        data.extend(bytes(header) + b + values)
        for child in children:
            emit(child)
        if children:
            data.extend(bytes(header))
        struct.pack_into(form, data, start, len(data), len(props), len(values), len(b))
    for item in roots:
        emit(item)
    data.extend(bytes(header + 20))
    data.extend(bytes((-len(data)) % 16))
    data.extend(struct.pack("<I", version) + bytes(120) + bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b"))
    return data
