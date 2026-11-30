# SPDX-License-Identifier: MPL-2.0
"""Decode the RGBA frames written by libanima's PNG and APNG encoder."""
import struct
import zlib


def image_frames(path):
    data = path.read_bytes()
    assert data[:8] == bytes.fromhex('89504e470d0a1a0a')
    offset, sequence = 8, 0
    frames, delays = [], []
    while offset < len(data):
        size, kind = struct.unpack_from('>I4s', data, offset)
        chunk = data[offset+8:offset+8+size]
        assert zlib.crc32(kind+chunk) == struct.unpack_from('>I', data, offset+8+size)[0]
        offset += 12+size
        if kind == b'IHDR':
            width, height = struct.unpack_from('>II', chunk)
        if kind in (b'fcTL', b'fdAT'):
            assert struct.unpack_from('>I', chunk)[0] == sequence
            sequence += 1
        if kind == b'fcTL':
            delays.append(struct.unpack_from('>HH', chunk, 20))
        if kind in (b'IDAT', b'fdAT'):
            raw = zlib.decompress(chunk[4:] if kind==b'fdAT' else chunk)
            stride = 4*width+1
            assert len(raw)==height*stride
            pixels = bytearray()
            for y in range(height):
                assert raw[y*stride] == 1
                row = bytearray(raw[y*stride+1:(y+1)*stride])
                for i in range(4,len(row)):
                    row[i]=(row[i]+row[i-4])%256
                pixels.extend(row)
            frames.append(bytes(pixels))
    return frames, delays
