# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

"""Generate small interchange fixtures with NumPy; not a library dependency."""
from pathlib import Path
import io
import zipfile
import numpy as np

out = Path(__file__).parent / 'assets' / 'arrays'
out.mkdir(parents=True, exist_ok=True)
a = np.asfortranarray(np.array([[1, 2, 3], [4, 5, 6]], dtype='>f8'))
np.save(out / 'big_fortran.npy', a)
np.savez_compressed(out / 'numpy.npz', big_fortran=a,
                    empty=np.empty((0, 3), dtype=np.int32), scalar=np.array(42, dtype=np.int64))
np.save(out / 'object.npy', np.array(['non-numeric fixture'], dtype=object))
buf = io.BytesIO()
np.save(buf, np.array([1, 2, 3], dtype=np.float64))
with zipfile.ZipFile(out / 'corrupt.npz', 'w', compression=zipfile.ZIP_STORED) as archive:
    archive.writestr('values.npy', buf.getvalue())
content = bytearray((out / 'corrupt.npz').read_bytes())
with zipfile.ZipFile(out / 'corrupt.npz') as archive:
    info = archive.getinfo('values.npy')
    pos = info.header_offset + 30 + len(info.filename) + len(info.extra) + info.file_size - 1
content[pos] ^= 1
(out / 'corrupt.npz').write_bytes(content)
(out / 'provenance.json').write_text('{"producer":"NumPy", "version":"' + np.__version__ + '", "license":"Original libanima test arrays", "script":"tests/make_array_fixtures.py"}\n')
