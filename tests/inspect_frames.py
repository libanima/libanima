# SPDX-License-Identifier: MPL-2.0
# See LICENSE in the libanima source distribution.

"""Make complete-sequence QA contact sheets from actual viewer captures."""
from pathlib import Path
from PIL import Image, ImageDraw
import sys
root=Path(sys.argv[1])
for directory in sorted(p for p in root.iterdir() if p.is_dir()):
    files=sorted(directory.glob('frame-*.ppm'))
    if not files: files=sorted(directory.glob('frame-*.png'))
    for start in range(0,len(files),24):
        sheet=Image.new('RGB',(1440,816),'white')
        for n,file in enumerate(files[start:start+24]):
            with Image.open(file) as source:
                source.load()
                if file.suffix=='.ppm':
                    source.save(file.with_suffix('.png'))
                thumb=source.resize((240,180),Image.Resampling.LANCZOS)
            x=(n%6)*240;y=(n//6)*204
            sheet.paste(thumb,(x,y));ImageDraw.Draw(sheet).text((x+6,y+183),str(start+n),fill='#263244')
        sheet.save(directory/f'check-{start:03d}-{min(start+23,len(files)-1):03d}.png')
    # PNG retains exactly the captured RGB values. Remove redundant uncompressed copies.
    for file in directory.glob('frame-*.ppm'):
        with Image.open(file) as a,Image.open(file.with_suffix('.png')) as b:
            assert a.size==b.size and a.tobytes()==b.tobytes()
        file.unlink()
    print(directory.name,len(files),'frames')
