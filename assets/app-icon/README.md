# PhotoPOOP app icon

The source is [photoPoop_logo.svg](photoPoop_logo.svg), supplied by the PhotoPOOP
repository owner. The stable icon uses the original artwork. The Nightly icon
changes the blue background to a darker shade. The macOS icon adds transparent
padding around the tile.

Run `bash packaging/icons.sh` with Python 3 and `resvg` to regenerate the SVG
copies, desktop PNGs, Windows ICOs and macOS ICNS files. Nightly source and
output hashes are recorded in [nightly-provenance.json](nightly-provenance.json).
The packaged DMG background is regenerated separately by
[`packaging/macos/dmg/generate.py`](../../packaging/macos/dmg/generate.py).

The prior PhotoCraft kitsune artwork and its Nightly derivatives remain credited
in the [upstream attribution](https://github.com/storytold/photocraft/blob/f5971573afffc146a9640619c1804a3f0176dd10/ATTRIBUTION.md).
