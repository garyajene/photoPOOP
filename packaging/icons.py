#!/usr/bin/env python3
"""Build PhotoPOOP's stable and nightly desktop icons from the supplied SVG."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "assets/app-icon"
SOURCE = DIR / "photoPoop_logo.svg"
HICOLOR_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
ICNS_SLOTS = {
    b"icp4": 16, b"icp5": 32, b"ic11": 32, b"icp6": 64, b"ic12": 64,
    b"ic07": 128, b"ic08": 256, b"ic13": 256, b"ic09": 512, b"ic14": 512, b"ic10": 1024,
}


def render(source, size, scratch):
    output = scratch / f"{size}.png"
    subprocess.run(["resvg", "--skip-system-fonts", "-w", str(size), "-h", str(size),
                    str(source), str(output)], check=True)
    return output.read_bytes()


def ico(frames):
    directory = bytearray(struct.pack("<HHH", 0, 1, len(frames)))
    offset = len(directory) + 16 * len(frames)
    for size, png in frames.items():
        directory += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
    return bytes(directory) + b"".join(frames.values())


def icns(frames):
    chunks = b"".join(
        struct.pack(">4sI", kind, 8 + len(frames[size])) + frames[size]
        for kind, size in ICNS_SLOTS.items()
    )
    return struct.pack(">4sI", b"icns", 8 + len(chunks)) + chunks


def main():
    artwork = SOURCE.read_text().replace("<title>Untitled-1</title>", "<title>PhotoPOOP</title>")
    square = artwork.replace('viewBox="0 0 272.227 272.525"', 'viewBox="-0.149 0 272.525 272.525"')
    if square == artwork:
        raise ValueError("Unexpected source viewBox")
    for path in ("photocraft.svg", "photocraft-small.svg", "hicolor/scalable/apps/ai.storyteller.photocraft.svg"):
        (DIR / path).write_text(square)
    nightly_files = []
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        for nightly in (False, True):
            name = "photocraft-nightly" if nightly else "photocraft"
            source = scratch / "native.svg"
            source.write_text(square.replace("#1face2", "#22395d") if nightly else square)
            native = {size: render(source, size, scratch) for size in sorted(set(HICOLOR_SIZES + ICO_SIZES))}
            mac = scratch / "mac.svg"
            mac.write_text(source.read_text().replace('viewBox="-0.149 0 272.525 272.525"',
                                                      'viewBox="-33.222 -33.073 338.671 338.671"'))
            padded = {size: render(mac, size, scratch) for size in sorted(set(ICNS_SLOTS.values()))}
            files = {f"{name}-1024.png": padded[1024], f"{name}.ico": ico({size: native[size] for size in ICO_SIZES}),
                     f"{name}.icns": icns(padded)}
            if nightly:
                files[f"{name}.png"] = native[256]
                nightly_files.extend(files)
            else:
                for size in HICOLOR_SIZES:
                    files[f"hicolor/{size}x{size}/apps/ai.storyteller.photocraft.png"] = native[size]
            for path, data in files.items():
                (DIR / path).write_bytes(data)

    def sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    provenance = {
        "title": "PhotoPOOP nightly app icons",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE),
        "method": "Replace the blue background fill with #22395d before rendering the supplied PhotoPOOP artwork.",
        "outputs": {str((DIR / path).relative_to(ROOT)): sha256(DIR / path) for path in nightly_files},
    }
    (DIR / "nightly-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
