#!/usr/bin/env python3
"""Render assets/logo.svg to PNGs and a macOS .icns (uses AppKit's SVG support)."""
import shutil
import subprocess
from pathlib import Path

from AppKit import (NSBitmapImageRep, NSGraphicsContext, NSImage, NSMakeRect,
                    NSPNGFileType, NSCompositingOperationSourceOver)

HERE = Path(__file__).resolve().parent


def render(svg: Path, size: int, out: Path) -> None:
    img = NSImage.alloc().initWithContentsOfFile_(str(svg))
    rep = NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, size, size, 8, 4, True, False, "NSCalibratedRGBColorSpace", 0, 0)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.setCurrentContext_(NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep))
    img.drawInRect_fromRect_operation_fraction_(NSMakeRect(0, 0, size, size), NSMakeRect(0, 0, 0, 0),
                                                NSCompositingOperationSourceOver, 1.0)
    NSGraphicsContext.restoreGraphicsState()
    rep.representationUsingType_properties_(NSPNGFileType, {}).writeToFile_atomically_(str(out), True)


def main() -> None:
    svg = HERE / "logo.svg"
    render(svg, 1024, HERE / "logo.png")
    iconset = HERE / "PageTurner.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir()
    for s in (16, 32, 128, 256, 512):
        render(svg, s, iconset / f"icon_{s}x{s}.png")
        render(svg, s * 2, iconset / f"icon_{s}x{s}@2x.png")
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(HERE / "PageTurner.icns")], check=True)
    shutil.rmtree(iconset)
    print("wrote", HERE / "logo.png", "and", HERE / "PageTurner.icns")


if __name__ == "__main__":
    main()
