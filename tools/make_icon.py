"""
Draw the application icon: a solar cell under a neon quantum efficiency curve.

Why a script rather than a file somebody once exported. The icon has to exist at
six sizes, from 256 px down to 16, and the small ones are not the large one
resampled: at 16 px the finger lines and the glow turn to grey mush, so they are
dropped and the curve is drawn thicker. Keeping the drawing in code is what lets
each size be drawn for itself and redrawn when the palette changes.

    python tools/make_icon.py

Writes optiqe.ico, which the build embeds in the executable, and optiqe.png,
which the application sets as the window icon so the taskbar matches.

    python tools/make_icon.py --large 2048

writes optiqe_icon_2048.png instead, for slides and posters: drawn at twice
that size and reduced, so the edges are smooth, and with the curve drawn
through its points as a spline. At 256 px the thirteen points read as a curve;
at 2048 the straight pieces between them show.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent

#: The cell, dark indigo, and the curve, the same cyan the interface uses for an
#: accent. Deliberately not the orange of the run buttons: that colour means
#: "press this" inside the application and should not also be its face.
CELL_TOP = (30, 48, 110)
CELL_BOTTOM = (12, 20, 52)
FINGER = (150, 170, 210)
BUSBAR = (180, 196, 230)
NEON = (34, 230, 200)
NEON_CORE = (215, 255, 250)

#: The document icon, for .oqe project files. Same drawing, so a project reads
#: as belonging to this program at a glance, and a different palette, so a file
#: never has to be told apart from the application by its size in a folder
#: listing. Black cell, orange curve.
DOC_CELL_TOP = (38, 38, 40)
DOC_CELL_BOTTOM = (8, 8, 10)
DOC_FINGER = (120, 120, 126)
DOC_BUSBAR = (168, 168, 176)
DOC_NEON = (255, 138, 24)
DOC_NEON_CORE = (255, 232, 196)

#: Sizes an .ico should carry for Windows to have one at every scale.
SIZES = (256, 128, 64, 48, 32, 16)


def eqe_curve(width: int, height: int):
    """
    The shape of a measured external quantum efficiency, as points.

    Rises steeply out of the ultraviolet, runs high and slightly domed across
    the visible, then falls off a cliff at the band edge. That silhouette is
    what makes the icon readable as this program rather than as any chart.
    """
    left, right = 0.10 * width, 0.93 * width
    top, floor = 0.20 * height, 0.78 * height
    span = right - left
    shape = [
        (0.00, 0.02), (0.06, 0.55), (0.12, 0.80), (0.20, 0.90),
        (0.34, 0.95), (0.50, 0.97), (0.62, 0.95), (0.72, 0.90),
        (0.80, 0.80), (0.86, 0.55), (0.91, 0.22), (0.96, 0.06),
        (1.00, 0.02),
    ]
    return [(left + fx * span, floor - fy * (floor - top)) for fx, fy in shape]


def draw_cell(image: Image.Image, size: int, palette=None) -> None:
    """The cell: a rounded square, a vertical gradient, fingers and a busbar."""
    top, bottom, finger, busbar = palette or (CELL_TOP, CELL_BOTTOM,
                                              FINGER, BUSBAR)
    draw = ImageDraw.Draw(image)
    margin = max(round(size * 0.08), 1)
    box = (margin, margin, size - margin - 1, size - margin - 1)
    radius = max(round(size * 0.14), 2)

    gradient = Image.new("RGB", (1, size))
    for y in range(size):
        t = y / max(size - 1, 1)
        gradient.putpixel((0, y), tuple(
            round(a + (b - a) * t) for a, b in zip(top, bottom)))
    gradient = gradient.resize((size, size))

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, radius=radius, fill=255)
    image.paste(gradient, (0, 0), mask)

    if size < 32:
        return                      # fingers become grey mush below this

    line = max(round(size * 0.012), 1)
    inner_left, inner_right = box[0] + size * 0.07, box[2] - size * 0.07
    for i in range(5):
        x = inner_left + (inner_right - inner_left) * i / 4
        draw.line([(x, box[1] + size * 0.06), (x, box[3] - size * 0.06)],
                  fill=finger + (150,) if image.mode == "RGBA" else finger,
                  width=line)
    # Below the curve's own floor rather than across its plateau. At 0.30 the
    # busbar ran under the flat top of the curve and read as a smudge on it;
    # the curve bottoms out at 0.78 of the icon, so 0.88 of the cell box clears
    # it and the two read as separate things.
    bus = max(round(size * 0.028), 1)
    y = box[1] + (box[3] - box[1]) * 0.88
    draw.line([(box[0] + size * 0.05, y), (box[2] - size * 0.05, y)],
              fill=busbar, width=bus)


def smooth_curve(points, n: int = 600):
    """The same points joined by a shape-preserving spline (no overshoot)."""
    from scipy.interpolate import PchipInterpolator
    x = [p[0] for p in points]
    f = PchipInterpolator(x, [p[1] for p in points])
    xs = [x[0] + (x[-1] - x[0]) * i / (n - 1) for i in range(n)]
    return list(zip(xs, (float(v) for v in f(xs))))


def stroke(draw: ImageDraw.ImageDraw, points, fill, width: float) -> None:
    """
    A thick line along many points, as one filled outline: the points offset by
    half the width to either side. ImageDraw.line with joint="curve" puts a
    joint on every one of the spline's 600 segments, and at these widths the
    joints stick out of the line as a fringe.
    """
    import numpy as np
    pts = np.asarray(points, float)
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1) * (width / 2.0)
    outline = [tuple(v) for v in pts + nrm] + [tuple(v) for v in (pts - nrm)[::-1]]
    draw.polygon(outline, fill=fill)


def draw_curve(image: Image.Image, size: int, palette=None,
               smooth: bool = False) -> None:
    """The curve, drawn as neon: a blurred halo under a bright core."""
    neon, core = palette or (NEON, NEON_CORE)
    points = eqe_curve(size, size)
    if smooth:
        points = smooth_curve(points)
    halo = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_width = max(round(size * 0.10), 3)
    if smooth:
        stroke(ImageDraw.Draw(halo), points, neon + (255,), glow_width)
    else:
        ImageDraw.Draw(halo).line(points, fill=neon + (255,), width=glow_width,
                                  joint="curve")
    halo = halo.filter(ImageFilter.GaussianBlur(max(size * 0.035, 1.0)))
    image.alpha_composite(halo)

    draw = ImageDraw.Draw(image)
    if smooth:
        stroke(draw, points, neon + (255,), size * 0.055)
        stroke(draw, points, core + (255,), size * 0.022)
        return
    draw.line(points, fill=neon + (255,),
              width=max(round(size * 0.055), 2), joint="curve")
    draw.line(points, fill=core + (255,),
              width=max(round(size * 0.022), 1), joint="curve")


def render(size: int, document: bool = False, smooth: bool = False) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cell = ((DOC_CELL_TOP, DOC_CELL_BOTTOM, DOC_FINGER, DOC_BUSBAR)
            if document else None)
    curve = (DOC_NEON, DOC_NEON_CORE) if document else None
    draw_cell(image, size, cell)
    draw_curve(image, size, curve, smooth)
    return image


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--large" in sys.argv:
        size = int(sys.argv[sys.argv.index("--large") + 1])
        big = render(2 * size, smooth=True).resize((size, size), Image.LANCZOS)
        out = ROOT / f"optiqe_icon_{size}.png"
        big.save(out, format="PNG")
        print(f"wrote {out.name} at {size} px, transparent background")
        return 0
    frames = [render(s) for s in SIZES]
    ico = ROOT / "optiqe.ico"
    frames[0].save(ico, format="ICO",
                   sizes=[(s, s) for s in SIZES])
    png = ROOT / "optiqe.png"
    frames[0].save(png, format="PNG")
    print(f"wrote {ico.name} with {len(SIZES)} sizes: "
          + ", ".join(str(s) for s in SIZES))
    print(f"wrote {png.name} at {SIZES[0]} px")

    doc = [render(s, document=True) for s in SIZES]
    doc_ico = ROOT / "optiqe_project.ico"
    doc[0].save(doc_ico, format="ICO", sizes=[(s, s) for s in SIZES])
    doc[0].save(ROOT / "optiqe_project.png", format="PNG")
    print(f"wrote {doc_ico.name}, the .oqe document icon, at the same sizes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
