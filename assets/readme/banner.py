#!/usr/bin/env python3
"""Generate the README banner (assets/readme/banner.svg) as pure line art.

One continuous ink line orbits the Earth, carries the twin GRACE satellites,
then unrolls into the monthly water-storage record. The 11 missing months
between GRACE and GRACE-FO are redrawn in red, reached by log-sparse causal
attention arcs. All lettering is converted to outlines, so the SVG renders
the same everywhere.

Usage:
    python banner.py --fonts DIR --land ne_110m_land.geojson --out banner.svg

Inputs (not stored in this repo):
    fonts  Jost-300-Light.ttf, Jost-400-Book.ttf, Jost-500-Medium.ttf
           https://github.com/indestructible-type/Jost (SIL OFL 1.1)
    land   https://github.com/nvkelso/natural-earth-vector (public domain)
           geojson/ne_110m_land.geojson
Requires: numpy, shapely, fonttools, uharfbuzz
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

W, H = 1600, 540
INK, BLUE, RED, GREY = "#111111", "#0B3BD1", "#E8432A", "#777777"

# globe
GX, GY, R = 252.0, 226.0, 146.0
LON0, LAT0, ROLL = math.radians(78), math.radians(24), math.radians(22)

# orbit ellipse: major axis follows the tilted polar axis
OA, OB = 1.40 * R, 0.48 * R
OU = (math.sin(ROLL), -math.cos(ROLL))  # towards the north tip (screen coords)
OV = (math.cos(ROLL), math.sin(ROLL))  # front side of the ring
SAT_T = (-0.33, 0.55)  # twin satellites straddle the apex, orbit parameter

# timeline: 160 px per year, June 2017 (last GRACE month) sits at x = 1050
PX_YEAR = 160.0
X0 = 1050.0 - PX_YEAR * (3 + 5.5 / 12)  # x of 2014-01-01
X_END = 1568.0
GAP = range(42, 53)  # month index since 2014-01: Jul 2017 .. May 2018


def n(v, p=1):
    s = f"{v:.{p}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def grid(v, p=1):
    """Grid units (10**-p px) -> shortest string."""
    s = n(v / 10**p, p)
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def poly_d(pts):
    """Polyline as a path with relative steps, on a 0.1 px grid."""
    q = [(round(x * 10), round(y * 10)) for x, y in pts]
    steps = [(bx - ax, by - ay) for (ax, ay), (bx, by) in zip(q, q[1:]) if (ax, ay) != (bx, by)]
    return f"M{grid(q[0][0])},{grid(q[0][1])}l" + " ".join(f"{grid(dx)},{grid(dy)}" for dx, dy in steps)


def hermite_d(fn, t0, t1, steps, move=True):
    """Cubic Bezier path through fn(t) -> (x, y), tangents by finite differences."""
    ts = np.linspace(t0, t1, steps + 1)
    h = (t1 - t0) / steps
    e = h * 1e-3
    pts = [fn(t) for t in ts]
    der = [((fn(t + e)[0] - fn(t - e)[0]) / (2 * e), (fn(t + e)[1] - fn(t - e)[1]) / (2 * e)) for t in ts]
    d = [f"M{n(pts[0][0])},{n(pts[0][1])}"] if move else []
    for i in range(steps):
        (xa, ya), (xb, yb) = pts[i], pts[i + 1]
        (dxa, dya), (dxb, dyb) = der[i], der[i + 1]
        d.append(
            f"C{n(xa + dxa * h / 3)},{n(ya + dya * h / 3)} "
            f"{n(xb - dxb * h / 3)},{n(yb - dyb * h / 3)} {n(xb)},{n(yb)}"
        )
    return "".join(d)


# ---------------------------------------------------------------- typography
class RelativePathPen(BasePen):
    """Glyph outline -> compact relative SVG path data, snapped to a 10**-p px grid."""

    def __init__(self, glyphs, p):
        super().__init__(glyphs)
        self.p, self.cur, self.start, self.out = p, (0, 0), (0, 0), []

    def _snap(self, pt):
        return round(pt[0] * 10**self.p), round(pt[1] * 10**self.p)

    def _rel(self, *pts):
        return " ".join(f"{grid(x - self.cur[0], self.p)},{grid(y - self.cur[1], self.p)}" for x, y in pts)

    def _moveTo(self, pt):
        self.cur = self.start = self._snap(pt)
        self.out.append(f"M{grid(self.cur[0], self.p)},{grid(self.cur[1], self.p)}")

    def _lineTo(self, pt):
        q = self._snap(pt)
        self.out.append("l" + self._rel(q))
        self.cur = q

    def _qCurveToOne(self, c, pt):
        c, q = self._snap(c), self._snap(pt)
        self.out.append("q" + self._rel(c, q))
        self.cur = q

    def _curveToOne(self, c1, c2, pt):
        c1, c2, q = self._snap(c1), self._snap(c2), self._snap(pt)
        self.out.append("c" + self._rel(c1, c2, q))
        self.cur = q

    def _closePath(self):
        self.out.append("z")
        self.cur = self.start


class Face:
    def __init__(self, path):
        self.tt = TTFont(path)
        self.glyphs = self.tt.getGlyphSet()
        self.upm = self.tt["head"].unitsPerEm
        self.order = self.tt.getGlyphOrder()
        self.hb = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))

    def layout(self, text, size, tracking=0.0):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb, buf)
        s, x, out = size / self.upm, 0.0, []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            out.append((self.order[info.codepoint], x + pos.x_offset * s))
            x += pos.x_advance * s + tracking
        return out, x - tracking

    def d(self, text, size, x, y, tracking=0.0, anchor="start"):
        glyphs, width = self.layout(text, size, tracking)
        x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
        s, parts = size / self.upm, []
        for name, gx in glyphs:
            pen = RelativePathPen(self.glyphs, 1 if size > 60 else 2)
            self.glyphs[name].draw(TransformPen(pen, (s, 0, 0, -s, x + gx, y)))
            parts += pen.out
        return "".join(parts), width


# --------------------------------------------------------------------- globe
def sphere(lon, lat):
    lam, phi = np.radians(lon) - LON0, np.radians(lat)
    x = np.cos(phi) * np.sin(lam)
    y = math.cos(LAT0) * np.sin(phi) - math.sin(LAT0) * np.cos(phi) * np.cos(lam)
    z = math.sin(LAT0) * np.sin(phi) + math.cos(LAT0) * np.cos(phi) * np.cos(lam)
    return (x * math.cos(ROLL) + y * math.sin(ROLL), -x * math.sin(ROLL) + y * math.cos(ROLL), z)


def screen(x, y):
    return GX + R * x, GY - R * y


def clip_ring(ring):
    """Project a lon/lat ring; the part behind the horizon is replaced by the limb."""
    lon, lat = np.array(ring[:-1]).T
    x, y, z = sphere(lon, lat)
    if (z <= 0).all():
        return None
    count = len(x)

    def cross(a, b):
        f = z[a] / (z[a] - z[b])
        cx, cy = x[a] + f * (x[b] - x[a]), y[a] + f * (y[b] - y[a])
        r = math.hypot(cx, cy)
        return cx / r, cy / r

    start = int(np.argmax(z > 0))
    out, exit_angle = [(x[start], y[start])], 0.0
    for i in range(count):
        a, b = (start + i) % count, (start + i + 1) % count
        if z[a] > 0 and z[b] > 0:
            out.append((x[b], y[b]))
        elif z[a] > 0:
            c = cross(a, b)
            out.append(c)
            exit_angle = math.atan2(c[1], c[0])
        elif z[b] > 0:
            c = cross(a, b)
            sweep = (math.atan2(c[1], c[0]) - exit_angle + math.pi) % (2 * math.pi) - math.pi
            steps = max(1, int(abs(sweep) / math.radians(3)))
            for k in range(1, steps):
                t = exit_angle + sweep * k / steps
                out.append((math.cos(t), math.sin(t)))
            out += [c, (x[b], y[b])]
    return [screen(px, py) for px, py in out]


def build_land(path):
    polys = []
    for feature in json.loads(Path(path).read_text())["features"]:
        rings = [clip_ring(r) for r in feature["geometry"]["coordinates"]]
        if not rings[0] or len(rings[0]) < 4:
            continue
        poly = Polygon(rings[0]).buffer(0)
        for hole in rings[1:]:
            if hole and len(hole) >= 4:
                poly = poly.difference(Polygon(hole).buffer(0))
        polys.append(poly)
    return unary_union(polys).intersection(Point(GX, GY).buffer(R, 96)).simplify(0.5)


def lines_of(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [list(geom.coords)]
    if hasattr(geom, "geoms"):
        return [c for g in geom.geoms for c in lines_of(g)]
    return []


def globe_layers(land):
    coast = land.boundary.intersection(Point(GX, GY).buffer(R - 0.8, 96))
    coast_d = "".join(poly_d(c) for c in lines_of(coast) if len(c) > 1)

    hatch = []
    lon = np.arange(-180, 180.5, 1.0)
    for lat in np.arange(-87, 88, 3.0):
        x, y, z = sphere(lon, np.full_like(lon, lat))
        run = []
        for px, py, pz in zip(x, y, z):
            if pz > 0.02:
                run.append(screen(px, py))
            else:
                if len(run) > 1:
                    hatch.append(run)
                run = []
        if len(run) > 1:
            hatch.append(run)
    hatch_d = ""
    for run in hatch:
        for piece in lines_of(LineString(run).intersection(land)):
            piece = list(LineString(piece).simplify(0.15).coords)
            if LineString(piece).length > 2.5:
                hatch_d += poly_d(piece)
    return coast_d, hatch_d


# --------------------------------------------------------------------- orbit
def orbit(t):
    c, s = math.cos(t), math.sin(t)
    return (GX + OA * c * OU[0] + OB * s * OV[0], GY + OA * c * OU[1] + OB * s * OV[1])


def orbit_heading(t):
    e = 1e-4
    (xa, ya), (xb, yb) = orbit(t - e), orbit(t + e)
    return math.atan2(yb - ya, xb - xa)


T_HIDE = math.acos(math.sqrt((R * R - OB * OB) / (OA * OA - OB * OB)))  # ring meets the limb
T_EXIT = math.pi - math.atan2(OB * OV[1], -OA * OU[1])  # lowest point, tangent is horizontal
EXIT_X, BASE_Y = orbit(T_EXIT)


# -------------------------------------------------------------------- signal
def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def signal(x):
    tau = (x - X0) / PX_YEAR
    amp = 27 + 6 * math.sin(2 * math.pi * tau / 3.3 + 0.6)
    wave = amp * math.sin(2 * math.pi * tau) + 6 * math.sin(4 * math.pi * tau + 1.1)
    wave += 7 * math.sin(2 * math.pi * tau / 5.1 + 2.0) - 2.2 * tau
    return BASE_Y - smooth((x - 395) / 150) * wave


def record(x):
    return x, signal(x)


def month_x(m):
    return X0 + PX_YEAR * (m + 0.5) / 12


def arc_d(xa, xb, rise):
    ya, yb = signal(xa), signal(xb)
    chord = math.hypot(xb - xa, yb - ya)
    tilt = math.degrees(math.atan2(yb - ya, xb - xa))
    return f"M{n(xa)},{n(ya)}A{n(chord / 2)},{n(rise)} {n(tilt)} 0 1 {n(xb)},{n(yb)}"


# ------------------------------------------------------------------ assemble
def build(fonts, land_path):
    light = Face(fonts / "Jost-300-Light.ttf")
    book = Face(fonts / "Jost-400-Book.ttf")
    medium = Face(fonts / "Jost-500-Medium.ttf")
    o = []
    add = o.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="t d">'
    )
    add('<title id="t">Transformer_GRACE</title>')
    add(
        '<desc id="d">Line drawing: twin GRACE satellites orbit the Earth and their orbit unrolls '
        "into a monthly water-storage curve; the 11-month gap between GRACE and GRACE-FO is "
        "filled in red by Transformer attention arcs.</desc>"
    )
    add(f'<rect width="{W}" height="{H}" rx="14" fill="#fff"/>')
    add('<g fill="none" stroke-linecap="round" stroke-linejoin="round">')

    # globe: land hatched along parallels (terrestrial water), coastlines, limb
    coast_d, hatch_d = globe_layers(build_land(land_path))
    add(f'<path d="{hatch_d}" stroke="{BLUE}" stroke-width="1.05"/>')
    add(f'<path d="{coast_d}" stroke="{INK}" stroke-width="1.3"/>')
    add(f'<circle cx="{n(GX)}" cy="{n(GY)}" r="{n(R)}" stroke="{INK}" stroke-width="2.2"/>')

    # orbit: far side vanishes behind the globe, near side passes in front
    t1, t2 = SAT_T
    halo = hermite_d(orbit, T_HIDE - 0.04, math.pi - T_HIDE + 0.04, 10)
    add(f'<path d="{halo}" stroke="#fff" stroke-width="9"/>')
    far_top = hermite_d(orbit, 2 * math.pi - T_HIDE, 2 * math.pi + t1, 8)
    near = hermite_d(orbit, t2, T_EXIT, 20)
    add(f'<path d="{far_top}{near}" stroke="{INK}" stroke-width="2.2"/>')
    add(
        f'<path d="{hermite_d(orbit, t1, t2, 6)}" stroke="{BLUE}" stroke-width="2" '
        f'stroke-dasharray="1.5 6"/>'
    )

    # the same line leaves the orbit at its lowest point and becomes the record
    x_a, x_b = month_x(GAP[0] - 1), month_x(GAP[-1] + 1)
    trunk = hermite_d(orbit, math.pi + T_HIDE, T_EXIT, 8)
    trunk += hermite_d(record, EXIT_X, x_a, 64, move=False)
    add(f'<path d="{trunk}" stroke="{INK}" stroke-width="2.2"/>')
    add(f'<path d="{hermite_d(record, x_b, W + 4, 28)}" stroke="{INK}" stroke-width="2.2"/>')

    # gap frame
    for x in (x_a, x_b):
        add(
            f'<path d="M{n(x)},{n(BASE_Y - 122)}V{n(BASE_Y + 88)}" stroke="{GREY}" '
            f'stroke-width="1.1" stroke-dasharray="2 6"/>'
        )

    # log-sparse causal attention: each missing month looks back 4, 8, 16 and 32 months,
    # drawn only where it lands on an observed month so the gap itself stays legible
    arcs = ""
    for m in GAP:
        for k in range(2, 6):
            if m - 2**k not in GAP:
                arcs += arc_d(month_x(m - 2**k), month_x(m), 8 + 17.5 * k)
    add(f'<path d="{arcs}" stroke="{BLUE}" stroke-width="1.1" opacity="0.65"/>')

    # the filled gap
    add(f'<path d="{hermite_d(record, x_a, x_b, 12)}" stroke="{RED}" stroke-width="2.6"/>')
    add("</g>")

    # monthly tokens
    dots = ""
    m = 0
    while month_x(m) <= W:
        if m not in GAP:
            dots += f'<circle cx="{n(month_x(m))}" cy="{n(signal(month_x(m)))}" r="2.5"/>'
        m += 1
    add(f'<g fill="{INK}">{dots}</g>')
    rings = "".join(f'<circle cx="{n(month_x(m))}" cy="{n(signal(month_x(m)))}" r="4.3"/>' for m in GAP)
    add(f'<g fill="#fff" stroke="{RED}" stroke-width="1.8">{rings}</g>')

    # twin satellites
    for t in SAT_T:
        x, y = orbit(t)
        angle = orbit_heading(t)
        if -math.sin(angle) * (GX - x) + math.cos(angle) * (GY - y) < 0:  # wide base faces the Earth
            angle += math.pi
        add(
            f'<g transform="translate({n(x)} {n(y)}) rotate({n(math.degrees(angle))})" fill="#fff" '
            f'stroke="{INK}" stroke-width="1.9" stroke-linejoin="round">'
            f'<path d="M-19,7.5H19L13.5,-7.5H-13.5Z"/>'
            f'<path d="M-8,-7.5V7.5M0,-7.5V7.5M8,-7.5V7.5" stroke-width="1.2"/></g>'
        )

    # dimension lines under the record
    dim_y = BASE_Y + 78
    spans = [
        (month_x(0) - 6, x_a - 14, "GRACE", INK),
        (x_a, x_b, "11 MONTHS", RED),
        (x_b + 14, X_END, "GRACE-FO", INK),
    ]
    for xa, xb, label, color in spans:
        d, width = medium.d(label, 19, (xa + xb) / 2, dim_y + 6.6, tracking=3.2, anchor="middle")
        add(f'<path d="{d}" fill="{color}"/>')
        if color == INK:
            mid, half = (xa + xb) / 2, width / 2 + 16
            rule = f"M{n(xa)},{n(dim_y)}H{n(mid - half)}M{n(mid + half)},{n(dim_y)}H{n(xb)}"
            add(f'<path d="{rule}" fill="none" stroke="{INK}" stroke-width="1.2" stroke-linecap="round"/>')

    # title block
    tx, ty = 604.0, 180.0
    d, _ = medium.d("FILLING THE GRACE DATA GAP", 19, tx + 3, ty - 112, tracking=5.2)
    add(f'<path d="{d}" fill="{GREY}"/>')
    d1, w1 = light.d("Transformer", 106, tx, ty)
    d2, w2 = light.d("_", 106, tx + w1, ty)
    d3, _ = medium.d("GRACE", 106, tx + w1 + w2 + 2, ty, tracking=3)
    add(f'<path d="{d1}" fill="{INK}"/><path d="{d2}" fill="{RED}"/>')
    add(f'<path d="{d3}" fill="none" stroke="{INK}" stroke-width="1.8" stroke-linejoin="round"/>')
    d, _ = book.d("An innovative transformer-based deep learning approach", 28, tx + 4, ty + 52, tracking=0.3)
    add(f'<path d="{d}" fill="{INK}"/>')

    add("</svg>")
    return "\n".join(o) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fonts", type=Path, required=True)
    ap.add_argument("--land", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("banner.svg"))
    args = ap.parse_args()
    svg = build(args.fonts, args.land)
    args.out.write_text(svg)
    print(f"{args.out}  {len(svg) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
