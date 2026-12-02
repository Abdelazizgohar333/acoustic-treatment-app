"""Room layout: stage, sound sources, seats, per-seat clarity and treatment positions.

Coordinates (plan view, metres):
    u = depth, from the stage wall (u = 0) to the rear wall (u = D)
    v = across the room, from side wall A (v = 0) to side wall B (v = B)
    z = height above the floor
A rectangular room is assumed. Clarity uses Barron's revised theory extended to
several sources with directivity Q; STI uses Houtgast & Steeneken's MTF with the
direct sound, the reverberant sound and background noise.
"""
import math

import numpy as np

EAR_Z = 1.2  # seated ear height (m)

STAGE_OPTIONS = ["Short wall (end stage)", "Long wall (wide stage)"]

SOURCE_TYPES = {
    "Lecturer voice (no PA)":   {"Q": 2.0, "pa": False},
    "PA: point-source speakers": {"Q": 6.0, "pa": True},
    "PA: column / line array":   {"Q": 15.0, "pa": True},
    "PA: ceiling speakers":      {"Q": 4.0, "pa": True},
}

PANEL_W = 1.2               # standard panel width (m)
CLOUD_W, CLOUD_L = 1.2, 2.4  # standard cloud size (m)
F_MOD = np.array([0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0, 10.0, 12.5])


def room_frame(L, W, stage):
    """Depth D (stage to rear) and breadth B for the chosen stage wall."""
    return (L, W) if stage.startswith("Short") else (W, L)


def default_speaker_count(kind, D, B, H):
    if kind.startswith("Lecturer"):
        return 1
    if "ceiling" in kind:
        spacing = max(2.0, 1.6 * (H - EAR_Z))      # roughly even coverage at ear height
        return max(2, int(round((D - 2.0) * B / spacing ** 2)))
    return 2


def sources(kind, n, D, B, H):
    """(u, v, z) of every source."""
    if kind.startswith("Lecturer"):
        return [(1.5, B / 2, 1.6)]
    n = max(1, int(n))
    if "ceiling" in kind:
        area_u0, area_u1 = 2.0, D
        cols = max(1, round(math.sqrt(n * B / max(area_u1 - area_u0, 1.0))))
        rows = math.ceil(n / cols)
        pts = []
        for i in range(rows):
            for j in range(cols):
                if len(pts) < n:
                    pts.append((area_u0 + (i + 0.5) * (area_u1 - area_u0) / rows,
                                (j + 0.5) * B / cols, H))
        return pts
    z = min(H - 0.3, 2.8)
    front = [(1.0, B / 2, z)] if n == 1 else [(1.0, 0.15 * B, z), (1.0, 0.85 * B, z)]
    extra = n - len(front)
    delays = []
    for k in range(max(0, extra)):                 # delay speakers along the side walls
        side_v = 0.3 if k % 2 == 0 else B - 0.3
        row = k // 2
        delays.append((D * (0.5 + 0.2 * row), side_v, z))
    return front + delays


def seats(D, B):
    """Reference listeners on the centre line: front, middle and rear rows."""
    return {"Front": (min(3.0, 0.3 * D), B / 2),
            "Middle": (D / 2, B / 2),
            "Rear": (max(D - 1.0, D / 2 + 0.5), B / 2)}


def _distances(srcs, seat):
    u, v = seat
    return [max(1.0, math.dist((u, v, EAR_Z), s)) for s in srcs]


def seat_metrics(rt, V, srcs, Q, seat, noise_dba=None, level_mode=("voice", 60.0)):
    """C50, C80, D50, STI and speech level at one seat.

    level_mode: ("voice", dBA at 1 m) for an unamplified talker, or
                ("pa", dBA the PA is set to deliver at the listeners).
    """
    rt = max(rt, 0.1)
    r = _distances(srcs, seat)
    n = len(srcs)
    direct = sum((Q / n) * 100.0 / ri ** 2 for ri in r)          # power shared between sources
    refl = (31200.0 * rt / V) * math.exp(-0.04 * min(r) / rt)
    out = {}
    for name, t in (("C50", 0.050), ("C80", 0.080)):
        k = 13.82 * t / rt
        early, late = refl * (1 - math.exp(-k)), refl * math.exp(-k)
        out[name] = 10 * math.log10((direct + early) / late)
    out["D50"] = 1 / (1 + 10 ** (-out["C50"] / 10))
    if level_mode[0] == "voice":
        level = level_mode[1] + 10 * math.log10((direct + refl) / (Q * 100.0))
    else:
        level = level_mode[1]
    out["Level"] = level
    m_rev = 1 / np.sqrt(1 + (2 * np.pi * F_MOD * rt / 13.8) ** 2)
    m = (direct + refl * m_rev) / (direct + refl)
    if noise_dba is not None:
        m = m / (1 + 10 ** (-(level - noise_dba) / 10))
    snr_app = np.clip(10 * np.log10(m / (1 - m)), -15, 15)
    out["STI"] = float(np.mean((snr_app + 15) / 30))
    return out


def _first_reflections(src, seat, B, H):
    """Points on side wall A, side wall B and the ceiling where the first reflection lands."""
    us, vs, zs = src
    ul, vl = seat
    pts = {}
    t = vs / (vs + vl)
    pts["Side wall A"] = us + t * (ul - us)
    t = (B - vs) / ((B - vs) + (B - vl))
    pts["Side wall B"] = us + t * (ul - us)
    t = (H - zs) / ((H - zs) + (H - EAR_Z))
    pts["Ceiling"] = us + t * (ul - us)
    return pts


def placement_plan(rec, D, B, H, speech, srcs, seat_pts):
    """Where each treatment goes. Returns (rows for a table, shapes for the drawing)."""
    rows, shapes = [], []
    panels = rec["absorptive_panels_m2"]
    band_h = min(2.4, max(1.2, H - 1.5))
    z0 = 0.9

    # first reflections from the main source to the front and middle seats
    main = srcs[0] if len(srcs) < 3 else min(srcs, key=lambda s: s[0])
    fr = [_first_reflections(main, seat_pts[k], B, H) for k in ("Front", "Middle")]
    for wall in ("Side wall A", "Side wall B", "Ceiling"):
        a, b = sorted(p[wall] for p in fr)
        a, b = max(0.0, a - 0.6), min(D, b + 0.6)
        what = "Keep reflective (useful early reflections)" if speech else "Diffusers here"
        rows.append({"Item": "First-reflection zone", "Where": wall,
                     "Position": f"{a:.1f}–{b:.1f} m from stage wall", "Height": "-", "Note": what})
        shapes.append(("reflect", wall, a, b))

    def side_segments(length_per_wall, u_start, u_end):
        """Staggered panels: A and B alternate so bare walls never face each other.
        Whole standard 1.2 m panels (count rounded to the nearest panel)."""
        segs = {"Side wall A": [], "Side wall B": []}
        count = max(1, round(length_per_wall / PANEL_W))
        for wall, offset in (("Side wall A", 0.0), ("Side wall B", PANEL_W)):
            for start in (u_start + offset, u_start + offset + PANEL_W):   # 2nd pass fills the gaps
                u = start
                while len(segs[wall]) < count and u + PANEL_W <= u_end + 1e-6:
                    segs[wall].append((u, u + PANEL_W))
                    u += 2 * PANEL_W
        return segs

    if speech:
        rear_area = min(0.6 * panels, 0.8 * B * band_h)
        side_area = panels - rear_area
        u_start, u_end = 0.45 * D, D - 0.3
        side_note = "Staggered with the other side wall (stops flutter echo)"
    else:
        rear_area = 0.5 * panels
        side_area = panels - rear_area
        u_start, u_end = 0.3 * D, 0.85 * D
        side_note = "Spread out; leave gaps between panels"
    if rear_area > 0:
        length = min(rear_area / band_h, B - 0.6)
        a = B / 2 - length / 2
        rows.append({"Item": f"Panels {rear_area:.1f} m²", "Where": "Rear wall",
                     "Position": f"{a:.1f}–{a + length:.1f} m from side wall A",
                     "Height": f"{z0:.1f}–{z0 + band_h:.1f} m",
                     "Note": "Stops the echo back to the stage"})
        shapes.append(("rear_panel", a, a + length))
    if side_area > 0.05:
        segs = side_segments(side_area / 2 / band_h, u_start, u_end)
        wanted = 2 * max(1, round(side_area / 2 / band_h / PANEL_W))
        if sum(len(x) for x in segs.values()) < wanted:              # rear half too short: use more wall
            segs = side_segments(side_area / 2 / band_h, 0.25 * D, D - 0.3)
        for wall, s in segs.items():
            if s:
                pos = ", ".join(f"{a:.1f}–{b:.1f}" for a, b in sorted(s))
                rows.append({"Item": f"Panels {sum(b - a for a, b in s) * band_h:.1f} m²", "Where": wall,
                             "Position": f"{pos} m from stage wall",
                             "Height": f"{z0:.1f}–{z0 + band_h:.1f} m", "Note": side_note})
                for a, b in s:
                    shapes.append(("side_panel", wall, a, b))

    clouds = rec["ceiling_clouds_m2"]
    if clouds > 0:
        n = math.ceil(clouds / (CLOUD_W * CLOUD_L))
        u0 = D / 3 if speech else 0.2 * D
        span = max(D - 0.5 - u0, CLOUD_L)
        cols = max(1, min(n, int((B - 1.0) // (CLOUD_W + 0.6)), math.ceil(math.sqrt(n * B / span))))
        nrows = math.ceil(n / cols)
        du = (D - 0.5 - u0) / max(nrows, 1)
        placed = 0
        for i in range(nrows):
            for j in range(cols):
                if placed < n:
                    cu = u0 + (i + 0.5) * du
                    cv = (j + 0.5) * B / cols
                    shapes.append(("cloud", cu - CLOUD_L / 2, cv - CLOUD_W / 2))
                    placed += 1
        rows.append({"Item": f"Clouds {clouds:.1f} m² ({n} × {CLOUD_W}×{CLOUD_L} m)", "Where": "Ceiling",
                     "Position": f"{u0:.1f}–{D - 0.5:.1f} m from stage wall, evenly across",
                     "Height": f"hung ~0.3–0.5 m below ceiling ({H - 0.4:.1f} m)",
                     "Note": "Front third over the stage stays reflective" if speech else "Spread over the audience"})
        if speech:
            shapes.append(("reflector", 0.0, D / 3))

    if not speech and rec.get("diffusers_m2", 0) > 0:
        rows.append({"Item": f"Diffusers {rec['diffusers_m2']:.1f} m²", "Where": "Rear wall + side walls",
                     "Position": "upper part of the rear wall, and side-wall first-reflection zones",
                     "Height": f"above {z0 + band_h:.1f} m", "Note": "Keeps the hall lively without echoes"})
        shapes.append(("diffuser",))

    if rec["acoustic_curtains_m2"] > 0:
        rows.append({"Item": f"Curtains {rec['acoustic_curtains_m2']:.1f} m²", "Where": "Windows",
                     "Position": "over all windows, pleated (about 1.2 × window area)", "Height": "full window height",
                     "Note": "Heavy fabric, closed during lectures"})

    traps = int(rec["bass_traps_units"])
    if traps > 0:
        order = [("Rear corner A", D, 0.0), ("Rear corner B", D, B),
                 ("Stage corner A", 0.0, 0.0), ("Stage corner B", 0.0, B)]
        per_corner = {name: 0 for name, _, _ in order}
        for k in range(traps):
            per_corner[order[k % 4][0]] += 1
        for name, cu, cv in order:
            if per_corner[name]:
                rows.append({"Item": f"Bass traps × {per_corner[name]}", "Where": name,
                             "Position": "vertical corner, stacked from the floor",
                             "Height": f"0–{min(H, per_corner[name] * 1.2):.1f} m",
                             "Note": "Rear corners first"})
                shapes.append(("trap", cu, cv, per_corner[name]))
    return rows, shapes


def draw_plan(D, B, stage, srcs, seat_pts, shapes, real_names):
    """Top-view drawing with matplotlib. Returns a Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon

    fig, ax = plt.subplots(figsize=(10, 10 * B / D * 0.8 + 1.5))
    ax.add_patch(Rectangle((0, 0), D, B, fill=False, lw=2, color="#333"))
    ax.add_patch(Rectangle((0, B * 0.2), 1.0, B * 0.6, color="#c9b38b", alpha=0.6, label="Stage"))
    for kind, *a in shapes:
        if kind == "reflector":
            ax.add_patch(Rectangle((a[0], 0), a[1] - a[0], B, color="#f2d16b", alpha=0.18,
                                   label="Ceiling: keep reflective"))
        elif kind == "cloud":
            ax.add_patch(Rectangle((a[0], a[1]), CLOUD_L, CLOUD_W, color="#5b8def", alpha=0.45, label="Cloud"))
        elif kind == "rear_panel":
            ax.plot([D, D], [a[0], a[1]], color="#d1495b", lw=9, solid_capstyle="butt", label="Wall panels")
        elif kind == "side_panel":
            v = 0.0 if a[0] == "Side wall A" else B
            ax.plot([a[1], a[2]], [v, v], color="#d1495b", lw=9, solid_capstyle="butt", label="Wall panels")
        elif kind == "reflect":
            wall, u0, u1 = a
            if wall == "Ceiling":
                continue
            v = -0.25 if wall == "Side wall A" else B + 0.25
            ax.plot([u0, u1], [v, v], color="#2a9d8f", lw=3, ls="--", label="First-reflection zone")
        elif kind == "trap":
            cu, cv, n = a
            s = 0.7
            du = -s if cu > 0 else s
            dv = s if cv == 0 else -s
            ax.add_patch(Polygon([(cu, cv), (cu + du, cv), (cu, cv + dv)], color="#6a4c93", label="Bass traps"))
            ax.text(cu + du * 0.35, cv + dv * 0.35, str(n), color="white", ha="center", va="center", fontsize=8)
    for i, (u, v, _) in enumerate(srcs):
        ax.plot(u, v, marker="^" if len(srcs) > 1 or u > 1.4 else "o", ms=11, color="#111",
                label="Sound source", ls="none")
    for name, (u, v) in seat_pts.items():
        ax.plot(u, v, marker="s", ms=8, color="#e76f51", ls="none", label="Reference seats")
        ax.annotate(name, (u, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    ax.text(-0.3, B / 2, real_names["front"], rotation=90, ha="right", va="center", fontsize=9)
    ax.text(D + 0.3, B / 2, real_names["rear"], rotation=90, ha="left", va="center", fontsize=9)
    ax.text(D / 2, -0.6, real_names["A"], ha="center", va="top", fontsize=9)
    ax.text(D / 2, B + 0.6, real_names["B"], ha="center", va="bottom", fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=4, fontsize=8, frameon=False)
    ax.set_xlim(-1.2, D + 1.2)
    ax.set_ylim(-1.4, B + 1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("Distance from stage wall (m)")
    ax.set_ylabel("Distance from side wall A (m)")
    ax.set_title(f"Plan view – stage on the {B:.1f} m wall, seats go {D:.1f} m back")
    fig.tight_layout()
    return fig
