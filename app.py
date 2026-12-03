"""Room Acoustic Recommendation Engine - Streamlit app.

Run:  pip install streamlit scikit-learn pandas joblib
      python generate.py && python train_all_targets.py   # creates models/*.joblib
      streamlit run app.py

How it works:
- The ML models predict the treatment MIX (panels / clouds / curtains / bass traps / diffusers)
  from the room description.
- The measured empty-room RT60 then sets the AMOUNT: the absorbing items are scaled so the
  added absorption equals exactly what Sabine says is missing (calibration to the real room).
"""
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import layout as lo

from generate import (estimate_rt60, build_features, DESIGN_OCCUPANCY, DIN_18041_GROUP, din18041_target, ABSORPTIVE_CEILINGS, ASPECT_RATIO_RANGE, BASS_TRAP_SABINS, CLOUD_ABS,
                      CURTAIN_TREAT_ABS, MIN_WIDTH, OCC_FACTOR_BY_FURNITURE, OCCUPANCY_ABS_PER_M2,
                      PANEL_ABS, VALID_RANGES, c_index_barron, d50_barron, sti_from_rt)

# ---------------- CONFIG ----------------
HERE = Path(__file__).resolve().parent  # works locally and on Streamlit Cloud
MODEL_DIR = HERE / "models"
DATA_CSV = HERE / "rooms_acoustic_treatment_dataset.csv"
TARGETS = ["absorptive_panels_m2", "ceiling_clouds_m2", "acoustic_curtains_m2",
           "bass_traps_units", "diffusers_m2"]
CATS = ["floor_type", "wall_type", "ceiling_type", "window_type",
        "curtain_type", "furniture_type", "use_case"]
# mid-band absorption per m² (or per unit for bass traps) — same values as generate.py
COEF = {"absorptive_panels_m2": PANEL_ABS[0], "ceiling_clouds_m2": CLOUD_ABS[0],
        "acoustic_curtains_m2": CURTAIN_TREAT_ABS[0], "bass_traps_units": BASS_TRAP_SABINS[0]}
SCALABLE = ["absorptive_panels_m2", "ceiling_clouds_m2", "acoustic_curtains_m2"]
# default choices = a typical untreated lecture hall
DEFAULTS = {"floor_type": "tile_marble", "wall_type": "plaster_painted", "ceiling_type": "concrete",
            "window_type": "single_glass", "curtain_type": "none", "furniture_type": "office_desks",
            "use_case": "lecture_speech"}
# ----------------------------------------

st.set_page_config(page_title="Acoustic Recommendation Engine", layout="wide")

@st.cache_resource
def load_models():
    return {t: joblib.load(MODEL_DIR / f"{t}.joblib") for t in TARGETS}


@st.cache_data
def category_options():
    if not DATA_CSV.exists():
        return {}
    df = pd.read_csv(DATA_CSV, usecols=lambda c: c in CATS)
    return {c: sorted(df[c].dropna().unique().tolist()) for c in CATS if c in df}


def sabine(V, A):
    return 0.161 * V / A


def eyring(V, S, A):
    """Eyring RT60, shown for comparison only. In theory it suits highly absorbent rooms, but in measured
    treated classrooms it predicted too short a RT60 (see Thesis files/literature_validation.md)."""
    alpha = min(A / S, 0.99)
    return 0.161 * V / (-S * math.log(1 - alpha))


def eyring_abs(V, S, T):
    """Absorption (m² sabins, = mean alpha × S) that gives reverberation time T by Eyring."""
    return S * (1 - math.exp(-0.161 * V / (S * T)))


def added_sabins(rec, coef=COEF):
    return sum(coef[t] * rec[t] for t in coef)


def range_problems(L, W, H, use_case):
    """Inputs outside the range the models were trained on (see VALID_RANGES in generate.py)."""
    rng = VALID_RANGES.get(use_case)
    if rng is None:
        return []
    V, out = L * W * H, []
    v0, v1 = rng["volume"]
    h0, h1 = rng["height"]
    if not v0 <= V <= v1:
        out.append(f"volume {V:,.0f} m³ (valid for {use_case}: {v0:,}–{v1:,} m³)")
    if not h0 <= H <= h1:
        out.append(f"height {H:.1f} m (valid: {h0}–{h1} m)")
    ratio = max(L, W) / max(min(L, W), 0.1)
    if ratio > ASPECT_RATIO_RANGE[1] * 1.1:
        out.append(f"length/width ratio {ratio:.2f} (valid: up to {ASPECT_RATIO_RANGE[1]})")
    if min(L, W) < MIN_WIDTH:
        out.append(f"width {min(L, W):.1f} m (valid: at least {MIN_WIDTH} m)")
    return out


def distribute(needed, weights, limits):
    """Share the needed absorption (m² sabins) between the items in proportion to the ML mix,
    never above each item's area limit. Returns (areas, shortfall in m² sabins)."""
    areas = {t: 0.0 for t in weights}
    open_items = {t for t in weights if weights[t] > 0 and limits[t] > 0}
    remaining = needed
    while remaining > 1e-6 and open_items:
        total_w = sum(weights[t] for t in open_items)
        spill = 0.0
        for t in list(open_items):
            share = remaining * weights[t] / total_w          # sabins for this item
            new_area = areas[t] + share / COEF[t]
            if new_area >= limits[t]:
                spill += (new_area - limits[t]) * COEF[t]
                areas[t] = limits[t]
                open_items.discard(t)
            else:
                areas[t] = new_area
        remaining = spill
    return areas, max(0.0, remaining)


st.title("Room acoustic recommendation engine")
MODES = ["Recommend treatment", "Check an existing treatment"]
mode = st.sidebar.radio("What do you want to do?", MODES,
                        help="Recommend: the app designs the treatment. Check: you enter a treatment that is "
                             "already installed (or planned, or temporary) and the app predicts its result.")
checking = mode == MODES[1]
st.caption("Check mode: you enter the installed treatment; the app predicts RT60, C50, D50 and STI with Sabine, "
           "Barron's revised theory and the STI model, and compares with your after-treatment measurement."
           if checking else
           "ML predicts the treatment mix; the measured RT60 sets the quantities (Sabine); "
           "C50/C80/D50 from Barron's revised theory, STI from RT and background noise.")

try:
    models = load_models()
except Exception as e:  # missing files, version mismatch, etc.
    st.error(f"Could not load models from '{MODEL_DIR}/': {e}\n\nRun `python train_all_targets.py` first.")
    st.stop()

opts = category_options()
left, right = st.sidebar, st.container()  # inputs in sidebar, results in main area

with left:
    st.subheader("Room")
    L = st.number_input("Length (m)", 2.0, 150.0, 7.9, 0.1)
    W = st.number_input("Width (m)", 2.0, 150.0, 8.0, 0.1)
    H = st.number_input("Height (m)", 2.0, 30.0, 4.9, 0.1)

    st.subheader("Windows")
    n_win = int(st.number_input("Number of windows", 0, 100, 4, 1,
                                help="Count every window in the hall (0 if there are none)."))
    if n_win > 0:
        win_w = st.number_input("Width of one window (m)", 0.2, 20.0, 1.5, 0.1,
                                help="If windows differ, use the average size.")
        win_h = st.number_input("Height of one window (m)", 0.2, 10.0, 1.5, 0.1)
        n_curt = int(st.number_input("How many windows have curtains", 0, n_win, 0, 1))
    else:
        win_w = win_h = 0.0
        n_curt = 0
    wall_total = 2 * (L + W) * H
    window_area = n_win * win_w * win_h
    window_ratio = min(0.6, window_area / wall_total)          # share of the wall area that is glass
    curtain_coverage = n_curt / n_win if n_win else 0.0        # share of the windows with curtains
    st.caption(f"Total window area {window_area:.1f} m² = {100 * window_area / wall_total:.0f}% of the walls; "
               f"curtains on {100 * curtain_coverage:.0f}% of the windows.")
    if window_area / wall_total > 0.6:
        st.warning("Windows cover more than 60% of the walls - check the numbers (the model uses at most 60%).")

    st.subheader("Materials")
    cat_vals = {}
    for c in CATS:
        if c in opts:
            idx = opts[c].index(DEFAULTS[c]) if DEFAULTS.get(c) in opts[c] else 0
            cat_vals[c] = st.selectbox(c.replace("_", " ").capitalize(), opts[c], index=idx)
        else:
            cat_vals[c] = st.text_input(c.replace("_", " ").capitalize())
    if n_win == 0:
        cat_vals["window_type"] = "none"          # no windows: glass type and curtains don't matter
    if n_curt == 0:
        cat_vals["curtain_type"] = "none"

    st.subheader("Acoustic goal")
    uc = cat_vals["use_case"]
    din_target = round(din18041_target(uc, L * W * H), 2) if uc in DIN_18041_GROUP else 0.7
    din_group = DIN_18041_GROUP.get(uc, ("-",))[0]
    st.info(f"**DIN 18041 target: {din_target:.2f} s**  \n"
            f"{uc} → group {din_group}, volume {L * W * H:,.0f} m³ (80% occupied). "
            "Updates automatically when you change the use case or the dimensions.")
    custom = st.checkbox("Use my own target instead", value=False,
                         help="Tick to type your own target; it will not be reset when you change the room.")
    if custom:
        target = st.number_input("Custom target RT60 at 80% occupancy (s)", 0.2, 4.0, 0.70, 0.05,
                                 key="custom_target")
    else:
        target = din_target
    est_mid, est_low = estimate_rt60(L, W, H, window_ratio, curtain_coverage, **cat_vals)
    estimated = st.checkbox("I haven't measured yet - estimate RT60 from the materials", value=False,
                            help="Sabine with textbook absorption coefficients. Only an estimate: real "
                                 "materials often differ by ±25% or more, so measure when you can.")
    if estimated:
        rt_before, rt_before_low = round(est_mid, 2), round(est_low, 2)
        st.warning(f"**Estimated** empty-room RT60: **{rt_before:.2f} s** (mid), **{rt_before_low:.2f} s** "
                   "(125 Hz). Not a measurement - results are approximate.")
    else:
        rt_before = st.number_input("Measured empty-room RT60 (s)", 0.2, 10.0, 1.80, 0.05,
                                    help="You measure this with REW in the empty hall: average of the "
                                         "500 Hz and 1 kHz bands (T20/T30). 1.80 is only a placeholder.")
        rt_before_low = st.number_input("Measured empty-room RT60 at 125 Hz (s)", 0.2, 15.0, rt_before, 0.05,
                                        help="Same REW measurement, 125 Hz band. Decides the bass traps. "
                                             "Starts as a copy of the mid value - replace it.")
        st.caption(f"For comparison, the materials alone predict {est_mid:.2f} s (mid) and "
                   f"{est_low:.2f} s (125 Hz).")
    k_default = round(OCCUPANCY_ABS_PER_M2.get(cat_vals["use_case"], 0.35)
                      * OCC_FACTOR_BY_FURNITURE.get(cat_vals["furniture_type"], 1.0), 2)
    k = st.number_input("Occupancy absorption at 100% (m² per m² floor)", 0.0, 1.0, k_default, 0.05,
                        help="Not measured: a textbook value. Extra absorption the audience adds per m² of "
                             "floor when the hall is full. Set automatically from the use case and seat type.")
    occ_base = OCCUPANCY_ABS_PER_M2.get(cat_vals["use_case"], 0.35)
    occ_fac = OCC_FACTOR_BY_FURNITURE.get(cat_vals["furniture_type"], 1.0)
    st.caption(f"k = {occ_base:.2f} ({cat_vals['use_case']}) × {occ_fac:g} ({cat_vals['furniture_type']}) "
               f"= {k_default:.2f} per m² floor. For this room: {k:.2f} × {L * W:.0f} m² floor = "
               f"{k * L * W:.1f} m² sabins added at 100% occupancy.")

    def frame_for(stage_idx):
        stage = lo.STAGE_OPTIONS[stage_idx]
        if L < W:                                  # room_frame assumes L is the long side
            stage = lo.STAGE_OPTIONS[1 - stage_idx]
        return stage, *lo.room_frame(L, W, stage)

    st.subheader("Stage & sound source")
    set_stage = st.checkbox("Set the stage and sound system (optional)", value=False,
                            help="Leave it off and the app assumes a lecturer speaking without a PA "
                                 "(60 dBA at 1 m) from the short wall. It only changes C50, D50, STI and "
                                 "the layout, not the RT60 or the amount of treatment.")
    if set_stage:
        stage_labels = [f"On a {min(L, W):.1f} m wall → seats go {max(L, W):.1f} m back",
                        f"On a {max(L, W):.1f} m wall → seats go {min(L, W):.1f} m back"]
        stage_idx = st.selectbox("Which wall is the stage (or lecturer) on?", [0, 1],
                                 format_func=lambda i: stage_labels[i],
                                 help="Stand at the stage and look at the audience. The wall behind you is the "
                                      "stage wall. Usually it's a short wall, so the hall is long and deep.")
        stage, D, B = frame_for(stage_idx)
        src_kind = st.selectbox("Sound source", list(lo.SOURCE_TYPES),
                                help="Directivity Q: voice 2, point speakers 6, column/line array 15, ceiling speakers 4.")
        is_pa = lo.SOURCE_TYPES[src_kind]["pa"]
        if is_pa:
            n_spk = int(st.number_input("Number of speakers", 1, 40,
                                        lo.default_speaker_count(src_kind, D, B, H), 1,
                                        help="Point/column speakers: 2 at the stage; extra ones become delay "
                                             "speakers on the side walls. Ceiling: spread over the audience."))
            level_mode = ("pa", st.number_input("PA speech level at the listeners (dBA)", 50.0, 90.0, 68.0, 1.0,
                                                help="What the system is set to deliver; 65-70 dBA is typical."))
        else:
            n_spk = 1
            level_mode = ("voice", st.number_input("Lecturer voice level at 1 m (dBA)", 45.0, 80.0, 60.0, 1.0,
                                                   help="Normal voice about 60 dBA, raised about 66 (ISO 9921)."))
    else:
        stage_idx = 0
        stage, D, B = frame_for(stage_idx)
        src_kind, n_spk, is_pa = "Lecturer voice (no PA)", 1, False
        level_mode = ("voice", 60.0)
        st.caption("Assumed: lecturer voice (no PA), 60 dBA at 1 m, from the short wall.")

    st.subheader("Noise & speech clarity")
    noise_dba = st.number_input("Background noise, empty room (dBA)", 20.0, 80.0, 40.0, 1.0,
                                help="Measure with an SPL meter, A-weighted, with the AC/projector on.")
    have_meas = st.checkbox("I measured C50 / STI (REW)", value=False,
                            help="Empty room, average of the mic positions in the rear rows.")
    meas_c50 = meas_sti = None
    if have_meas:
        meas_c50 = st.number_input("Measured C50, empty room (dB)", -20.0, 20.0, 0.0, 0.1, key="meas_c50")
        meas_sti = st.number_input("Measured STI, empty room", 0.0, 1.0, 0.50, 0.01, key="meas_sti")
    coef = dict(COEF)                        # absorption per m² (per unit for bass traps), mid band
    installed, meas_after = None, None
    if checking:
        st.subheader("Installed treatment")
        installed = {
            "absorptive_panels_m2": st.number_input("Wall panels (m²)", 0.0, 2000.0, 15.0, 0.5),
            "ceiling_clouds_m2": st.number_input("Ceiling clouds / absorbent ceiling (m²)", 0.0, 5000.0, 10.0, 0.5),
            "acoustic_curtains_m2": st.number_input("Curtains (m²)", 0.0, 2000.0, 0.0, 0.5),
            "bass_traps_units": int(st.number_input("Bass traps (count)", 0, 100, 0, 1)),
            "diffusers_m2": st.number_input("Diffusers (m²)", 0.0, 2000.0, 0.0, 0.5,
                                            help="Diffusers scatter sound; they add almost no absorption."),
        }
        with st.expander("Absorption of the products (optional)"):
            st.caption("Mid-frequency (500 Hz–1 kHz) values. Defaults are the app's typical products; "
                       "replace them with the datasheet or paper values if you know them.")
            coef["absorptive_panels_m2"] = st.number_input("Panel α", 0.05, 1.2, PANEL_ABS[0], 0.05)
            coef["ceiling_clouds_m2"] = st.number_input("Cloud / ceiling α", 0.05, 1.2, CLOUD_ABS[0], 0.05)
            coef["acoustic_curtains_m2"] = st.number_input("Curtain α", 0.05, 1.2, CURTAIN_TREAT_ABS[0], 0.05)
            coef["bass_traps_units"] = st.number_input("Bass trap (m² sabins each)", 0.1, 5.0,
                                                       BASS_TRAP_SABINS[0], 0.1)
        has_after = st.checkbox("I measured the RT60 after treatment", value=False,
                                help="Empty room, same method as before (REW, mean of 500 Hz and 1 kHz).")
        if has_after:
            meas_after = st.number_input("Measured empty-room RT60 after treatment (s)", 0.1, 10.0, 0.60, 0.01)
    if st.button(MODES[1].replace("an existing", "this").capitalize() if checking else MODES[0]):
        st.session_state["show_results"] = True   # keep results; they update live as inputs change
    go = st.session_state.get("show_results", False)

with right:
    if not go:
        st.info("Enter the room and press " + ("Check this treatment." if checking else "Recommend treatment."))
        st.stop()

    V, F = L * W * H, L * W
    problems = range_problems(L, W, H, cat_vals["use_case"])
    if problems and not checking:   # the range only limits the ML; check mode uses physics alone
        st.error("**Outside the model's valid range** - the model was not trained on rooms like this, "
                 "so the treatment mix is not reliable:\n\n- " + "\n- ".join(problems))
    A0 = 0.161 * V / rt_before
    A_design = A0 + DESIGN_OCCUPANCY * k * F          # DIN 18041 reference state: 80% occupied
    needed = max(0.0, 0.161 * V / target - A_design)

    if not checking:
        room = pd.DataFrame([{"length_m": L, "width_m": W, "height_m": H,
                              "window_ratio": window_ratio, "curtain_coverage": curtain_coverage,
                              "rt60_empty_s": rt_before, "rt60_125_empty_s": rt_before_low, **cat_vals}])
        X = build_features(room)   # same features as training (generate.py)

        # 1) ML: treatment mix
        ml = {t: max(0.0, float(m.predict(X)[0])) for t, m in models.items()}
        ml["bass_traps_units"] = int(np.clip(round(ml["bass_traps_units"]), 0, 16))  # same cap as generate.py

        # 2) Calibrate quantities to the measured RT60, within physical area limits
        wall_area = 2 * (L + W) * H
        window_area = wall_area * window_ratio
        limits = {
            "absorptive_panels_m2": 0.45 * (wall_area - window_area),   # max 45% of the solid walls
            "ceiling_clouds_m2": 0.0 if cat_vals["ceiling_type"] in ABSORPTIVE_CEILINGS else 0.40 * F,
            "acoustic_curtains_m2": 1.2 * window_area,                  # pleated curtains over the windows
        }
        rec = dict(ml)
        fixed_sabins = COEF["bass_traps_units"] * ml["bass_traps_units"]
        ml_sabins = {t: COEF[t] * ml[t] for t in SCALABLE}
        scale = (max(0.0, needed - fixed_sabins) / sum(ml_sabins.values())) if sum(ml_sabins.values()) > 0 else 0.0
        if needed == 0:
            rec.update({t: 0.0 for t in SCALABLE})
            st.success("Measured RT60 already meets the target - no absorption needed.")
            shortfall = 0.0
        else:
            weights = ml_sabins if sum(ml_sabins.values()) > 0 else \
                {"absorptive_panels_m2": 0.65, "ceiling_clouds_m2": 0.35, "acoustic_curtains_m2": 0.0}
            areas, shortfall = distribute(max(0.0, needed - fixed_sabins), weights, limits)
            rec.update(areas)

        st.subheader("Recommended treatment (calibrated to measured RT60)")
        st.caption(f"Target used: {target:.2f} s at 80% occupancy "
                   f"({'your own value' if custom else f'DIN 18041 group {din_group}'}).")
        cols = st.columns(5)
        labels = ["Panels (m²)", "Clouds (m²)", "Curtains (m²)", "Bass traps", "Diffusers (m²)"]
        for col, t, lab in zip(cols, TARGETS, labels):
            val = f"{rec[t]:.0f}" if t == "bass_traps_units" else f"{rec[t]:.1f}"
            delta = None if t not in SCALABLE else f"ML raw {ml[t]:.1f}"
            col.metric(lab, val, delta, delta_color="off")
        st.caption(f"Missing absorption from measurement: {needed:.1f} m² sabins · "
                   f"ML mix provided {added_sabins(ml):.1f} · scale factor {scale:.2f} · "
                   f"area limits: panels {limits['absorptive_panels_m2']:.0f} m², "
                   f"clouds {limits['ceiling_clouds_m2']:.0f} m², curtains {limits['acoustic_curtains_m2']:.0f} m²")
        capped = [lab for t, lab in zip(SCALABLE, labels) if limits[t] > 0 and rec[t] >= limits[t] - 0.05]
        if capped:
            st.info("Reached the area limit: " + ", ".join(capped) + ". The rest was moved to the other items.")
        if shortfall > 0.5:
            st.warning(f"Even with every surface at its limit, {shortfall:.0f} m² sabins are still missing. "
                       "The target can't be reached with these treatment types - consider a higher-absorption "
                       "ceiling (acoustic tiles), upholstered seats, or a less strict target.")
        if needed > 0 and scale > 0 and not (1 / 3 <= scale <= 3):
            st.warning("The model and the measurement disagree a lot (scale factor far from 1). "
                       "Check the materials you entered, or re-measure the RT60.")

    else:
        rec = {t: float(installed[t]) for t in TARGETS}
        st.subheader("Installed treatment (as entered)")
        cols = st.columns(5)
        labels = ["Panels (m²)", "Clouds (m²)", "Curtains (m²)", "Bass traps", "Diffusers (m²)"]
        for col, t, lab in zip(cols, TARGETS, labels):
            col.metric(lab, f"{rec[t]:.0f}" if t == "bass_traps_units" else f"{rec[t]:.1f}")
        provided = added_sabins(rec, coef)
        st.caption(f"This treatment adds {provided:.1f} m² sabins (mid band). To reach the {target:.2f} s target at "
                   f"80% occupancy, {needed:.1f} m² sabins are needed"
                   + (f": this treatment is {provided / needed:.1f}× that." if needed > 0
                      else " (none: the room already meets it)."))

    # 3) Validation at several occupancy levels
    dA_treat = added_sabins(rec, coef)
    srcs = lo.sources(src_kind, n_spk, D, B, H)
    Q = lo.SOURCE_TYPES[src_kind]["Q"]
    seat_pts = lo.seats(D, B)
    rear_seat = seat_pts["Rear"]

    def sm(T, seat=rear_seat, noise=noise_dba):
        """Clarity at a seat for reverberation time T (stage, sources and noise from the sidebar)."""
        return lo.seat_metrics(T, V, srcs, Q, seat, noise, level_mode)

    S_room = 2 * (L * W + L * H + W * H)             # total inner surface
    A0_e = eyring_abs(V, S_room, rt_before)           # same measured RT60, read through Eyring
    rows = []
    for name, occ in [("0% (empty)", 0.0), ("50%", 0.5), ("80% (design)", DESIGN_OCCUPANCY), ("100%", 1.0)]:
        Ab = A0 + occ * k * F
        Aa = Ab + dA_treat
        Tb, Ta = sabine(V, Ab), sabine(V, Aa)
        Ta_e = eyring(V, S_room, A0_e + occ * k * F + dA_treat)
        rows.append({"Occupancy": name,
                     "RT60 before (s)": round(Tb, 2), "RT60 after (s)": round(Ta, 2),
                     "RT60 after, Eyring (s)": round(Ta_e, 2),
                     "C50 before (dB)": round(sm(Tb)["C50"], 1),
                     "C50 after (dB)": round(sm(Ta)["C50"], 1),
                     "C80 after (dB)": round(sm(Ta)["C80"], 1),
                     "D50 after": round(sm(Ta)["D50"], 2),
                     "STI before": round(sm(Tb)["STI"], 2),
                     "STI after": round(sm(Ta)["STI"], 2)})
    res = pd.DataFrame(rows)

    st.subheader("Validation")
    st.table(res.set_index("Occupancy").astype(str))
    after_empty = rows[0]["RT60 after (s)"]
    after_design = rows[2]["RT60 after (s)"]
    if after_design <= target + 0.01:
        st.success(f"Target met: {after_design:.2f} s <= {target:.2f} s at 80% occupancy (DIN 18041 state). "
                   f"Empty room after treatment: {after_empty:.2f} s.")
    else:
        st.warning(f"Target not met: {after_design:.2f} s > {target:.2f} s at 80% occupancy.")
    st.caption(f"C50, C80, D50 and STI are at the rear seat ({rear_seat[0]:.1f} m from the stage wall), "
               f"source: {src_kind} ({len(srcs)} × Q={Q:g}). STI includes {noise_dba:.0f} dBA background noise.")
    need_e = max(0.0, eyring_abs(V, S_room, target) - (A0_e + DESIGN_OCCUPANCY * k * F))
    st.caption(f"**Sabine vs Eyring:** to reach {target:.2f} s, Sabine says {needed:.1f} m² sabins are missing, "
               f"Eyring says {need_e:.1f}. The recommendation uses Sabine: in published before/after measurements "
               "of treated classrooms, Sabine predicted the treated RT60 within about 5%, while Eyring came out "
               "20–30% too short. Read the Eyring column as an optimistic lower bound, not the expected result.")

    # 3b) Uncertainty: how sure are these numbers?
    rng = np.random.default_rng(0)
    N = 2000
    rt_s = rt_before * (rng.lognormal(0, 0.25, N) if estimated else rng.normal(1, 0.05, N))
    A0_s = 0.161 * V / rt_s
    treat_s = sum(coef[t] * rec[t] * rng.lognormal(0, 0.15, N) for t in coef)
    k_s = k * rng.lognormal(0, 0.25, N)
    T80_s = 0.161 * V / (A0_s + DESIGN_OCCUPANCY * k_s * F + treat_s)
    T0_s = 0.161 * V / (A0_s + treat_s)
    q = lambda x: np.percentile(x, [5, 50, 95])
    t80, t0 = q(T80_s), q(T0_s)
    sti80 = [sm(t)["STI"] for t in t80[::-1]]            # longer RT60 -> lower STI
    st.subheader("How sure is this? (90% range)")
    st.table(pd.DataFrame([
        {"Result": "RT60 after, 80% occupied (s)", "Most likely": f"{t80[1]:.2f}",
         "90% range": f"{t80[0]:.2f} – {t80[2]:.2f}"},
        {"Result": "RT60 after, empty (s)", "Most likely": f"{t0[1]:.2f}",
         "90% range": f"{t0[0]:.2f} – {t0[2]:.2f}"},
        {"Result": "STI at the rear seat, 80% occupied", "Most likely": f"{sti80[1]:.2f}",
         "90% range": f"{sti80[0]:.2f} – {sti80[2]:.2f}"},
    ]).set_index("Result"))
    p_met = float(np.mean(T80_s <= target + 0.01))
    p_tol = float(np.mean(np.abs(T80_s / target - 1) <= 0.2))
    st.caption(f"Chance the RT60 meets the target: **{100 * p_met:.0f}%**. Chance it is within DIN 18041's "
               f"±20% tolerance: **{100 * p_tol:.0f}%**. Based on {N} random runs with: measured RT60 ±5% "
               f"{'(±25%: estimated from materials)' if estimated else ''}, treatment products' absorption ±15%, "
               "audience absorption ±25%.")
    if checking and meas_after is not None:
        lo_, mid_, hi_ = t0
        err = 100 * (mid_ - meas_after) / meas_after
        inside = lo_ <= meas_after <= hi_
        st.subheader("Prediction vs your measurement (empty room)")
        st.table(pd.DataFrame([{"": "RT60 after treatment (s)", "Measured": f"{meas_after:.2f}",
                                "Predicted (Sabine)": f"{mid_:.2f}", "Predicted 90% range": f"{lo_:.2f} – {hi_:.2f}",
                                "Eyring": f"{rows[0]['RT60 after, Eyring (s)']:.2f}", "Error": f"{err:+.0f}%"}])
                 .set_index(""))
        (st.success if inside else st.warning)(
            f"The measured {meas_after:.2f} s is {'inside' if inside else 'outside'} the predicted 90% range "
            f"({lo_:.2f}–{hi_:.2f} s); the prediction is {abs(err):.0f}% {'longer' if err > 0 else 'shorter'} "
            "than the measurement.")

    # 4) Speech / music clarity check: targets, measurement, and calibrated prediction
    speech_use = cat_vals["use_case"] in ("lecture_speech", "multipurpose")
    T0, T0a = rows[0]["RT60 before (s)"], rows[0]["RT60 after (s)"]   # empty room (what you measure)
    c50_b, c50_a = sm(T0)["C50"], sm(T0a)["C50"]
    sti_b, sti_a = sm(T0)["STI"], sm(T0a)["STI"]
    sti_a_quiet = sm(T0a, noise=None)["STI"]                            # same room, no noise
    c50_cal = None if meas_c50 is None else meas_c50 + (c50_a - c50_b)  # measured + predicted change
    sti_cal = None if meas_sti is None else float(np.clip(meas_sti + (sti_a - sti_b), 0, 1))
    to_d50 = lambda c: 1.0 / (1.0 + 10 ** (-c / 10.0))

    def status(value, ok):
        return "✅ OK" if ok(value) else "❌ below target"

    c50_final = c50_cal if c50_cal is not None else c50_a
    sti_final = sti_cal if sti_cal is not None else sti_a
    fmt = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    check = [
        {"Metric": "C50 (dB)", "Target": "≥ 0 (good ≥ +3)",
         "Measured before": fmt(meas_c50), "Theory before": fmt(c50_b), "Theory after": fmt(c50_a),
         "Calibrated after": fmt(c50_cal), "Status": status(c50_final, lambda v: v >= 0)},
        {"Metric": "D50", "Target": "≥ 0.50",
         "Measured before": fmt(None if meas_c50 is None else to_d50(meas_c50), 2),
         "Theory before": fmt(to_d50(c50_b), 2), "Theory after": fmt(to_d50(c50_a), 2),
         "Calibrated after": fmt(None if c50_cal is None else to_d50(c50_cal), 2),
         "Status": status(to_d50(c50_final), lambda v: v >= 0.5)},
        {"Metric": "STI", "Target": "≥ 0.60",
         "Measured before": fmt(meas_sti, 2), "Theory before": fmt(sti_b, 2), "Theory after": fmt(sti_a, 2),
         "Calibrated after": fmt(sti_cal, 2), "Status": status(sti_final, lambda v: v >= 0.6)},
    ]
    if not speech_use:
        c80_a = sm(T0a)["C80"]
        check.append({"Metric": "C80 (dB)", "Target": "-2 to +4 (music)", "Measured before": "-",
                      "Theory before": fmt(sm(T0)["C80"]), "Theory after": fmt(c80_a),
                      "Calibrated after": "-", "Status": status(c80_a, lambda v: -2 <= v <= 4)})
    st.subheader("Clarity check (empty room, rear seat)")
    st.table(pd.DataFrame(check).set_index("Metric"))
    seat_rows = []
    for name, seat in seat_pts.items():
        dist = min(math.dist((seat[0], seat[1], lo.EAR_Z), s_) for s_ in srcs)
        b_, a_ = sm(T0, seat), sm(T0a, seat)
        seat_rows.append({"Seat": name, "From stage wall (m)": f"{seat[0]:.1f}",
                          "Nearest source (m)": f"{dist:.1f}",
                          "Speech level (dBA)": f"{a_['Level']:.0f}",
                          "C50 before → after (dB)": f"{b_['C50']:.1f} → {a_['C50']:.1f}",
                          "STI before → after": f"{b_['STI']:.2f} → {a_['STI']:.2f}"})
    st.markdown("**Every reference seat (empty room)**")
    st.table(pd.DataFrame(seat_rows).set_index("Seat"))
    st.caption("Calibrated after = your measured value + the change the theory predicts. "
               "It keeps what is special about your hall (shape, reflections) that the theory doesn't see.")

    # 5) Diagnosis and placement advice
    advice = []
    if meas_c50 is not None and meas_c50 - c50_b < -2:
        advice.append(f"**Measured C50 is {c50_b - meas_c50:.1f} dB worse than theory.** Strong late reflections "
                      "or an echo, usually from the rear wall or parallel walls (flutter echo). "
                      "Put absorbers on the rear wall first, and stagger side-wall panels so parallel walls "
                      "don't face bare surfaces.")
    elif meas_c50 is not None and meas_c50 - c50_b > 2:
        advice.append(f"**Measured C50 is {meas_c50 - c50_b:.1f} dB better than theory.** Strong useful early "
                      "reflections - keep the front ceiling and the area around the lecturer reflective.")
    if meas_sti is not None and abs(meas_sti - sti_b) > 0.1:
        advice.append(f"**Measured STI differs from theory by {meas_sti - sti_b:+.2f}.** Check the background "
                      "noise and speech level you entered - STI depends strongly on them.")
    if speech_use and noise_dba > 35:
        advice.append(f"**Background noise {noise_dba:.0f} dBA is above the ~35 dBA recommended for teaching "
                      "rooms (ANSI S12.60 / BB93).** Treat the noise source: quieter AC settings or ducts, "
                      "sealed doors and windows. Absorption panels don't fix noise.")
    if sti_a < 0.6 <= sti_a_quiet:
        advice.append(f"**STI is limited by noise, not by reverberation**: {sti_a_quiet:.2f} without noise, "
                      f"{sti_a:.2f} with it. Reduce noise or use a microphone/PA to raise the speech level.")
    if speech_use and not is_pa and sti_a < 0.6 and D > 12:
        advice.append(f"**The hall is {D:.0f} m deep and has no PA.** A lecturer's voice is too weak at the rear. "
                      "Try the PA options in the sidebar - column/line arrays give the best rear-seat clarity, "
                      "ceiling speakers give the most even coverage.")
    if speech_use and c50_final < 0:
        advice.append("**C50 is still below 0 dB at the rear seats.** They will hear unclear speech. "
                      "Add absorption on the rear wall, keep a reflective panel above the lecturer to send "
                      "early sound to the back rows, or use a PA system for this size of hall.")
    for a in advice:
        st.warning(a)
    if not advice:
        st.success("No clarity problems found with these inputs.")

    st.subheader("Suggested layout for these quantities" if checking else "Where to put the treatment")
    if checking:
        st.caption("Where these amounts would work best. The prediction above uses only the total absorption, "
                   "so it does not depend on where the treatment actually is.")
    plan_rows, shapes = lo.placement_plan(rec, D, B, H, speech_use, srcs, seat_pts)
    names = {"front": f"Stage wall ({B:.1f} m)", "rear": f"Rear wall ({B:.1f} m)",
             "A": f"Side wall A ({D:.1f} m)", "B": f"Side wall B ({D:.1f} m)"}
    st.pyplot(lo.draw_plan(D, B, stage, srcs, seat_pts, shapes, names))
    st.table(pd.DataFrame(plan_rows))
    st.caption("Positions along a side wall are measured from the stage wall; positions on the rear wall from "
               "side wall A (the bottom wall in the plan). Panels are standard 1.2 m wide. First-reflection zones "
               "are worked out from the main source to the front and middle seats.")

    st.subheader("Decay curves: before, after and target")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state = st.radio("Show the room", ["80% occupied (design state)", "Empty (what you measure)"],
                     horizontal=True)
    r_ = rows[2] if state.startswith("80") else rows[0]
    T_b, T_a = r_["RT60 before (s)"], r_["RT60 after (s)"]
    tmax = max(T_b, target * 1.2) * 1.05
    t = np.linspace(0, tmax, 300)
    dec = lambda T: np.maximum(-60 * t / T, -65)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(t, dec(0.8 * target), dec(1.2 * target), color="#2a9d8f", alpha=0.15,
                    label=f"DIN 18041 tolerance (±20%: {0.8 * target:.2f}–{1.2 * target:.2f} s)")
    ax.plot(t, dec(T_b), color="#9a9a9a", lw=1.3, label=f"Before treatment {T_b:.2f} s")
    ax.plot(t, dec(T_a), color="#d1495b", lw=3.2, label=f"After treatment {T_a:.2f} s")
    ax.plot(t, dec(target), color="#1d5c55", lw=1.8, ls=(0, (2, 2)), zorder=5,
            label=f"Target (optimal) {target:.2f} s")          # drawn on top so it stays visible
    for T, c in ((T_b, "#9a9a9a"), (T_a, "#d1495b"), (target, "#2a9d8f")):
        if T <= tmax:
            ax.plot(T, -60, "o", color=c, ms=6)
    ax.axhline(-60, color="#333", lw=0.8, ls="--")
    ax.text(tmax * 0.995, -58.5, "−60 dB: the RT60 is where each line crosses", ha="right", fontsize=8)
    ax.set_xlim(0, tmax)
    ax.set_ylim(-65, 2)
    ax.set_xlabel("Time after the sound stops (s)")
    ax.set_ylabel("Sound level (dB)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    gap_b, gap_a = T_b / target - 1, T_a / target - 1
    st.caption(f"Before, the sound takes {T_b:.2f} s to die away ({100 * gap_b:+.0f}% from the target); after "
               f"treatment {T_a:.2f} s ({100 * gap_a:+.0f}%). The bold line should sit on or inside the green band. "
               + ("" if state.startswith("80") else "The target applies to the occupied room, so the empty room "
                  "naturally stays above it."))

    st.subheader("RT60 vs occupancy")
    occ_pct = [0, 50, 80, 100]
    fig2, ax2 = plt.subplots(figsize=(9, 3.6))
    ax2.axhspan(0.8 * target, 1.2 * target, color="#2a9d8f", alpha=0.15, label="DIN 18041 tolerance (±20%)")
    ax2.axhline(target, color="#2a9d8f", lw=2, ls=":", label=f"Target {target:.2f} s")
    ax2.plot(occ_pct, [r["RT60 before (s)"] for r in rows], "o-", color="#9a9a9a", lw=1.3, label="Before")
    ax2.plot(occ_pct, [r["RT60 after (s)"] for r in rows], "s-", color="#d1495b", lw=3, label="After (Sabine)")
    ax2.plot(occ_pct, [r["RT60 after, Eyring (s)"] for r in rows], "^--", color="#5b8def", lw=1.5,
             label="After (Eyring)")
    ax2.axvline(80, color="#333", lw=0.8, ls="--")
    ax2.text(80.8, ax2.get_ylim()[1] * 0.97, "design state", fontsize=8, va="top")
    ax2.set_xticks(occ_pct)
    ax2.set_xticklabels(["Empty", "50%", "80%", "100%"])
    ax2.set_xlabel("Occupancy")
    ax2.set_ylabel("RT60 (s)")
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="upper right")
    fig2.tight_layout()
    st.pyplot(fig2)

    out = pd.concat([pd.DataFrame([{**{f"rec_{t}": round(rec[t], 2) for t in TARGETS}}]), res], axis=1)
    st.download_button("Download result (CSV)", out.to_csv(index=False), "acoustic_result.csv")
