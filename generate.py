import numpy as np
import pandas as pd

# =====================================================================
# معاملات امتصاص صوتي اسمية (nominal) لنطاقين:
#   mid = متوسط نطاق الكلام 500Hz-1kHz
#   low = 125Hz (علشان نقرر الـ bass traps بالحساب مش بقاعدة ثابتة)
# الصيغة: {material: (alpha_mid, alpha_125)}
# =====================================================================
FLOOR_ABS = {
    "concrete": (0.02, 0.01),
    "tile_marble": (0.02, 0.01),
    "wood": (0.08, 0.15),
    "carpet": (0.25, 0.08),
}

WALL_ABS = {
    "plaster_painted": (0.04, 0.01),
    "exposed_concrete": (0.03, 0.01),
    "drywall": (0.06, 0.29),       # الجبس بورد على هيكل بيمتص الترددات المنخفضة
    "wood_paneling": (0.15, 0.28),
    "glass_curtain_wall": (0.03, 0.18),  # واجهات زجاج كبيرة
}

CEILING_ABS = {
    "concrete": (0.02, 0.01),
    "drywall": (0.06, 0.29),
    "acoustic_tiles": (0.65, 0.45),
    "exposed_truss": (0.10, 0.10),
    "perforated_gypsum": (0.70, 0.45),  # جبس مخرّم + صوف صخري
}

WINDOW_ABS = {
    "none": (0.0, 0.0),
    "single_glass": (0.05, 0.35),  # الزجاج المفرد بيهتز ويمتص الـ low
    "double_glass": (0.04, 0.15),
}

CURTAIN_ABS = {
    "none": (0.0, 0.0),
    "light_fabric": (0.15, 0.03),
    "medium_curtain": (0.35, 0.07),
    "heavy_velour": (0.60, 0.14),
}

FURNITURE_ABS = {  # لكل م² أرضية
    "minimal": (0.05, 0.02),
    "office_desks": (0.12, 0.05),
    "fabric_seating": (0.28, 0.20),
    "leather_seating": (0.14, 0.10),
    "upholstered_auditorium_seats": (0.50, 0.35),  # كراسي مسرح منجدة (بتمتص حتى وهي فاضية)
}

# الكراسي المنجدة بتمتص كتير وهي فاضية، فالفرق لما الناس تقعد أقل
OCC_FACTOR_BY_FURNITURE = {"upholstered_auditorium_seats": 0.5}

# سقف أصلاً ماص: مفيش clouds
ABSORPTIVE_CEILINGS = {"acoustic_tiles", "perforated_gypsum"}

# =====================================================================
# النطاق الصالح للموديل (scope) لكل استخدام: الحجم م³ والارتفاع م
# الأبعاد بتتولد منها: الحجم log-uniform، والطول/العرض بين 1.0 و 2.0
# =====================================================================
VALID_RANGES = {
    "lecture_speech":   {"volume": (150, 6000),   "height": (3.0, 9.0)},
    "multipurpose":     {"volume": (300, 10000),  "height": (3.5, 12.0)},
    "music_rehearsal":  {"volume": (300, 8000),   "height": (4.0, 12.0)},
    "performance_hall": {"volume": (1000, 15000), "height": (6.0, 18.0)},
}
ASPECT_RATIO_RANGE = (1.0, 2.0)  # length / width
MIN_WIDTH = 4.0

# =====================================================================
# الـ target RT60 حسب DIN 18041:2016 (room group A) — بيزيد مع الحجم
#   T_soll = a · log10(V) + b   (للحالة المشغولة 80%، نطاق 500Hz-1kHz)
#   A1 Music:                     0.45·lgV + 0.07
#   A2 Speech/Presentation:       0.37·lgV − 0.14
#   A3 Education/Communication:   0.32·lgV − 0.17
# قاعات المحاضرات = A3 (تعليم)، الـ multipurpose = A2،
# الموسيقى والعروض = معادلة A1 (لقاعات العروض دي امتداد للمعادلة بره نطاقها الأصلي،
# وبتدي 1.4–1.95 s اللي متوافق مع القيم المعروفة لقاعات الحفلات)
# =====================================================================
DIN_18041_GROUP = {
    "lecture_speech": ("A3", 0.32, -0.17),
    "multipurpose": ("A2", 0.37, -0.14),
    "music_rehearsal": ("A1", 0.45, 0.07),
    "performance_hall": ("A1", 0.45, 0.07),
}
USE_CASE_TARGET_RT60 = DIN_18041_GROUP  # للتوافق مع الكود القديم (أسماء الاستخدامات)

# الحالة المرجعية للتصميم في DIN 18041 = 80% إشغال
DESIGN_OCCUPANCY = 0.80


def din18041_target(use_case: str, volume: float) -> float:
    """Target RT60 (s) at 80% occupancy, DIN 18041 room group A."""
    _, a, b = DIN_18041_GROUP[use_case]
    return max(0.3, a * np.log10(volume) + b)


# امتصاص الحضور الإضافي لكل م² أرضية عند الإشغال الكامل (mid). الـ 125Hz تقريباً 55% منه
OCCUPANCY_ABS_PER_M2 = {
    "lecture_speech": 0.35,
    "music_rehearsal": 0.20,
    "performance_hall": 0.40,
    "multipurpose": 0.30,
}
OCC_LOW_RATIO = 0.55

# المسموح للـ RT عند 125Hz = target × النسبة دي
# للكلام DIN 18041 بيسمح لحد ~1.45× عند 125Hz، للموسيقى bass ratio ~1.2 (دفء)
LOW_FREQ_RT_ALLOWANCE = {
    "lecture_speech": 1.45,
    "multipurpose": 1.30,
    "music_rehearsal": 1.20,
    "performance_hall": 1.20,
}

# حد عملي لعدد الـ bass traps: حوالي وحدة لكل 100 م³ (مساحة الأركان محدودة)
# أكتر من كده الأنسب membrane/Helmholtz absorbers مش traps في الأركان
BASS_TRAPS_PER_M3 = 1 / 100.0
BASS_TRAPS_MIN_CAP, BASS_TRAPS_MAX_CAP = 2, 16

# معاملات المعالجة (mid, 125Hz) — نفس القيم المستخدمة في الـ validation بعد كده
PANEL_ABS = (0.85, 0.30)        # لوح 50mm porous
CLOUD_ABS = (0.90, 0.35)        # cloud معلق بفراغ هوا
CURTAIN_TREAT_ABS = (0.55, 0.10)
BASS_TRAP_SABINS = (1.20, 1.50)  # لكل وحدة ركنية (m² sabins)

# انحراف معاملات الامتصاص الحقيقية عن القيم الاسمية (الخامة الفعلية ≠ قيمة الكتاب)
COEF_UNCERTAINTY_SIGMA = 0.25


def c_index_barron(rt: float, volume: float, r: float, t_ms: float) -> float:
    """C50 / C80 بالـ Barron revised theory (direct + early / late)."""
    rt = max(rt, 0.1)
    direct = 100.0 / r ** 2
    reflected = (31200.0 * rt / volume) * np.exp(-0.04 * r / rt)
    k = 13.82 * (t_ms / 1000.0) / rt
    early = reflected * (1.0 - np.exp(-k))
    late = reflected * np.exp(-k)
    return 10.0 * np.log10((direct + early) / late)


def d50_barron(rt: float, volume: float, r: float) -> float:
    c50 = c_index_barron(rt, volume, r, 50)
    return 1.0 / (1.0 + 10 ** (-c50 / 10.0))


def sti_from_rt(rt: float, snr_db: float = None) -> float:
    """STI تقريبي (Houtgast & Steeneken). من غير snr_db = reverberation بس.
    مع snr_db (مستوى الكلام − الدوشة، dB) الدوشة بتقلل الـ modulation كمان."""
    f_mod = np.array([0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0, 10.0, 12.5])
    m = 1.0 / np.sqrt(1.0 + (2.0 * np.pi * f_mod * rt / 13.8) ** 2)
    if snr_db is not None:
        m = m / (1.0 + 10 ** (-snr_db / 10.0))
    snr_app = np.clip(10.0 * np.log10(m / (1.0 - m)), -15.0, 15.0)
    return float(np.mean((snr_app + 15.0) / 30.0))


def estimate_rt60(L, W, H, window_ratio, curtain_coverage, floor_type, wall_type, ceiling_type,
                  window_type, curtain_type, furniture_type, **_):
    """Empty-room RT60 (mid, 125 Hz) from the nominal (book) absorption coefficients - Sabine.
    Same surfaces as the dataset generator, without the random deviation. An estimate, not a measurement."""
    floor = L * W
    wall = 2.0 * (L + W) * H
    window = wall * window_ratio
    curtain = window * curtain_coverage if curtain_type != "none" else 0.0
    surfaces = [
        (floor, FLOOR_ABS[floor_type]),
        (max(0.0, wall - window), WALL_ABS[wall_type]),
        (floor, CEILING_ABS[ceiling_type]),
        (max(0.0, window - curtain), WINDOW_ABS[window_type]),
        (curtain, CURTAIN_ABS[curtain_type]),
        (floor, FURNITURE_ABS[furniture_type]),
    ]
    V = L * W * H
    a_mid = max(0.5, sum(s * a[0] for s, a in surfaces))
    a_low = max(0.5, sum(s * a[1] for s, a in surfaces))
    return 0.161 * V / a_mid, 0.161 * V / a_low


def generate_room_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    use_cases = list(USE_CASE_TARGET_RT60.keys())
    floors = list(FLOOR_ABS.keys())
    walls = list(WALL_ABS.keys())
    ceilings = list(CEILING_ABS.keys())
    windows = list(WINDOW_ABS.keys())
    curtains = list(CURTAIN_ABS.keys())
    furniture_types = list(FURNITURE_ABS.keys())

    def true_coef(nominal):
        """المعامل الحقيقي للأوضة دي = الاسمي × انحراف عشوائي. الموديل مش بيشوفه."""
        f = rng.lognormal(0.0, COEF_UNCERTAINTY_SIGMA)
        return tuple(min(0.95, a * f) for a in nominal)

    for idx in range(n_samples):
        use_case = rng.choice(use_cases)

        # الحجم log-uniform علشان الأوض الصغيرة والكبيرة يبقوا متغطيين بالتساوي
        vr, hr = VALID_RANGES[use_case]["volume"], VALID_RANGES[use_case]["height"]
        while True:
            volume = float(np.exp(rng.uniform(np.log(vr[0]), np.log(vr[1]))))
            # القاعات الأكبر غالباً أعلى: الارتفاع حوالين الجذر التكعيبي مع عشوائية، جوه النطاق
            height = float(np.clip(rng.normal(0.55 * volume ** (1 / 3), 0.8), hr[0], hr[1]))
            ratio = rng.uniform(*ASPECT_RATIO_RANGE)
            width = float(np.sqrt(volume / height / ratio))
            length = ratio * width
            if width >= MIN_WIDTH:
                break

        volume = length * width * height
        floor_area = length * width
        ceiling_area = length * width
        total_wall_area = 2.0 * (length + width) * height

        floor_type = rng.choice(floors)
        wall_type = rng.choice(walls)
        ceiling_type = rng.choice(ceilings)
        window_type = rng.choice(windows)

        if window_type == "none":
            window_ratio = 0.0
            curtain_type = "none"
            curtain_coverage = 0.0
        else:
            window_ratio = float(rng.uniform(0.05, 0.35))
            curtain_type = rng.choice(curtains)
            curtain_coverage = float(rng.uniform(0.0, 1.0)) if curtain_type != "none" else 0.0

        furniture_type = rng.choice(furniture_types)

        window_area = total_wall_area * window_ratio
        curtain_area = window_area * curtain_coverage
        effective_window_area = max(0.0, window_area - curtain_area)
        net_wall_area = max(0.0, total_wall_area - window_area)

        # ---------- الامتصاص الفعلي للأوضة الفاضية (mid, low) ----------
        surfaces = [
            (floor_area, true_coef(FLOOR_ABS[floor_type])),
            (net_wall_area, true_coef(WALL_ABS[wall_type])),
            (ceiling_area, true_coef(CEILING_ABS[ceiling_type])),
            (effective_window_area, true_coef(WINDOW_ABS[window_type])),
            (curtain_area, true_coef(CURTAIN_ABS[curtain_type])),
            (floor_area, true_coef(FURNITURE_ABS[furniture_type])),
        ]
        abs_empty = max(0.5, sum(s * a[0] for s, a in surfaces))
        abs_empty_low = max(0.5, sum(s * a[1] for s, a in surfaces))

        occ_per_m2 = (OCCUPANCY_ABS_PER_M2[use_case] * OCC_FACTOR_BY_FURNITURE.get(furniture_type, 1.0)
                      * rng.lognormal(0.0, 0.15))
        max_people_abs = floor_area * occ_per_m2
        max_people_abs_low = max_people_abs * OCC_LOW_RATIO

        rt60_empty_s = 0.161 * volume / abs_empty
        rt60_50pct_s = 0.161 * volume / (abs_empty + 0.50 * max_people_abs)
        rt60_100pct_s = 0.161 * volume / (abs_empty + 1.00 * max_people_abs)
        rt60_125_empty_s = 0.161 * volume / abs_empty_low

        rt60_target_s = din18041_target(use_case, volume)

        # ---------- مؤشرات الوضوح (حالة قبل المعالجة، أوضة فاضية) ----------
        # المستمع المرجعي في نص-آخر القاعة على بعد 0.6 من الطول
        r_listener = max(2.0, 0.6 * length)
        c50_est_db = round(c_index_barron(rt60_empty_s, volume, r_listener, 50), 2)
        c80_est_db = round(c_index_barron(rt60_empty_s, volume, r_listener, 80), 2)
        d50_est = round(d50_barron(rt60_empty_s, volume, r_listener), 3)
        sti_est = round(sti_from_rt(rt60_empty_s), 2)

        # ---------- تصميم المعالجة (الحالة المرجعية لـ DIN 18041: إشغال 80%) ----------
        abs_design = abs_empty + DESIGN_OCCUPANCY * max_people_abs
        abs_design_low = abs_empty_low + DESIGN_OCCUPANCY * max_people_abs_low
        needed = max(0.0, 0.161 * volume / rt60_target_s - abs_design)

        # 1) الستاير الأول لو الشبابيك مكشوفة أو الستارة خفيفة
        if window_type != "none" and curtain_type in ["none", "light_fabric"] and needed > 0:
            acoustic_curtains_m2 = window_area * 1.2
        else:
            acoustic_curtains_m2 = 0.0
        remaining = max(0.0, needed - acoustic_curtains_m2 * CURTAIN_TREAT_ABS[0])

        # 2) الباقي يتقسم 65% panels و 35% clouds
        panels = min(net_wall_area * 0.45, remaining * 0.65 / PANEL_ABS[0])
        clouds = 0.0 if ceiling_type in ABSORPTIVE_CEILINGS else min(ceiling_area * 0.40, remaining * 0.35 / CLOUD_ABS[0])

        # 3) الـ bass traps من عجز الـ 125Hz بعد مساهمة المعالجة اللي فوق
        low_after = (abs_design_low + panels * PANEL_ABS[1] + clouds * CLOUD_ABS[1]
                     + acoustic_curtains_m2 * CURTAIN_TREAT_ABS[1])
        low_needed = 0.161 * volume / (rt60_target_s * LOW_FREQ_RT_ALLOWANCE[use_case])
        traps_cap = int(np.clip(round(volume * BASS_TRAPS_PER_M3), BASS_TRAPS_MIN_CAP, BASS_TRAPS_MAX_CAP))
        bass_traps_units = int(np.clip(np.ceil(max(0.0, low_needed - low_after) / BASS_TRAP_SABINS[1]), 0, traps_cap))

        # 4) الـ bass traps بتمتص mid كمان، فنقلل الـ panels بقيمتها علشان مانعديش الـ target
        panels = max(0.0, panels - bass_traps_units * BASS_TRAP_SABINS[0] / PANEL_ABS[0])

        absorptive_panels_m2 = round(panels, 2)
        ceiling_clouds_m2 = round(clouds, 2)
        acoustic_curtains_m2 = round(acoustic_curtains_m2, 2)

        # المشتتات: قاعدة تصميم للموسيقى/العروض (مش بتأثر على الـ RT)
        diffusers_m2 = round(
            min(net_wall_area * 0.25, volume * 0.03) if use_case in ["music_rehearsal", "performance_hall", "multipurpose"] else 0.0,
            2,
        )

        rows.append({
            "room_id": f"RM_{idx + 1:04d}",
            "length_m": round(float(length), 2),
            "width_m": round(float(width), 2),
            "height_m": round(float(height), 2),
            "volume_m3": round(float(volume), 2),
            "floor_type": floor_type,
            "wall_type": wall_type,
            "ceiling_type": ceiling_type,
            "window_type": window_type,
            "window_ratio": round(float(window_ratio), 2),
            "curtain_type": curtain_type,
            "curtain_coverage": round(float(curtain_coverage), 2),
            "furniture_type": furniture_type,
            "use_case": use_case,
            "rt60_empty_s": round(float(rt60_empty_s), 2),
            "rt60_50pct_s": round(float(rt60_50pct_s), 2),
            "rt60_100pct_s": round(float(rt60_100pct_s), 2),
            "rt60_125_empty_s": round(float(rt60_125_empty_s), 2),
            "rt60_target_s": round(float(rt60_target_s), 2),
            "c50_est_db": c50_est_db,
            "c80_est_db": c80_est_db,
            "d50_est": d50_est,
            "sti_est": sti_est,
            "absorptive_panels_m2": absorptive_panels_m2,
            "ceiling_clouds_m2": ceiling_clouds_m2,
            "acoustic_curtains_m2": acoustic_curtains_m2,
            "bass_traps_units": bass_traps_units,
            "diffusers_m2": diffusers_m2,
        })

    return pd.DataFrame(rows)


# =====================================================================
# الـ features اللي الموديل بيشوفها (مشتركة بين التدريب والـ app)
# الموديل بياخد وصف الأوضة + الـ RT60 المقاس (mid و 125Hz) + كميات فيزيائية محسوبة منهم
# =====================================================================
CATEGORICAL_FEATURES = ["floor_type", "wall_type", "ceiling_type", "window_type",
                        "curtain_type", "furniture_type", "use_case"]
NUMERIC_FEATURES = [
    "length_m", "width_m", "height_m", "volume_m3", "window_ratio", "curtain_coverage",
    "floor_area_m2", "wall_area_est_m2", "aspect_ratio_lw", "window_area_m2",
    "rt60_empty_s", "rt60_125_empty_s",          # measured (REW) in the real hall
    "rt60_target_s",                             # DIN 18041 target from volume + use case
    "abs_measured_m2", "abs_measured_low_m2",    # A0 = 0.161·V / RT60
    "abs_needed_est_m2", "abs_needed_low_est_m2",  # missing absorption at 80% occupancy
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Input: length/width/height, window_ratio, curtain_coverage, the 7 categories and the
    measured rt60_empty_s / rt60_125_empty_s. Output: the model's feature table (FEATURES order)."""
    d = data.copy()
    d["volume_m3"] = d["length_m"] * d["width_m"] * d["height_m"]
    d["floor_area_m2"] = d["length_m"] * d["width_m"]
    d["wall_area_est_m2"] = 2.0 * (d["length_m"] + d["width_m"]) * d["height_m"]
    d["aspect_ratio_lw"] = d["length_m"] / np.maximum(d["width_m"], 0.1)
    d["window_area_m2"] = d["wall_area_est_m2"] * d["window_ratio"]
    d["rt60_target_s"] = [din18041_target(u, v) for u, v in zip(d["use_case"], d["volume_m3"])]
    k = (d["use_case"].map(OCCUPANCY_ABS_PER_M2)
         * d["furniture_type"].map(lambda f: OCC_FACTOR_BY_FURNITURE.get(f, 1.0)))
    d["abs_measured_m2"] = 0.161 * d["volume_m3"] / d["rt60_empty_s"]
    d["abs_measured_low_m2"] = 0.161 * d["volume_m3"] / d["rt60_125_empty_s"]
    occ_mid = DESIGN_OCCUPANCY * k * d["floor_area_m2"]
    d["abs_needed_est_m2"] = np.maximum(
        0.0, 0.161 * d["volume_m3"] / d["rt60_target_s"] - d["abs_measured_m2"] - occ_mid)
    low_allow = d["use_case"].map(LOW_FREQ_RT_ALLOWANCE)
    d["abs_needed_low_est_m2"] = np.maximum(
        0.0, 0.161 * d["volume_m3"] / (d["rt60_target_s"] * low_allow)
        - d["abs_measured_low_m2"] - OCC_LOW_RATIO * occ_mid)
    return d[FEATURES]


if __name__ == "__main__":
    df = generate_room_dataset(n_samples=10000, seed=42)
    output_file = "rooms_acoustic_treatment_dataset.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} rows to {output_file}")
    print(df.head(3).T)
