"""Turn lesion timelines into landmark samples: what is known at scan t -> what happens next."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from timeline import OUT


# Scans whose measurements cannot be trusted. Decided from geometry, never from outcomes.
MIN_VOLUME = 10.0  # mm3
MAX_EMPTY = 0.5  # share of lesion voxels without MR signal
# Annotation errors found by checking lesion centres across scans.
WRONG_MASKS = json.loads(Path("outputs/wrong_masks.json").read_text())
ENCODERS = ("aurora", "dinov3d", "fmcib")
HAND = [
    "log_volume", "growth_prev", "growth_plan", "growth_nadir", "cavity", "had_psp",
    "days_since_plan", "days_since_prev", "n_lesions", "mean_ratio", "rim_core", "cv",
    "sphericity", "hypointense", "delta_mean_ratio", "dose_mean", "dose_d98",
    "dose_per_mm", "dose_ring",
]


def usable_scans():
    scans = pd.read_csv(OUT / "scans.csv", dtype={"patient": str}, parse_dates=["date"])
    reason = pd.Series("", index=scans.index)
    reason[~scans.geometry_ok.astype(bool)] = "mask/MR grids differ"
    reason[scans.mask_voxels.eq(0)] = "empty mask"
    reason[reason.eq("") & ~(scans.volume >= MIN_VOLUME)] = "mask below 10 mm3"
    reason[reason.eq("") & (scans.lesion_empty > MAX_EMPTY)] = "lesion outside MR signal"
    for key, why in WRONG_MASKS.items():
        reason[scans.key == key] = why
    scans["excluded"] = reason
    return scans


def samples():
    """One row per lesion and post-planning scan at which the lesion is not (yet) PD."""
    scans = usable_scans()
    rows = []
    for lesion, g in scans.groupby("lesion"):
        g = g.sort_values("order").reset_index(drop=True)
        progressed = g.index[g.label == "PD"]
        first = progressed[0] if len(progressed) else len(g)
        for i in range(min(first, len(g) - 1)):
            now = g.loc[i]
            if now.scan == "predop" or now.excluded:
                continue
            past = g.loc[:i][g.loc[:i, "excluded"] == ""]
            treated = past[past.scan != "predop"]
            plan, previous = treated.iloc[0], treated.iloc[-2] if len(treated) > 1 else now
            later = g.loc[i + 1 :]
            event = g.loc[first] if first < len(g) else None
            peers = scans[(scans.patient == now.patient) & (scans.order == now.order)]
            volume = treated.volume
            row = {
                "key": now.key, "patient": now.patient, "lesion": lesion, "scan": now.scan,
                "plan_key": plan.key, "previous_key": previous.key,
                "next_label": later.label.iloc[0],
                "next_gap": (later.date.iloc[0] - now.date).days,
                "days_to_pd": (event.date - now.date).days if event is not None else np.nan,
                "days_observed": (g.date.iloc[-1] - now.date).days,
                "log_volume": np.log(now.volume),
                "growth_prev": np.log(now.volume / previous.volume),
                "growth_plan": np.log(now.volume / plan.volume),
                "growth_nadir": np.log(now.volume / volume.min()),
                "cavity": float(now.cavity),
                "had_psp": float((past.label == "PSP").any()),
                "days_since_plan": (now.date - plan.date).days,
                "days_since_prev": (now.date - previous.date).days,
                "n_lesions": len(peers),
                "delta_mean_ratio": now.mean_ratio - plan.mean_ratio,
                # Dose is fixed at planning, so it is read inside the planning mask.
                "dose_mean": plan.dose_mean, "dose_d98": plan.dose_d98,
                "dose_ring": plan.dose_ring, "dose_per_mm": plan.dose_mean / plan.extent,
            }
            for name in ("mean_ratio", "rim_core", "cv", "sphericity", "hypointense"):
                row[name] = now[name]
            rows.append(row)
    return pd.DataFrame(rows)


def task(data, name):
    """Return the rows with a defined outcome and the binary target."""
    if name == "next_scan":  # PD on the next scan; a >1 year gap says little about "next"
        data = data[~((data.next_label == "PD") & (data.next_gap > 365))]
        return data, (data.next_label == "PD").to_numpy(int)
    if name == "six_months":  # PD within 183 days, controls observed >= 150 days
        event = data.days_to_pd <= 183
        data = data[event | (data.days_observed >= 150)]
        return data, (data.days_to_pd <= 183).to_numpy(int)
    if name == "from_plan":  # planning scan only: PD at any later time
        data = data[data.scan == "plan"]
        return data, data.days_to_pd.notna().to_numpy(int)
    if name == "next_event":  # PD or PSP on the next scan
        return data, (data.next_label != "MTS").to_numpy(int)
    raise ValueError(name)


def embeddings(data, encoder):
    """Embedding at the current scan and its change since planning."""
    with np.load(OUT / f"embeddings_{encoder}.npz") as file:
        index, x = {k: i for i, k in enumerate(file["key"])}, file["x"]
    now = x[[index[k] for k in data.key]]
    return now, now - x[[index[k] for k in data.plan_key]]
