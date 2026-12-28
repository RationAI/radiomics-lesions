"""Per MR series: description, contrast agent tag, 2D/3D, TR/TE/TI, slice thickness, number of slices - flag what does not look like a contrast-enhanced T1."""

import json
import re
from concurrent.futures import ProcessPoolExecutor

import paths
import pydicom


DATA = paths.RAW


def patient(root):
    out = []
    for d in sorted({f.parent for f in root.rglob("MR*.dcm")}):
        fs = sorted(d.glob("*.dcm"))
        h = next(
            (
                pydicom.dcmread(f, stop_before_pixels=True)
                for f in fs
                if pydicom.dcmread(f, stop_before_pixels=True).Modality == "MR"
            ),
            None,
        )
        if h is None:
            continue
        g = lambda k: h.get(k, "")
        out.append(
            dict(
                patient=root.name,
                folder=next(
                    (p for p in d.relative_to(root).parts if re.match(r"MR \d+", p)),
                    d.name,
                ),
                desc=str(g("SeriesDescription")),
                protocol=str(g("ProtocolName")),
                agent=str(g("ContrastBolusAgent")).strip(),
                acq=str(g("MRAcquisitionType")),
                tr=float(g("RepetitionTime") or 0),
                te=float(g("EchoTime") or 0),
                ti=float(g("InversionTime") or 0),
                thick=float(g("SliceThickness") or 0),
                n=sum(1 for f in fs if f.name.startswith("MR")),
                seq=str(g("ScanningSequence")),
                field=float(g("MagneticFieldStrength") or 0),
                manuf=str(g("Manufacturer")),
            )
        )
    return out


if __name__ == "__main__":
    roots = [
        r
        for r in sorted(DATA.glob("RADIOMIKA *"))
        if r.is_dir() and "NOVY" not in r.name
    ]
    with ProcessPoolExecutor(8) as ex:
        rows = [x for rs in ex.map(patient, roots) for x in rs]
    json.dump(rows, open(paths.WORK / "sweep_sequences.json", "w"), indent=1)
    print("MR series:", len(rows))
    flag = []
    for r in rows:
        why = []
        d = (r["desc"] + " " + r["protocol"]).lower()
        if re.search(r"flair|t2|dwi|diff|swi|tof|pd_|stir|nativ|pre[ _-]?con|bez", d):
            why.append("description suggests non-T1/non-contrast")
        if not r["agent"]:
            why.append("no contrast agent in header")
        if r["ti"] > 1200:
            why.append(f"TI {r['ti']:.0f} ms (FLAIR-like)")
        if r["tr"] > 1500 and r["ti"] < 600:
            why.append(f"TR {r['tr']:.0f} ms (T2/PD-like)")
        if r["te"] > 30:
            why.append(f"TE {r['te']:.0f} ms (T2-like)")
        if r["thick"] >= 3:
            why.append(f"{r['thick']:g} mm slices, {r['n']} slices")
        if why:
            flag.append((r, why))
    for r, why in flag:
        print(
            f"  {r['patient'][10:14]} {r['folder']:20s} | {r['desc'][:30]:30s} | agent '{r['agent'][:14]}' | {r['acq']} TR {r['tr']:.0f} TE {r['te']:.1f} TI {r['ti']:.0f} | {r['manuf'][:8]} {r['field']:g}T | "
            + "; ".join(why)
        )
    print(
        "series without contrast agent tag:",
        sum(1 for r in rows if not r["agent"]),
        "of",
        len(rows),
    )
