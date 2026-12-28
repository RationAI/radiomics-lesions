"""Parse the registered export into one row per (lesion, scan)."""

import re
from pathlib import Path

import pandas as pd


ROOT = Path("/mnt/projects/radiomics/registered_raw_data")
DATES = Path("outputs/scan_dates.csv")
OUT = Path("artifacts/lesion_prognosis")

MR = re.compile(r"MR (\d+) T1 s KL (\w+?)(?: RTSTRUCT-(.+))?_registered\.nii$")
LESION = re.compile(r"M(\d+) (MTS|KAVITA) ?(PD|PSP|SD|PR|CR)?\s*\d+$")
SCAN_ORDER = ["predop", "plan", "FU", "FU2", "FU3", "FU4", "FU5", "FU6"]


def scan_dates() -> dict[tuple[str, str], pd.Timestamp]:
    """Acquisition date per (patient, scan label). Export dates are ignored."""
    table = pd.read_csv(DATES, dtype=str)
    table = table[table.scan_name.str.match(r"MR \d+ T1 s KL")]
    table = table[table.source_date != "InstanceCreationDate"]
    label = table.scan_name.str.extract(r"KL\s*(predop|plan|FU\s*\d*)")[0]
    table["label"] = label.str.replace(" ", "")
    return {
        key: pd.Timestamp(group.scan_date.min())
        for key, group in table.dropna(subset="label").groupby(["patient_id", "label"])
    }


def load() -> pd.DataFrame:
    dates, rows = scan_dates(), []
    for folder in sorted(ROOT.glob("RADIOMIKA *")):
        patient = folder.name.split()[1]
        for file in sorted(folder.glob("MR *_registered.nii")):
            scan = MR.match(file.name)
            if scan is None:
                raise ValueError(f"Unexpected file name: {file}")
            if scan[3] is None:
                continue
            lesion = LESION.match(scan[3])
            if lesion is None:
                raise ValueError(f"Unexpected lesion name: {file}")
            mr = file.with_name(file.name.split(" RTSTRUCT-")[0] + "_registered.nii")
            rows.append(
                {
                    "patient": patient,
                    "lesion": f"{patient}_M{lesion[1]}",
                    "scan": scan[2],
                    "order": SCAN_ORDER.index(scan[2]),
                    "date": dates.get((patient, scan[2])),
                    "cavity": lesion[2] == "KAVITA",
                    # MTS/KAVITA/SD/PR/CR are all "no event".
                    "label": lesion[3] if lesion[3] in ("PD", "PSP") else "MTS",
                    "raw_label": scan[3],
                    "mr": str(mr),
                    "mask": str(file),
                    "dose": str(folder / "RTDOSE_registered.nii"),
                }
            )
    table = pd.DataFrame(rows).sort_values(["lesion", "order"]).reset_index(drop=True)
    table.insert(0, "key", table.lesion + "_" + table.scan)
    if table.key.duplicated().any():
        raise ValueError(f"Duplicates: {table[table.key.duplicated()].key.tolist()}")
    return table


if __name__ == "__main__":
    t = load()
    print(len(t), t.lesion.nunique(), t.patient.nunique(), t.label.value_counts().to_dict())
    print("missing dates", t[t.date.isna()].key.tolist())
    gap = t.groupby("lesion").date.diff().dt.days
    print(gap.describe(), t[gap <= 7].key.tolist())
