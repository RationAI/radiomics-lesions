"""MR acquisition per scan (slice thickness, vendor, sequence) from the raw DICOM headers."""

import json
import re

import numpy as np
import pandas as pd


HEADERS = "outputs/fix/sweep_sequences.json"
COLUMNS = ["thick", "spin_echo", "inversion", "ge", "philips", "slices"]


def acquisition():
    rows = {}
    for x in json.load(open(HEADERS)):
        label = re.search(r"KL\s*(predop|plan|FU\s*\d*)", x["folder"])
        if label is None or "ZNOVU" in x["folder"]:
            continue
        maker = x["manuf"].lower()
        rows[x["patient"].split()[1], label[1].replace(" ", "")] = {
            "thick": x["thick"], "spin_echo": "SE" in x["seq"], "inversion": "IR" in x["seq"],
            "ge": maker.startswith("ge"), "philips": maker.startswith("philips"),
            "slices": np.log(x["n"]),
        }
    return pd.DataFrame(rows).T.astype(float)


def acquisition_blocks(data):
    """Acquisition at the current scan and its change since the baseline scan."""
    table = acquisition()
    now = table.reindex(list(zip(data.patient, data.scan)))[COLUMNS].to_numpy()
    base = [(p, k.rsplit("_", 1)[1]) for p, k in zip(data.patient, data.plan_key)]
    return now, now - table.reindex(base)[COLUMNS].to_numpy()
