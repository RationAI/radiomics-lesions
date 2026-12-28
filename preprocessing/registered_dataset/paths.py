"""Locations used by every step. Raw data and generated files stay outside git."""

import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data"  # raw DICOM, one folder per patient
EXTRA = (
    REPO / "outputs/raw_extra"
)  # unpacked zips with planning CTs and recalculated doses
RECALC = EXTRA / "DAVKA PREPOCET/DAVKA PREPOCET"
EXPORT = Path(
    "/mnt/projects/radiomics/raw_data/preprocessed"
)  # registered export, read-only
DATASET = Path("/mnt/projects/radiomics/registered_raw_data")  # the corrected dataset
CACHE = REPO / "outputs/data_audit/cache"
WORK = REPO / "outputs/fix"  # recovered geometry, inventories, verification results
MANUAL = WORK / "manual"  # approved registration parameters and transforms
CORRECTIONS = WORK / "corrections.json"  # per-patient decisions, see README.md


def corrections():
    return json.loads(CORRECTIONS.read_text())
