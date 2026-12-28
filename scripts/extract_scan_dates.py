from __future__ import annotations

import argparse
import contextlib
import csv
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO


if TYPE_CHECKING:
    from collections.abc import Iterable


LONG_VR = {"OB", "OD", "OF", "OW", "SQ", "UT"}
DATE_FIELDS = {
    (0x0008, 0x0012): "instance_creation_date",
    (0x0008, 0x0020): "study_date",
    (0x0008, 0x0021): "series_date",
    (0x0008, 0x0022): "acquisition_date",
    (0x0008, 0x002A): "acquisition_datetime",
    (0x0008, 0x0023): "content_date",
}
TEXT_FIELDS = {
    (0x0008, 0x0060): "modality",
    (0x0008, 0x1030): "study_description",
    (0x0008, 0x103E): "series_description",
    (0x0010, 0x0020): "patient_id",
    (0x0020, 0x000D): "study_uid",
    (0x0020, 0x000E): "series_uid",
}


@dataclass(frozen=True)
class Scan:
    patient_id: str
    scan_name: str
    modality: str
    study_description: str
    series_description: str
    scan_date: str
    source_date: str
    study_uid: str
    series_uid: str
    file_count: int


def _read_exact(file: BinaryIO, size: int) -> bytes:
    data = file.read(size)
    if len(data) != size:
        raise ValueError("Unexpected end of DICOM header")
    return data


def _read_element(file: BinaryIO, explicit_vr: bool) -> tuple[int, int, bytes]:
    group, element = struct.unpack("<HH", _read_exact(file, 4))
    if explicit_vr or group == 0x0002:
        vr = _read_exact(file, 2).decode("ascii", errors="replace")
        if vr in LONG_VR:
            _read_exact(file, 2)
            length = struct.unpack("<I", _read_exact(file, 4))[0]
        else:
            length = struct.unpack("<H", _read_exact(file, 2))[0]
    else:
        length = struct.unpack("<I", _read_exact(file, 4))[0]
    if length == 0xFFFFFFFF or length > 1_048_576:
        raise ValueError(
            f"Unsupported element length: {length} for ({group:04X},{element:04X})"
        )
    return group, element, _read_exact(file, length)


def _decode(value: bytes) -> str:
    return value.decode("utf-8", errors="replace").rstrip("\x00 ").strip()


def read_dicom_fields(path: Path) -> dict[str, str]:
    with path.open("rb") as file:
        if _read_exact(file, 128) != b"\x00" * 128:
            raise ValueError("Missing DICOM preamble")
        if _read_exact(file, 4) != b"DICM":
            raise ValueError("Missing DICM marker")

        explicit_vr = True
        transfer_syntax = ""
        fields: dict[str, str] = {}
        date_field_names = set(DATE_FIELDS.values())
        required_fields = {"modality", "patient_id", "study_uid", "series_uid"}
        while not required_fields.issubset(fields) or not any(
            fields.get(name) for name in date_field_names
        ):
            try:
                group, element, value = _read_element(file, explicit_vr)
            except ValueError:
                if not required_fields.issubset(fields):
                    raise
                return fields
            if (group, element) == (0x0002, 0x0010):
                transfer_syntax = _decode(value)
                explicit_vr = transfer_syntax != "1.2.840.10008.1.2"
                continue
            if (group, element) in DATE_FIELDS:
                fields[DATE_FIELDS[(group, element)]] = _decode(value)
            elif (group, element) in TEXT_FIELDS:
                fields[TEXT_FIELDS[(group, element)]] = _decode(value)
        return fields


def _parse_date(fields: dict[str, str]) -> tuple[str, str]:
    for field, source in (
        ("acquisition_date", "AcquisitionDate"),
        ("acquisition_datetime", "AcquisitionDateTime"),
        ("series_date", "SeriesDate"),
        ("study_date", "StudyDate"),
        ("instance_creation_date", "InstanceCreationDate"),
        ("content_date", "ContentDate"),
    ):
        value = fields.get(field, "")
        if not value:
            continue
        try:
            parsed_date = date(int(value[:4]), int(value[4:6]), int(value[6:8]))
            return parsed_date.isoformat(), source
        except ValueError:
            continue
    return "", "Missing"


def _patient_id(path: Path) -> str:
    for part in reversed(path.parts):
        match = re.search(r"RADIOMIKA\s+(\d{4})", part, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    for part in reversed(path.parts):
        match = re.search(r"\d{4}", part)
        if match:
            return match.group(0)
    return "UNKNOWN"


def _scan_name(path: Path) -> str:
    parts = [part for part in path.resolve().parts if part not in {".", "/"}]
    for index, part in enumerate(parts):
        if re.match(r"RADIOMIKA\s+\d{4}", part, flags=re.IGNORECASE):
            parts = parts[index + 1 :]
            break
    if len(parts) >= 2:
        return parts[-2]
    return "Unlabeled scan"


def _group_files_by_folder(root: Path) -> dict[Path, list[Path]]:
    files_by_folder: dict[Path, list[Path]] = defaultdict(list)
    for path in root.rglob("*.dcm"):
        files_by_folder[path.parent].append(path)
    return files_by_folder


def collect_scans(roots: Iterable[Path]) -> list[Scan]:
    folder_records: dict[Path, tuple[list[Path], dict[str, str]]] = {}
    for root in roots:
        for folder, paths in _group_files_by_folder(root).items():
            files = [path for path in paths if path.suffix.lower() == ".dcm"]
            if not files:
                continue
            path = files[0]
            try:
                fields = read_dicom_fields(path)
            except (OSError, ValueError):
                continue
            folder_records[folder] = (files, fields)

    series_records: dict[str, list[tuple[list[Path], dict[str, str]]]] = defaultdict(
        list
    )
    for folder, (files, fields) in folder_records.items():
        series_uid = fields.get("series_uid", "")
        series_records[series_uid or str(folder)].append((files, fields))

    scans: list[Scan] = []
    for records in series_records.values():
        representative_files, fields = max(records, key=lambda item: len(item[0]))
        dates = [_parse_date(fields)]
        scan_date, source_date = max(dates, key=lambda item: item[0] != "")
        scans.append(
            Scan(
                patient_id=(
                    re.search(r"\d{4}", fields.get("patient_id", "")).group(0)
                    if re.search(r"\d{4}", fields.get("patient_id", ""))
                    else _patient_id(representative_files[0])
                ),
                scan_name=_scan_name(representative_files[0]),
                modality=fields.get("modality", ""),
                study_description=fields.get("study_description", ""),
                series_description=fields.get("series_description", ""),
                scan_date=scan_date,
                source_date=source_date,
                study_uid=fields.get("study_uid", ""),
                series_uid=fields.get("series_uid", ""),
                file_count=len(representative_files),
            )
        )
    return sorted(
        scans, key=lambda scan: (scan.patient_id, scan.scan_name, scan.series_uid)
    )


def _write_csv(scans: list[Scan], path: Path) -> None:
    columns = [
        "patient_id",
        "scan_name",
        "modality",
        "study_description",
        "series_description",
        "scan_date",
        "source_date",
        "file_count",
        "study_uid",
        "series_uid",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for scan in scans:
            writer.writerow(scan.__dict__)


def _format_date(value: str) -> str:
    try:
        return date.fromisoformat(value).strftime("%d.%m.%Y")
    except ValueError:
        return value or "Missing"


def _write_markdown(scans: list[Scan], path: Path) -> None:
    lines = [
        "# Scan dates",
        "",
        "The date is taken from AcquisitionDate, then AcquisitionDateTime, SeriesDate, StudyDate, and InstanceCreationDate.",
        "",
        "| Patient ID | Scan | Modality | Date | Source | Files |",
        "|---|---|---|---|---|---:|",
    ]
    for scan in scans:
        scan_name = scan.scan_name.replace("|", "\\|")
        modality = scan.modality.replace("|", "\\|") or "N/A"
        lines.append(
            f"| {scan.patient_id} | {scan_name} | {modality} | {_format_date(scan.scan_date)} | "
            f"{scan.source_date} | {scan.file_count} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_xlsx(scans: list[Scan], path: Path) -> None:
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Scan dates"
    headers = [
        "Patient ID",
        "Scan",
        "Modality",
        "Study description",
        "Series description",
        "Date",
        "Source",
        "Files",
        "Study UID",
        "Series UID",
    ]
    sheet.append(headers)
    for scan in scans:
        sheet.append(
            [
                scan.patient_id,
                scan.scan_name,
                scan.modality,
                scan.study_description,
                scan.series_description,
                date.fromisoformat(scan.scan_date) if scan.scan_date else None,
                scan.source_date,
                scan.file_count,
                scan.study_uid,
                scan.series_uid,
            ]
        )
    for column, width in enumerate([12, 34, 12, 34, 34, 12, 22, 10, 52, 52], start=1):
        sheet.column_dimensions[
            sheet.cell(row=1, column=column).column_letter
        ].width = width
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract scan dates from DICOM files.")
    parser.add_argument(
        "roots", nargs="+", type=Path, help="Raw-data directories to scan"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    scans = collect_scans(args.roots)
    if not scans:
        raise SystemExit("No readable DICOM scans found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(scans, args.output_dir / "scan_dates.csv")
    _write_markdown(scans, args.output_dir / "scan_dates.md")
    with contextlib.suppress(ImportError):
        _write_xlsx(scans, args.output_dir / "scan_dates.xlsx")

    missing = sum(not scan.scan_date for scan in scans)
    print(
        f"Extracted {len(scans)} scans for {len({scan.patient_id for scan in scans})} patients."
    )
    print(f"Scans with a missing date: {missing}")
    print(
        f"Wrote {args.output_dir / 'scan_dates.csv'} and {args.output_dir / 'scan_dates.md'}."
    )
    if not (args.output_dir / "scan_dates.xlsx").exists():
        print("XLSX output was skipped because openpyxl is unavailable.")


if __name__ == "__main__":
    main()
