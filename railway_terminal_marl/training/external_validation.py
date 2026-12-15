from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import re
import zipfile
import xml.etree.ElementTree as ET


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _xlsx_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_xlsx_rows(path: str) -> list[list[str]]:
    with zipfile.ZipFile(path) as archive:
        shared_strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            for item in root.findall(f"{namespace}si"):
                text = "".join(
                    node.text or ""
                    for node in item.findall(f".//{namespace}t")
                )
                shared_strings.append(text)

        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        rows = []
        for row in sheet.findall(f".//{namespace}sheetData/{namespace}row"):
            values = []
            for cell in row.findall(f"{namespace}c"):
                value_node = cell.find(f"{namespace}v")
                value = value_node.text if value_node is not None else ""
                if cell.get("t") == "s" and value.isdigit():
                    value = shared_strings[int(value)]
                values.append(value)
            rows.append(values)
        return rows


def validate_mas_source(
    timetable_path: str | None = None,
    delay_path: str | None = None,
) -> dict:
    timetable_path = timetable_path or os.path.join(
        ROOT, "data", "mgr_train_timetable.xlsx"
    )
    delay_path = delay_path or os.path.join(
        ROOT, "data", "train_delays.xlsx"
    )

    checks = []
    timetable_records = 0
    timetable_names = []

    if os.path.exists(timetable_path):
        try:
            rows = _read_xlsx_rows(timetable_path)
            timetable_records = max(0, len(rows) - 1)
            timetable_names = [
                str(row[1]).strip()
                for row in rows[1:]
                if len(row) > 1 and str(row[1]).strip()
            ]
            required_headers = [
                "Train Number",
                "Train Name",
                "Source Station",
                "Dest. Station",
                "Arrival",
                "Depart.",
            ]
            header = rows[0] if rows else []
            checks.append({
                "check": "timetable_required_columns",
                "passed": all(column in header for column in required_headers),
                "detail": "required: " + ", ".join(required_headers),
            })

            valid_number_rows = 0
            mas_referenced_rows = 0
            valid_time_rows = 0
            train_numbers = []
            for row in rows[1:]:
                if len(row) < 6:
                    continue
                train_number = str(row[0]).strip()
                source = str(row[2]).strip().upper()
                destination = str(row[3]).strip().upper()
                arrival = str(row[4]).strip()
                departure = str(row[5]).strip()
                if re.fullmatch(r"\d{4,5}", train_number):
                    valid_number_rows += 1
                    train_numbers.append(train_number)
                if "MAS" in source or "MAS" in destination or "CHENNAI CENTRAL" in source or "CHENNAI CENTRAL" in destination:
                    mas_referenced_rows += 1
                time_values = []
                for value in (arrival, departure):
                    if value != "--":
                        try:
                            parsed = float(value)
                            time_values.append(0.0 <= parsed <= 1.0)
                        except ValueError:
                            time_values.append(False)
                if time_values and all(time_values) and (arrival != "--" or departure != "--"):
                    valid_time_rows += 1
            checks.append({
                "check": "timetable_train_numbers",
                "passed": valid_number_rows == timetable_records,
                "detail": f"{valid_number_rows}/{timetable_records} rows have 4–5 digit train numbers",
            })
            checks.append({
                "check": "timetable_mas_reference",
                "passed": (
                    timetable_records > 0
                    and mas_referenced_rows / timetable_records >= 0.90
                ),
                "detail": f"{mas_referenced_rows}/{timetable_records} rows reference MAS/Chennai Central (minimum coverage 90%)",
            })
            checks.append({
                "check": "timetable_day_fraction_times",
                "passed": valid_time_rows == timetable_records,
                "detail": f"{valid_time_rows}/{timetable_records} rows have valid arrival/departure values",
            })
            checks.append({
                "check": "timetable_unique_train_numbers",
                "passed": len(train_numbers) == len(set(train_numbers)),
                "detail": f"{len(train_numbers)} rows, {len(set(train_numbers))} unique identifiers",
            })
            checks.append({
                "check": "timetable_archive_readable",
                "passed": True,
                "detail": f"{timetable_records} data rows",
            })
            checks.append({
                "check": "timetable_has_train_names",
                "passed": bool(timetable_names),
                "detail": f"{len(timetable_names)} named rows",
            })
        except Exception as exc:
            checks.append({
                "check": "timetable_archive_readable",
                "passed": False,
                "detail": str(exc),
            })
    else:
        checks.append({
            "check": "timetable_file_present",
            "passed": False,
            "detail": "MAS timetable file not found",
        })

    delay_records = 0
    if os.path.exists(delay_path):
        try:
            rows = _read_xlsx_rows(delay_path)
            delay_records = max(0, len(rows) - 1)
            checks.append({
                "check": "delay_archive_readable",
                "passed": True,
                "detail": f"{delay_records} data rows",
            })
            header = rows[0] if rows else []
            checks.append({
                "check": "delay_required_columns",
                "passed": all(column in header for column in ("Train No", "Train Name", "Avg. Delay")),
                "detail": "required: Train No, Train Name, Avg. Delay",
            })
            parsed_delays = 0
            valid_numbers = 0
            for row in rows[1:]:
                if len(row) < 4:
                    continue
                if re.fullmatch(r"\d{3,5}", str(row[1]).strip()):
                    valid_numbers += 1
                delay_text = str(row[3]).strip()
                if re.search(r"\d+\s*(Hour|Minute)", delay_text, re.IGNORECASE):
                    parsed_delays += 1
            checks.append({
                "check": "delay_train_numbers",
                "passed": valid_numbers == delay_records,
                "detail": f"{valid_numbers}/{delay_records} rows have valid train identifiers",
            })
            checks.append({
                "check": "delay_duration_format",
                "passed": parsed_delays == delay_records,
                "detail": f"{parsed_delays}/{delay_records} rows parse as hour/minute durations",
            })
        except Exception as exc:
            checks.append({
                "check": "delay_archive_readable",
                "passed": False,
                "detail": str(exc),
            })
    else:
        checks.append({
            "check": "delay_file_present",
            "passed": False,
            "detail": "historical delay file not found",
        })

    try:
        from railway_terminal_marl.env.config import mgr_chennai_central_real_scenario
        scenario = mgr_chennai_central_real_scenario(seed=0)
        main_count = sum(
            platform.section == "main"
            for platform in scenario.platforms
        )
        suburban_count = sum(
            platform.section == "suburban"
            for platform in scenario.platforms
        )
        short_bays = sum(
            platform.length_class == "short"
            for platform in scenario.platforms
        )
        checks.append({
            "check": "mas_platform_layout",
            "passed": (
                len(scenario.platforms) == 17
                and main_count == 12
                and suburban_count == 5
                and short_bays >= 1
            ),
            "detail": (
                f"{len(scenario.platforms)} platforms: "
                f"{main_count} main, {suburban_count} suburban, "
                f"{short_bays} short-bay/short-rake platform"
            ),
        })
        checks.append({
            "check": "mas_main_suburban_separation",
            "passed": all(
                (platform.section == "main" and platform.label != "13")
                or platform.section == "suburban"
                for platform in scenario.platforms
            ),
            "detail": "generated MAS scenario has explicit main/suburban platform sections",
        })
    except Exception as exc:
        checks.append({
            "check": "mas_platform_layout",
            "passed": False,
            "detail": str(exc),
        })

    passed = all(check["passed"] for check in checks)
    return {
        "status": "PASS" if passed else "FAIL",
        "scope": "data-integrity-and-format-validation",
        "operational_validation": False,
        "independent_external_validation_required": True,
        "indian_railway_consideration": {
            "station_code": "MAS",
            "station_name": "MGR Chennai Central",
            "required_platform_layout_check": "12 main (including 2A bay) plus 5 suburban/MMC platforms",
            "platform_segmentation": "main trains restricted to main platforms; suburban EMUs restricted to MMC platforms",
            "safety_disclaimer": "Bundled rules, timetable, and live data are research proxies and not authoritative Indian Railways dispatch instructions.",
        },
        "source_claim": (
            "Bundled files are used as historical/anonymized or public-data inputs "
            "when independently supplied and identified by the repository owner."
        ),
        "timetable": {
            "path": timetable_path,
            "sha256": _xlsx_sha256(timetable_path) if os.path.exists(timetable_path) else None,
            "records": timetable_records,
        },
        "delays": {
            "path": delay_path,
            "sha256": _xlsx_sha256(delay_path) if os.path.exists(delay_path) else None,
            "records": delay_records,
        },
        "checks": checks,
    }


def write_external_validation(output_dir: str, validation: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(
        os.path.join(output_dir, "external_validation.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(validation, file, indent=2)
    rows = [
        {
            "check": check["check"],
            "passed": check["passed"],
            "detail": check["detail"],
        }
        for check in validation["checks"]
    ]
    if rows:
        with open(
            os.path.join(output_dir, "external_validation.csv"),
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=["check", "passed", "detail"])
            writer.writeheader()
            writer.writerows(rows)
