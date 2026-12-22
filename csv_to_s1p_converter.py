"""CSV impedance data to Touchstone S1P conversion."""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

FREQUENCY_TO_MHZ = {"Hz": 1e-6, "kHz": 1e-3, "MHz": 1.0, "GHz": 1e3}
MHZ_TO_FREQUENCY = {"Hz": 1e6, "kHz": 1e3, "MHz": 1.0, "GHz": 1e-3}


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось определить кодировку файла.")


def _clean_lines(text: str) -> list[str]:
    result = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        if line.startswith("|") and line.endswith("|"):
            line = line[1:-1].strip()
        if re.fullmatch(r"[\s|:\-]+", line):
            continue
        result.append(line)
    return result


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9а-я]+", "", value.strip().lower())


def _locate_columns(headers: list[str]) -> tuple[int, int, int, str]:
    names = [_normalize(value) for value in headers]
    frequency = next((i for i, h in enumerate(names)
                      if "freq" in h
                      or "частот" in h
                      or re.fullmatch(r"f(?:hz|khz|mhz|ghz)?", h) is not None), None)
    resistance = next((i for i, h in enumerate(names)
                       if h in {"r", "rohm", "rohm", "resistance", "real", "rez"}
                       or h.startswith("rohms")), None)
    reactance = next((i for i, h in enumerate(names)
                      if h in {"x", "xohm", "jx", "jxohm", "imagz", "imz", "reactance"}
                      or h.startswith("jxohm")), None)

    if resistance is None:
        resistance = next((i for i, h in enumerate(names)
                           if (h.startswith("real") or h.startswith("re"))
                           and "swr" not in h), None)
    if reactance is None:
        reactance = next((i for i, h in enumerate(names)
                          if h.startswith("imag") or h.startswith("im")), None)

    if frequency is None or resistance is None or reactance is None:
        raise ValueError(
            "Не найдены столбцы частоты, R и jX. "
            "Ожидаются, например: Freq(MHz), R(Ohm), jX(Ohm)."
        )

    name = names[frequency]
    if "ghz" in name:
        unit = "GHz"
    elif "khz" in name:
        unit = "kHz"
    elif "mhz" in name:
        unit = "MHz"
    elif name.endswith("hz"):
        unit = "Hz"
    else:
        unit = "MHz"
    return frequency, resistance, reactance, unit


def _parse_number(value: str, column: str, row_number: int,
                  decimal_comma: bool) -> float:
    raw = value.strip().replace("\u2212", "-")
    if decimal_comma and "," in raw and "." not in raw:
        raw = raw.replace(",", ".")
    try:
        number = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Строка {row_number}: некорректное число {raw!r} "
            f"в столбце {column!r}."
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"Строка {row_number}: в столбце {column!r} обнаружено NaN или Inf."
        )
    return number


def parse_csv_bytes(data: bytes, frequency_unit: str = "Auto") -> tuple[pd.DataFrame, str]:
    """Return a normalized DataFrame with frequency in MHz and impedance in Ohms."""
    if not data:
        raise ValueError("Загруженный файл пуст.")
    lines = _clean_lines(_decode(data))
    if len(lines) < 2:
        raise ValueError("В CSV должны быть заголовки и хотя бы одна строка данных.")

    header = lines[0]
    delimiters = {item: header.count(item) for item in (",", ";", "\t")}
    delimiter = max(delimiters, key=delimiters.get)
    if delimiters[delimiter] == 0:
        delimiter = ","

    rows = list(csv.reader(lines, delimiter=delimiter, skipinitialspace=True))
    headers = [item.strip().strip('"') for item in rows[0]]
    f_idx, r_idx, x_idx, detected_unit = _locate_columns(headers)
    unit = detected_unit if frequency_unit == "Auto" else frequency_unit
    if unit not in FREQUENCY_TO_MHZ:
        raise ValueError(f"Неизвестная единица частоты: {unit}")

    required = max(f_idx, r_idx, x_idx)
    samples = []
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) <= required:
            raise ValueError(
                f"Строка {row_number}: найдено {len(row)} столбцов, "
                f"требуется не менее {required + 1}."
            )
        decimal_comma = delimiter != ","
        freq = _parse_number(row[f_idx], headers[f_idx], row_number, decimal_comma)
        resistance = _parse_number(row[r_idx], headers[r_idx], row_number, decimal_comma)
        reactance = _parse_number(row[x_idx], headers[x_idx], row_number, decimal_comma)
        freq_mhz = freq * FREQUENCY_TO_MHZ[unit]
        if freq_mhz <= 0:
            raise ValueError(f"Строка {row_number}: частота должна быть больше нуля.")
        samples.append((freq_mhz, resistance, reactance))

    if not samples:
        raise ValueError("В CSV не найдено ни одной строки с данными.")

    frame = pd.DataFrame(
        samples, columns=["Frequency (MHz)", "R (Ohm)", "X (Ohm)"]
    )
    return frame.sort_values("Frequency (MHz)").reset_index(drop=True), unit


def calculate_s_parameters(frame: pd.DataFrame, z0: float) -> pd.DataFrame:
    """Calculate complex S11, return loss and VSWR from R+jX."""
    if not math.isfinite(z0) or z0 <= 0:
        raise ValueError("Опорное сопротивление Z0 должно быть положительным числом.")

    impedance = (
        frame["R (Ohm)"].to_numpy(dtype=float)
        + 1j * frame["X (Ohm)"].to_numpy(dtype=float)
    )
    denominator = impedance + z0
    if np.any(np.abs(denominator) == 0):
        raise ValueError("Невозможно вычислить S11: в одной точке Z + Z0 = 0.")

    gamma = (impedance - z0) / denominator
    magnitude = np.abs(gamma)
    magnitude_db = np.full(magnitude.shape, -np.inf, dtype=float)
    nonzero = magnitude > 0
    magnitude_db[nonzero] = 20 * np.log10(magnitude[nonzero])

    vswr = np.full(magnitude.shape, np.inf, dtype=float)
    matched = magnitude < 1
    vswr[matched] = (1 + magnitude[matched]) / (1 - magnitude[matched])

    result = frame.copy()
    result["S11 real"] = gamma.real
    result["S11 imag"] = gamma.imag
    result["S11 |Γ| dB"] = magnitude_db
    result["S11 phase (deg)"] = np.angle(gamma, deg=True)
    result["SWR"] = vswr
    return result


def make_s1p(
    frame: pd.DataFrame,
    z0: float = 50.0,
    representation: str = "RI",
    frequency_unit: str = "MHz",
    source_name: str = "measurements.csv",
) -> str:
    """Build a Touchstone S1P file in RI or MA representation."""
    if representation not in {"RI", "MA"}:
        raise ValueError("Формат S11 должен быть RI или MA.")
    if frequency_unit not in MHZ_TO_FREQUENCY:
        raise ValueError(f"Неизвестная выходная единица частоты: {frequency_unit}")

    result = calculate_s_parameters(frame, z0)
    factor = MHZ_TO_FREQUENCY[frequency_unit]
    frequencies = result["Frequency (MHz)"].to_numpy(dtype=float) * factor
    real = result["S11 real"].to_numpy(dtype=float)
    imag = result["S11 imag"].to_numpy(dtype=float)

    lines = [
        f"! Converted from {Path(source_name).name}",
        "! S11 calculated from Z = R + jX",
        f"# {frequency_unit} S {representation} R {z0:g}",
    ]
    if representation == "RI":
        lines.extend(
            f"{f:.12g} {re:.12g} {im:.12g}"
            for f, re, im in zip(frequencies, real, imag)
        )
    else:
        mag = np.hypot(real, imag)
        phase = np.degrees(np.arctan2(imag, real))
        lines.extend(
            f"{f:.12g} {m:.12g} {p:.12g}"
            for f, m, p in zip(frequencies, mag, phase)
        )
    return "\n".join(lines) + "\n"
