"""Драйвер для сверки веб-версии с эталонным модулем репозитория.

Использование:
    python repo_driver.py <input.csv> <z0> <input_unit> <output_unit> <format> <source_name>

Печатает "OK" и текст .s1p, либо "ERR" и текст ошибки - ровно как их
формируют parse_csv_bytes / make_s1p из csv_to_s1p_converter.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from csv_to_s1p_converter import make_s1p, parse_csv_bytes  # noqa: E402


def main() -> int:
    # Байтово-точный вывод: без перевода \n в \r\n (Windows).
    sys.stdout.reconfigure(newline="\n")
    input_path, z0, input_unit, output_unit, representation, source_name = sys.argv[1:7]
    data = Path(input_path).read_bytes()
    try:
        frame, _unit = parse_csv_bytes(data, frequency_unit=input_unit)
        text = make_s1p(
            frame,
            z0=float(z0),
            representation=representation,
            frequency_unit=output_unit,
            source_name=source_name,
        )
    except ValueError as exc:
        sys.stdout.write("ERR\n" + str(exc))
        return 0
    sys.stdout.write("OK\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
