#!/usr/bin/env python3
"""Desktop/CLI front-end for the CSV -> Touchstone S1P converter."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from csv_to_s1p_converter import make_s1p, parse_csv_bytes


def convert_file(
    input_path: Path,
    output_path: Path,
    z0: float = 50.0,
    input_unit: str = "Auto",
    output_unit: str = "MHz",
    representation: str = "RI",
) -> int:
    frame, _ = parse_csv_bytes(input_path.read_bytes(), input_unit)
    content = make_s1p(
        frame,
        z0=z0,
        representation=representation,
        frequency_unit=output_unit,
        source_name=input_path.name,
    )
    output_path.write_text(content, encoding="ascii", newline="\n")
    return len(frame)


def run_gui() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print("Tkinter недоступен. Запусти скрипт с аргументом CSV-файла.", file=sys.stderr)
        return 2

    root = tk.Tk()
    root.title("CSV → S1P (Touchstone)")
    root.geometry("660x260")
    root.minsize(580, 240)

    input_var = tk.StringVar()
    output_var = tk.StringVar()
    z0_var = tk.StringVar(value="50")
    unit_var = tk.StringVar(value="Auto")
    format_var = tk.StringVar(value="RI")
    status_var = tk.StringVar(value="Выбери CSV с колонками частоты, R и jX.")

    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)

    def choose_input() -> None:
        selected = filedialog.askopenfilename(
            title="Выбери CSV-файл",
            filetypes=[("CSV", "*.csv"), ("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
        )
        if selected:
            input_var.set(selected)
            if not output_var.get():
                output_var.set(str(Path(selected).with_suffix(".s1p")))
            status_var.set("Файл выбран.")

    def choose_output() -> None:
        selected = filedialog.asksaveasfilename(
            title="Сохранить S1P",
            defaultextension=".s1p",
            filetypes=[("Touchstone S1P", "*.s1p")],
        )
        if selected:
            output_var.set(selected)

    def convert() -> None:
        try:
            if not input_var.get():
                raise ValueError("Сначала выбери входной CSV.")
            if not output_var.get():
                raise ValueError("Укажи выходной S1P.")
            z0 = float(z0_var.get().replace(",", "."))
            count = convert_file(
                Path(input_var.get()),
                Path(output_var.get()),
                z0=z0,
                input_unit=unit_var.get(),
                representation=format_var.get(),
            )
            status_var.set(f"Готово: сохранено {count} точек.")
            messagebox.showinfo("Готово", f"Создан файл:\n{output_var.get()}")
        except Exception as exc:
            messagebox.showerror("Ошибка", str(exc))

    ttk.Label(frame, text="Входной CSV:").grid(row=0, column=0, sticky="w", pady=6)
    ttk.Entry(frame, textvariable=input_var).grid(row=0, column=1, sticky="ew", padx=8)
    ttk.Button(frame, text="Обзор…", command=choose_input).grid(row=0, column=2)

    ttk.Label(frame, text="Выходной S1P:").grid(row=1, column=0, sticky="w", pady=6)
    ttk.Entry(frame, textvariable=output_var).grid(row=1, column=1, sticky="ew", padx=8)
    ttk.Button(frame, text="Сохранить как…", command=choose_output).grid(row=1, column=2)

    ttk.Label(frame, text="Z0, Ом:").grid(row=2, column=0, sticky="w", pady=6)
    ttk.Entry(frame, textvariable=z0_var, width=12).grid(row=2, column=1, sticky="w", padx=8)
    ttk.Label(frame, text="Частота во входном CSV:").grid(row=3, column=0, sticky="w", pady=6)
    ttk.Combobox(
        frame, textvariable=unit_var, values=("Auto", "Hz", "kHz", "MHz", "GHz"),
        state="readonly", width=10,
    ).grid(row=3, column=1, sticky="w", padx=8)
    ttk.Label(frame, text="Представление S11:").grid(row=4, column=0, sticky="w", pady=6)
    ttk.Combobox(
        frame, textvariable=format_var, values=("RI", "MA"),
        state="readonly", width=10,
    ).grid(row=4, column=1, sticky="w", padx=8)

    ttk.Button(frame, text="Конвертировать в S1P", command=convert).grid(
        row=5, column=1, sticky="w", padx=8, pady=14
    )
    ttk.Label(frame, textvariable=status_var).grid(
        row=6, column=0, columnspan=3, sticky="w", pady=6
    )
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Преобразование CSV (R+jX) в Touchstone S1P.")
    parser.add_argument("input", nargs="?", help="Входной CSV-файл. Без него откроется GUI.")
    parser.add_argument("-o", "--output", help="Выходной S1P-файл.")
    parser.add_argument("--z0", type=float, default=50.0, help="Опорное сопротивление, Ом (по умолчанию 50).")
    parser.add_argument("--input-unit", choices=("Auto", "Hz", "kHz", "MHz", "GHz"), default="Auto")
    parser.add_argument("--output-unit", choices=("Hz", "kHz", "MHz", "GHz"), default="MHz")
    parser.add_argument("--format", choices=("RI", "MA"), default="RI")
    args = parser.parse_args()

    if not args.input:
        return run_gui()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_suffix(".s1p")
    try:
        count = convert_file(
            input_path,
            output_path,
            z0=args.z0,
            input_unit=args.input_unit,
            output_unit=args.output_unit,
            representation=args.format,
        )
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(f"Создан {output_path}: {count} частотных точек.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
