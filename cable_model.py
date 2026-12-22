"""Transmission-line estimate with optional known end-termination parasitics."""
from __future__ import annotations

import numpy as np


def _continuous_positive_real_sqrt(values: np.ndarray) -> np.ndarray:
    """Square root with non-negative real part and a continuous branch."""
    roots = np.sqrt(np.asarray(values, dtype=complex))
    result = np.full(roots.shape, np.nan + 1j * np.nan, dtype=complex)
    previous: complex | None = None

    for index, root in enumerate(roots):
        if not (np.isfinite(root.real) and np.isfinite(root.imag)):
            previous = None
            continue

        tolerance = 1e-10 * max(1.0, abs(root))
        if root.real < -tolerance:
            chosen = -root
        elif root.real > tolerance:
            chosen = root
        elif previous is None:
            chosen = root if root.imag >= 0 else -root
        else:
            chosen = min((root, -root), key=lambda candidate: abs(candidate - previous))

        result[index] = chosen
        previous = chosen

    return result


def estimate_characteristic_impedance(
    z_open: np.ndarray,
    z_short: np.ndarray,
    frequencies_hz: np.ndarray,
    open_capacitance_pf: float = 0.0,
    short_inductance_nh: float = 0.0,
) -> np.ndarray:
    """Estimate a uniform line's complex characteristic impedance Zc.

    The measured input impedances correspond to two known far-end loads:
      * open measurement: C_open in parallel across the end (C=0 -> ideal open);
      * short measurement: L_short in series with the shorting jumper (L=0 -> ideal short).

    For a uniform transmission line:
        Zin = Zc * (ZL + Zc*tanh(gamma*l)) / (Zc + ZL*tanh(gamma*l))

    Equating the expression for the two measurements eliminates tanh(gamma*l)
    and gives Zc**2. The ideal-open/ideal-short case reduces to sqrt(Zin_open*Zin_short).

    The parasitic values must be known/estimated at the cable's far-end termination.
    This corrects the Z0 estimate only; it does not de-embed connectors elsewhere
    in the measurement fixture or correct the resonance-based VF fit.
    """
    z_open = np.asarray(z_open, dtype=complex)
    z_short = np.asarray(z_short, dtype=complex)
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)

    if z_open.shape != z_short.shape or z_open.shape != frequencies_hz.shape:
        raise ValueError("Массивы Z(ХХ), Z(КЗ) и частот должны иметь одинаковую форму.")
    if not np.all(np.isfinite(frequencies_hz)) or np.any(frequencies_hz <= 0):
        raise ValueError("Частоты должны быть конечными и положительными.")
    for value, label in (
        (open_capacitance_pf, "Ёмкость разомкнутого конца"),
        (short_inductance_nh, "Индуктивность перемычки КЗ"),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{label} должна быть конечной и неотрицательной.")

    if open_capacitance_pf == 0.0 and short_inductance_nh == 0.0:
        zc_squared = z_open * z_short
    else:
        omega = 2.0 * np.pi * frequencies_hz
        z_load_short = 1j * omega * (short_inductance_nh * 1e-9)

        if open_capacitance_pf == 0.0:
            # Ideal open at the far end; short-side inductance is retained.
            zc_squared = (
                z_open * (z_short - z_load_short)
                + z_short * z_load_short
            )
        else:
            z_load_open = 1.0 / (1j * omega * (open_capacitance_pf * 1e-12))

            if short_inductance_nh == 0.0:
                # Ideal short at the far end; open-side capacitance is retained.
                denominator = z_load_open - z_open + z_short
                numerator = z_open * z_short * z_load_open
                scale = np.maximum.reduce((
                    np.ones(z_open.shape),
                    np.abs(z_load_open),
                    np.abs(z_open),
                    np.abs(z_short),
                ))
            else:
                # Both loads are finite: solve the two transmission-line equations.
                delta_open = z_open - z_load_open
                delta_short = z_short - z_load_short
                denominator = delta_open - delta_short
                numerator = (
                    delta_open * z_short * z_load_short
                    - delta_short * z_open * z_load_open
                )
                scale = np.maximum.reduce((
                    np.ones(z_open.shape),
                    np.abs(delta_open),
                    np.abs(delta_short),
                ))
            valid_denominator = np.abs(denominator) > 1e-12 * scale
            zc_squared = np.full(z_open.shape, np.nan + 1j * np.nan, dtype=complex)
            np.divide(
                numerator,
                denominator,
                out=zc_squared,
                where=valid_denominator,
            )

    finite = np.isfinite(zc_squared.real) & np.isfinite(zc_squared.imag)
    result = np.full(zc_squared.shape, np.nan + 1j * np.nan, dtype=complex)
    if np.any(finite):
        result[finite] = _continuous_positive_real_sqrt(zc_squared[finite])
    return result
