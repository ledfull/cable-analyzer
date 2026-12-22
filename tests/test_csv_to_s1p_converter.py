import unittest

from csv_to_s1p_converter import (
    calculate_s_parameters,
    make_s1p,
    parse_csv_bytes,
)

SAMPLE = b"""Freq(MHz),R(Ohm),jX(Ohm),SWR(50.0Ohm),Ga(dBi),F/B(dB)
140.0,32.38,-46.86,3.24,5.63,-0.34
141.25,33.69,-39.49,2.72,5.85,-0.42
"""


class ConverterTests(unittest.TestCase):
    def test_parse_sample(self):
        frame, unit = parse_csv_bytes(SAMPLE)
        self.assertEqual(unit, "MHz")
        self.assertEqual(len(frame), 2)
        self.assertAlmostEqual(frame.iloc[0]["Frequency (MHz)"], 140.0)

    def test_s11_matches_impedance_formula(self):
        frame, _ = parse_csv_bytes(SAMPLE)
        result = calculate_s_parameters(frame, 50.0)
        self.assertAlmostEqual(result.iloc[0]["S11 real"], 0.0828654143404, places=10)
        self.assertAlmostEqual(result.iloc[0]["S11 imag"], -0.521691268318, places=10)

    def test_touchstone_ri_and_ma_headers(self):
        frame, _ = parse_csv_bytes(SAMPLE)
        ri = make_s1p(frame, 50.0, "RI", "MHz", "sample.csv")
        ma = make_s1p(frame, 50.0, "MA", "GHz", "sample.csv")
        self.assertIn("# MHz S RI R 50", ri)
        self.assertIn("# GHz S MA R 50", ma)
        self.assertEqual(len([line for line in ri.splitlines() if not line.startswith(("!", "#"))]), 2)

    def test_markdown_wrapped_csv(self):
        markdown = b"| Freq(MHz),R(Ohm),jX(Ohm) |\n|---|---|---|\n| 145,-10,20 |\n"
        frame, _ = parse_csv_bytes(markdown)
        self.assertEqual(len(frame), 1)
        self.assertAlmostEqual(frame.iloc[0]["X (Ohm)"], 20.0)

    def test_frequency_unit_detection(self):
        data = b"Frequency(GHz),R(Ohm),X(Ohm)\n0.145,50,0\n"
        frame, unit = parse_csv_bytes(data)
        self.assertEqual(unit, "GHz")
        self.assertAlmostEqual(frame.iloc[0]["Frequency (MHz)"], 145.0)

    def test_mmana_gal_frequency_characteristics_export(self):
        data = (
            b"F (MHz),R (Ohm),jX (Ohm),SWR 50,Ga dBi,F/B dB\\n"
            b"145.0,49.99,-17.37,1.41,6.96,-1.29\\n"
            b"145.05,50.10,-16.80,1.40,6.97,-1.30\\n"
        )
        frame, unit = parse_csv_bytes(data)
        self.assertEqual(unit, "MHz")
        self.assertEqual(len(frame), 2)
        self.assertAlmostEqual(frame.iloc[0]["Frequency (MHz)"], 145.0)
        self.assertAlmostEqual(frame.iloc[0]["R (Ohm)"], 49.99)
        self.assertAlmostEqual(frame.iloc[0]["X (Ohm)"], -17.37)

    def test_mmana_gal_semicolon_and_decimal_comma(self):
        data = (
            "F (MHz);R (Ohm);jX (Ohm);SWR 50;Ga dBi;F/B dB\\n"
            "145,0;49,99;-17,37;1,41;6,96;-1,29\\n"
            "145,05;50,10;-16,80;1,40;6,97;-1,30\\n"
        ).encode("utf-8")
        frame, unit = parse_csv_bytes(data)
        self.assertEqual(unit, "MHz")
        self.assertEqual(len(frame), 2)
        self.assertAlmostEqual(frame.iloc[0]["Frequency (MHz)"], 145.0)
        self.assertAlmostEqual(frame.iloc[0]["R (Ohm)"], 49.99)
        self.assertAlmostEqual(frame.iloc[0]["X (Ohm)"], -17.37)


if __name__ == "__main__":
    unittest.main()
