import unittest
from scripts.analog_rf_cascade import run_analog_rf_cascade

class TestAnalogRfCascade(unittest.TestCase):
    def test_friis_nf_and_iip3_calculations(self):
        rep = run_analog_rf_cascade()
        self.assertEqual(rep["total_gain_db"], 22.0)
        self.assertAlmostEqual(rep["cascaded_noise_figure_db"], 2.94, places=2)
        self.assertAlmostEqual(rep["cascaded_iip3_dbm"], -3.02, places=2)
        self.assertAlmostEqual(rep["sfdr_1mhz_db"], 72.03, places=2)

if __name__ == "__main__":
    unittest.main()
