import unittest
from unittest.mock import patch

import earth_model


class ComputeGravityDetailsTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.object(earth_model, 'compute_egm96_undulation', return_value=18.0),
            patch.object(earth_model, 'compute_dem_height', return_value=125.0),
            patch.object(earth_model, 'is_ocean', return_value=False),
        ]
        for mocked in self.patches:
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_manual_orthometric_height_takes_precedence_without_geoid_subtraction(self):
        result = earth_model.compute_gravity_details(
            45.0, 30.0, altitude=140.0, orthometric_height=42.5
        )

        self.assertEqual(result.height_source, 'manual')
        self.assertEqual(result.orthometric_height, 42.5)
        self.assertEqual(result.geoid_undulation, 18.0)

    def test_gps_height_is_converted_from_ellipsoid_to_geoid(self):
        result = earth_model.compute_gravity_details(45.0, 30.0, altitude=140.0)

        self.assertEqual(result.height_source, 'gps')
        self.assertEqual(result.orthometric_height, 122.0)

    def test_missing_or_invalid_gps_height_uses_dem(self):
        for altitude in (None, 25000.0):
            with self.subTest(altitude=altitude):
                result = earth_model.compute_gravity_details(45.0, 30.0, altitude)
                self.assertEqual(result.height_source, 'dem')
                self.assertEqual(result.orthometric_height, 125.0)

    def test_invalid_manual_height_is_rejected(self):
        with self.assertRaises(ValueError):
            earth_model.compute_gravity_details(
                45.0, 30.0, orthometric_height=20000.1
            )

    def test_legacy_tuple_interface_is_preserved(self):
        result = earth_model.compute_gravity_details(45.0, 30.0, altitude=140.0)

        self.assertEqual(
            earth_model.compute_gravity(45.0, 30.0, 140.0),
            (result.gravity, result.orthometric_height, result.geoid_undulation),
        )

    def test_land_result_exposes_signed_components_and_delta_g(self):
        result = earth_model.compute_gravity_details(
            45.0, 30.0, orthometric_height=100.0
        )

        self.assertEqual(result.bouguer_model, 'crust')
        self.assertAlmostEqual(result.free_air_correction, -earth_model.FREE_AIR * 100.0)
        self.assertAlmostEqual(result.bouguer_correction, earth_model.BOUGUER_CRUST * 100.0)
        self.assertAlmostEqual(
            result.gravity,
            result.normal_gravity + result.free_air_correction + result.bouguer_correction,
        )
        self.assertAlmostEqual(result.delta_g_mgal, (result.gravity - result.normal_gravity) * 100000.0)

    def test_ocean_result_uses_water_bouguer_coefficient_and_signed_height(self):
        with patch.object(earth_model, 'is_ocean', return_value=True):
            result = earth_model.compute_gravity_details(
                45.0, 30.0, orthometric_height=-20.0
            )

        self.assertEqual(result.bouguer_model, 'water')
        self.assertAlmostEqual(result.free_air_correction, earth_model.FREE_AIR * 20.0)
        self.assertAlmostEqual(result.bouguer_correction, -earth_model.BOUGUER_WATER * 20.0)
        self.assertAlmostEqual(
            result.gravity,
            result.normal_gravity + result.free_air_correction + result.bouguer_correction,
        )
        self.assertAlmostEqual(result.delta_g_mgal, (result.gravity - result.normal_gravity) * 100000.0)


if __name__ == '__main__':
    unittest.main()
