import unittest
import os
import math
import tempfile
from unittest.mock import patch

import earth_model
import prepare_data
from model_data import validate_array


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


class DemGridSamplingTests(unittest.TestCase):
    def test_cell_center_returns_the_stored_sample(self):
        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        dem[40, 72] = 1234.5

        with patch.object(earth_model, '_DEM', dem):
            self.assertEqual(earth_model.compute_dem_height(49.5, 72.5), 1234.5)

    def test_midpoint_between_four_centers_is_bilinearly_interpolated(self):
        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        dem[40, 72] = 0.0
        dem[40, 73] = 10.0
        dem[41, 72] = 20.0
        dem[41, 73] = 30.0

        with patch.object(earth_model, '_DEM', dem):
            self.assertEqual(earth_model.compute_dem_height(49.0, 73.0), 15.0)

    def test_longitude_seam_interpolates_between_last_and_first_columns(self):
        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        dem[0, 359] = 2.0
        dem[0, 0] = 8.0
        dem[0, 179] = 10.0
        dem[0, 180] = 30.0

        with patch.object(earth_model, '_DEM', dem):
            self.assertAlmostEqual(earth_model.compute_dem_height(89.5, 0.0), 5.0)
            self.assertAlmostEqual(earth_model.compute_dem_height(89.5, -360.0), 5.0)
            self.assertAlmostEqual(earth_model.compute_dem_height(89.5, -180.0), 20.0)
            self.assertAlmostEqual(earth_model.compute_dem_height(89.5, 180.0), 20.0)

    def test_polar_edges_clamp_to_nearest_cell_center(self):
        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        dem[0, 10] = 123.0
        dem[179, 10] = 456.0

        with patch.object(earth_model, '_DEM', dem):
            self.assertEqual(earth_model.compute_dem_height(90.0, 10.5), 123.0)
            self.assertEqual(earth_model.compute_dem_height(-90.0, 10.5), 456.0)
            self.assertEqual(earth_model.compute_dem_height(-91.0, 10.5), 456.0)

    def test_non_finite_coordinates_are_rejected(self):
        for coordinates in ((float('nan'), 0.0), (0.0, float('inf'))):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                earth_model.compute_dem_height(*coordinates)

    def test_model_data_shapes_and_finite_values_are_validated(self):
        valid = earth_model.np.zeros((2, 4), dtype=earth_model.np.float64)
        self.assertIs(validate_array('test', valid, (2, 4)), valid)

        with self.assertRaisesRegex(ValueError, 'форма'):
            validate_array('test', valid, (3, 4))

        with self.assertRaisesRegex(ValueError, 'форма'):
            validate_array('egm96_coeff.npy', valid, (65342, 4))

        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        self.assertIs(validate_array('dem_1deg.npy', dem, (180, 360)), dem)
        with self.assertRaisesRegex(ValueError, 'форма'):
            validate_array('dem_1deg.npy', dem[:, :-1], (180, 360))

        invalid = valid.copy()
        invalid[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'конечные вещественные'):
            validate_array('test', invalid, (2, 4))

        complex_data = earth_model.np.zeros((2, 4), dtype=earth_model.np.complex128)
        with self.assertRaisesRegex(ValueError, 'вещественные'):
            validate_array('test', complex_data, (2, 4))

    def test_interpolated_dem_controls_ocean_and_bouguer_model(self):
        dem = earth_model.np.zeros((180, 360), dtype=earth_model.np.float32)
        dem[40, 72] = 4.0
        dem[40, 73] = 6.0

        with (
            patch.object(earth_model, '_DEM', dem),
            patch.object(earth_model, 'compute_egm96_undulation', return_value=0.0),
        ):
            ocean_result = earth_model.compute_gravity_details(49.5, 72.5)
            land_result = earth_model.compute_gravity_details(49.5, 73.5)

        self.assertEqual(ocean_result.orthometric_height, 4.0)
        self.assertEqual(ocean_result.bouguer_model, 'water')
        self.assertEqual(land_result.orthometric_height, 6.0)
        self.assertEqual(land_result.bouguer_model, 'crust')


class Egm96DataPreparationTests(unittest.TestCase):
    def test_valid_header_is_saved_with_the_expected_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, 'EGM96_data.h')
            records = ['{0,0,0,0}'] + ['{1,2,3,4}'] * (prepare_data._EGM96_RECORD_COUNT - 1)
            with open(source, 'w', encoding='utf-8') as header:
                header.write('{\n' + ',\n'.join(records) + '\n};\n')

            with patch.object(prepare_data, 'DATA_DIR', directory):
                result = prepare_data.convert_egm96_c_to_npy(source)

            self.assertEqual(result.shape, (prepare_data._EGM96_RECORD_COUNT, 4))
            self.assertEqual(
                earth_model.np.load(os.path.join(directory, 'egm96_coeff.npy')).shape,
                (prepare_data._EGM96_RECORD_COUNT, 4),
            )

    def test_invalid_header_is_rejected_without_overwriting_existing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, 'broken.h')
            destination = os.path.join(directory, 'egm96_coeff.npy')
            with open(source, 'w', encoding='utf-8') as header:
                header.write('{ {0,0,0,0}, {1,2,3,4} };')
            with open(destination, 'wb') as existing:
                existing.write(b'keep existing file')

            with patch.object(prepare_data, 'DATA_DIR', directory):
                with self.assertRaisesRegex(ValueError, 'число коэффициентов'):
                    prepare_data.convert_egm96_c_to_npy(source)

            with open(destination, 'rb') as existing:
                self.assertEqual(existing.read(), b'keep existing file')

    def test_missing_header_markers_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, 'broken.h')
            with open(source, 'w', encoding='utf-8') as header:
                header.write('no coefficient array here')

            with patch.object(prepare_data, 'DATA_DIR', directory):
                with self.assertRaisesRegex(ValueError, 'маркер начала'):
                    prepare_data.convert_egm96_c_to_npy(source)

    def test_malformed_record_and_missing_end_marker_are_rejected(self):
        for contents, expected_message in (
            ('{ {0,0,0,0}, {bad,2,3,4} };', 'Некорректное число'),
            ('{ {0,0,0,0}, {1,2,3,4}', 'конец массива'),
        ):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                source = os.path.join(directory, 'broken.h')
                with open(source, 'w', encoding='utf-8') as header:
                    header.write(contents)
                with patch.object(prepare_data, 'DATA_DIR', directory):
                    with self.assertRaisesRegex(ValueError, expected_message):
                        prepare_data.convert_egm96_c_to_npy(source)

    def test_main_uses_egm96_src_when_no_argument_is_given(self):
        with (
            patch.dict(os.environ, {'EGM96_SRC': '/tmp/egm96.h'}, clear=True),
            patch.object(prepare_data, 'convert_egm96_c_to_npy') as convert,
            patch.object(prepare_data, 'generate_dem_1deg'),
            patch.object(prepare_data, 'check_data'),
        ):
            prepare_data.main([])

        convert.assert_called_once_with('/tmp/egm96.h')

    def test_main_positional_source_overrides_egm96_src(self):
        with (
            patch.dict(os.environ, {'EGM96_SRC': '/tmp/env.h'}, clear=True),
            patch.object(prepare_data, 'convert_egm96_c_to_npy') as convert,
            patch.object(prepare_data, 'generate_dem_1deg'),
            patch.object(prepare_data, 'check_data'),
        ):
            prepare_data.main(['/tmp/argument.h'])

        convert.assert_called_once_with('/tmp/argument.h')

    def test_main_without_source_fails_before_dem_generation(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            patch.object(prepare_data, "DATA_DIR", directory),
            patch.object(prepare_data, 'generate_dem_1deg') as generate_dem,
        ):
            self.assertEqual(prepare_data.main([]), 1)
        generate_dem.assert_not_called()

    def test_only_dem_is_an_explicit_mode(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(prepare_data, 'convert_egm96_c_to_npy') as convert,
            patch.object(prepare_data, 'generate_dem_1deg') as generate_dem,
        ):
            self.assertEqual(prepare_data.main(["--dem-only"]), 0)
        convert.assert_not_called()
        generate_dem.assert_called_once_with()

    def test_first_dem_column_left_neighbor_does_not_wrap_to_360(self):
        dem = earth_model.np.full((180, 360), 123.0)
        with patch.object(earth_model, "_DEM", dem):
            self.assertEqual(earth_model.compute_dem_height(0, math.nextafter(0.5, 0.0)), 123.0)


if __name__ == '__main__':
    unittest.main()
