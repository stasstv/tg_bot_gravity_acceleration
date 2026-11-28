import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import earth_model
import gravity_bot


def make_pending(gps_altitude=120.0):
    return {
        "latitude": 55.75,
        "longitude": 37.62,
        "gps_altitude": gps_altitude,
        "callback_id": "a" * 32,
    }


class TelegramProxyConfigTests(unittest.TestCase):
    def test_missing_or_empty_proxy_keeps_direct_connection(self):
        with patch.dict(gravity_bot.os.environ, {}, clear=True):
            self.assertIsNone(gravity_bot._get_telegram_proxy_url())

        with patch.dict(gravity_bot.os.environ, {"TELEGRAM_PROXY_URL": "  "}, clear=True):
            self.assertIsNone(gravity_bot._get_telegram_proxy_url())

    def test_valid_proxy_url_with_encoded_credentials_is_returned(self):
        proxy_url = "socks5://my-user:p%40ssword@proxy.example:1080"
        with patch.dict(gravity_bot.os.environ, {"TELEGRAM_PROXY_URL": proxy_url}, clear=True):
            self.assertEqual(gravity_bot._get_telegram_proxy_url(), proxy_url)

    def test_invalid_proxy_urls_are_rejected_without_leaking_credentials(self):
        invalid_urls = (
            "socks4://secret:password@proxy.example:1080",
            "socks5://secret:password@proxy.example",
            "socks5://secret:password@proxy.example:70000",
            "socks5://secret@proxy.example:1080",
            "socks5://secret:password@proxy.example:1080/path",
        )
        for proxy_url in invalid_urls:
            with self.subTest(proxy_url=proxy_url):
                with patch.dict(
                    gravity_bot.os.environ,
                    {"TELEGRAM_PROXY_URL": proxy_url},
                    clear=True,
                ):
                    with self.assertRaises(ValueError) as raised:
                        gravity_bot._get_telegram_proxy_url()
                self.assertNotIn("secret", str(raised.exception))
                self.assertNotIn("password", str(raised.exception))

    def test_proxy_requires_socks_support(self):
        proxy_url = "socks5://secret:password@proxy.example:1080"
        with (
            patch.dict(gravity_bot.os.environ, {"TELEGRAM_PROXY_URL": proxy_url}, clear=True),
            patch.object(gravity_bot, "find_spec", return_value=None),
        ):
            with self.assertRaises(ValueError) as raised:
                gravity_bot._get_telegram_proxy_url()
        self.assertNotIn("secret", str(raised.exception))
        self.assertNotIn("password", str(raised.exception))

    def test_application_builder_configures_both_proxy_transports(self):
        builder = Mock()
        builder.token.return_value = builder
        builder.proxy.return_value = builder
        builder.get_updates_proxy.return_value = builder
        application = object()
        builder.build.return_value = application

        with patch.object(gravity_bot, "ApplicationBuilder", return_value=builder):
            result = gravity_bot._build_application(
                "telegram-token", "socks5://user:password@proxy.example:1080"
            )

        self.assertIs(result, application)
        builder.token.assert_called_once_with("telegram-token")
        builder.proxy.assert_called_once_with("socks5://user:password@proxy.example:1080")
        builder.get_updates_proxy.assert_called_once_with(
            "socks5://user:password@proxy.example:1080"
        )

    def test_application_builder_keeps_default_transports_without_proxy(self):
        builder = Mock()
        builder.token.return_value = builder
        application = object()
        builder.build.return_value = application

        with patch.object(gravity_bot, "ApplicationBuilder", return_value=builder):
            result = gravity_bot._build_application("telegram-token")

        self.assertIs(result, application)
        builder.token.assert_called_once_with("telegram-token")
        builder.proxy.assert_not_called()
        builder.get_updates_proxy.assert_not_called()

    def test_builder_errors_do_not_log_proxy_credentials(self):
        builder = Mock()
        builder.token.return_value = builder
        builder.proxy.side_effect = ValueError(
            "invalid socks5://secret:password@proxy.example:1080"
        )

        with (
            patch.object(gravity_bot, "ApplicationBuilder", return_value=builder),
            self.assertLogs(gravity_bot.logger, level="ERROR") as captured,
        ):
            with self.assertRaises(SystemExit):
                gravity_bot._build_application(
                    "telegram-token", "socks5://secret:password@proxy.example:1080"
                )

        self.assertNotIn("secret", " ".join(captured.output))
        self.assertNotIn("password", " ".join(captured.output))

    def test_application_build_error_is_not_reported_as_proxy_error(self):
        builder = Mock()
        builder.token.return_value = builder
        builder.proxy.return_value = builder
        builder.get_updates_proxy.return_value = builder
        builder.build.side_effect = RuntimeError("application build failed")

        with (
            patch.object(gravity_bot, "ApplicationBuilder", return_value=builder),
            patch.object(gravity_bot.logger, "error") as log_error,
            self.assertRaisesRegex(RuntimeError, "application build failed"),
        ):
            gravity_bot._build_application("telegram-token", "socks5://proxy.example:1080")

        log_error.assert_not_called()

    def test_missing_token_exits_with_nonzero_status(self):
        with (
            patch.dict(gravity_bot.os.environ, {}, clear=True),
            self.assertLogs(gravity_bot.logger, level="ERROR"),
            self.assertRaises(SystemExit) as raised,
        ):
            gravity_bot.main()

        self.assertEqual(raised.exception.code, 1)


class HeightInputHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def test_location_prompts_and_stores_pending_coordinates(self):
        message = SimpleNamespace(
            location=SimpleNamespace(latitude=55.75, longitude=37.62, altitude=120.0),
            reply_text=AsyncMock(),
        )
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=70001),
            message=message,
        )
        context = SimpleNamespace(user_data={})

        with patch.object(gravity_bot, '_rate_limit', return_value=True):
            await gravity_bot.location_handler(update, context)

        pending = context.user_data[gravity_bot._PENDING_LOCATION_KEY]
        self.assertEqual(
            {key: pending[key] for key in ("latitude", "longitude", "gps_altitude")},
            {key: make_pending()[key] for key in ("latitude", "longitude", "gps_altitude")},
        )
        callback_data = message.reply_text.await_args.kwargs[
            'reply_markup'
        ].inline_keyboard[0][0].callback_data
        self.assertEqual(callback_data, gravity_bot._AUTO_CALLBACK_PREFIX + pending['callback_id'])
        message.reply_text.assert_awaited_once()
        self.assertIsNotNone(message.reply_text.await_args.kwargs['reply_markup'])

    async def test_manual_height_accepts_decimal_comma_and_clears_pending(self):
        message = SimpleNamespace(text='321,5', reply_text=AsyncMock())
        update = SimpleNamespace(effective_message=message)
        pending = make_pending()
        context = SimpleNamespace(user_data={gravity_bot._PENDING_LOCATION_KEY: pending})

        with patch.object(gravity_bot, '_calculate_pending_location', return_value='result') as calc:
            await gravity_bot.manual_height_handler(update, context)

        calc.assert_called_once_with(pending, orthometric_height=321.5)
        self.assertNotIn(gravity_bot._PENDING_LOCATION_KEY, context.user_data)
        message.reply_text.assert_awaited_once_with('result')

    async def test_invalid_manual_height_keeps_pending_and_does_not_calculate(self):
        for text in ('not a number', '20000.1'):
            with self.subTest(text=text):
                message = SimpleNamespace(text=text, reply_text=AsyncMock())
                update = SimpleNamespace(effective_message=message)
                pending = make_pending()
                context = SimpleNamespace(user_data={gravity_bot._PENDING_LOCATION_KEY: pending})

                with patch.object(gravity_bot, '_calculate_pending_location') as calc:
                    await gravity_bot.manual_height_handler(update, context)

                calc.assert_not_called()
                self.assertIs(context.user_data[gravity_bot._PENDING_LOCATION_KEY], pending)
                message.reply_text.assert_awaited_once()

    async def test_automatic_choice_uses_pending_gps_or_missing_altitude(self):
        for gps_altitude in (120.0, None):
            with self.subTest(gps_altitude=gps_altitude):
                pending = make_pending(gps_altitude)
                context = SimpleNamespace(user_data={gravity_bot._PENDING_LOCATION_KEY: pending})
                query = SimpleNamespace(
                    data=gravity_bot._AUTO_CALLBACK_PREFIX + pending['callback_id'],
                    answer=AsyncMock(),
                    edit_message_text=AsyncMock(),
                )
                update = SimpleNamespace(callback_query=query)

                with patch.object(gravity_bot, '_calculate_pending_location', return_value='result') as calc:
                    await gravity_bot.automatic_height_callback(update, context)

                calc.assert_called_once_with(pending)
                query.answer.assert_awaited_once()
                query.edit_message_text.assert_awaited_once_with('result')
                self.assertNotIn(gravity_bot._PENDING_LOCATION_KEY, context.user_data)

    async def test_new_location_replaces_pending_request(self):
        message = SimpleNamespace(
            location=SimpleNamespace(latitude=1.0, longitude=2.0, altitude=None),
            reply_text=AsyncMock(),
        )
        update = SimpleNamespace(effective_user=SimpleNamespace(id=70002), message=message)
        context = SimpleNamespace(user_data={gravity_bot._PENDING_LOCATION_KEY: make_pending()})

        with patch.object(gravity_bot, '_rate_limit', return_value=True):
            await gravity_bot.location_handler(update, context)

        self.assertEqual(
            {
                key: context.user_data[gravity_bot._PENDING_LOCATION_KEY][key]
                for key in ("latitude", "longitude", "gps_altitude")
            },
            {"latitude": 1.0, "longitude": 2.0, "gps_altitude": None},
        )

    async def test_old_location_button_does_not_calculate_new_pending_location(self):
        context = SimpleNamespace(user_data={})
        first_message = SimpleNamespace(
            location=SimpleNamespace(latitude=10.0, longitude=20.0, altitude=None),
            reply_text=AsyncMock(),
        )
        first_update = SimpleNamespace(effective_user=SimpleNamespace(id=70003), message=first_message)
        second_message = SimpleNamespace(
            location=SimpleNamespace(latitude=30.0, longitude=40.0, altitude=None),
            reply_text=AsyncMock(),
        )
        second_update = SimpleNamespace(effective_user=SimpleNamespace(id=70003), message=second_message)

        with patch.object(gravity_bot, '_rate_limit', return_value=True):
            await gravity_bot.location_handler(first_update, context)
            old_callback_data = first_message.reply_text.await_args.kwargs[
                'reply_markup'
            ].inline_keyboard[0][0].callback_data
            await gravity_bot.location_handler(second_update, context)

        newest_pending = context.user_data[gravity_bot._PENDING_LOCATION_KEY]
        query = SimpleNamespace(
            data=old_callback_data,
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)

        with patch.object(gravity_bot, '_calculate_pending_location') as calculate:
            await gravity_bot.automatic_height_callback(update, context)

        calculate.assert_not_called()
        self.assertIs(context.user_data[gravity_bot._PENDING_LOCATION_KEY], newest_pending)
        query.edit_message_text.assert_awaited_once_with(
            "Запрос устарел. Отправьте геолокацию ещё раз."
        )

    async def test_automatic_callback_without_pending_location_is_rejected(self):
        query = SimpleNamespace(
            data=gravity_bot._AUTO_CALLBACK_PREFIX + 'b' * 32,
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        update = SimpleNamespace(callback_query=query)
        context = SimpleNamespace(user_data={})

        with patch.object(gravity_bot, '_calculate_pending_location') as calculate:
            await gravity_bot.automatic_height_callback(update, context)

        calculate.assert_not_called()
        query.edit_message_text.assert_awaited_once_with(
            "Запрос устарел. Отправьте геолокацию ещё раз."
        )


class GravityResponseTests(unittest.IsolatedAsyncioTestCase):
    def make_result(self, height_source, bouguer_model='water'):
        return gravity_bot.GravityResult(
            gravity=9.80123,
            orthometric_height=123.4,
            geoid_undulation=17.16,
            normal_gravity=9.8,
            height_source=height_source,
            free_air_correction=-0.00038,
            bouguer_correction=0.00002,
            bouguer_model=bouguer_model,
            delta_g_mgal=123.0,
        )

    def test_response_shows_manual_source_signed_corrections_and_delta_g(self):
        response = gravity_bot._format_gravity_result(
            55.75, 37.62, self.make_result('manual')
        )

        self.assertIn('Высота (введена пользователем, над уровнем моря): 123.4 м', response)
        self.assertIn('free-air: -0.00038 м/с2', response)
        self.assertIn('Bouguer (вода): +0.00002 м/с2', response)
        self.assertIn('Отклонение Δg: +123.0 мГал', response)

    def test_response_identifies_gps_and_synthetic_dem_sources(self):
        gps_response = gravity_bot._format_gravity_result(
            55.75, 37.62, self.make_result('gps'), gps_altitude=140.56
        )
        dem_response = gravity_bot._format_gravity_result(
            55.75, 37.62, self.make_result('dem')
        )

        self.assertIn('Высота GPS (эллипсоид WGS84): 140.6 м', gps_response)
        self.assertIn('Высота над уровнем моря (синтетическая DEM, оценка): 123 м', dem_response)

    async def test_start_and_help_describe_height_choice_and_delta_g(self):
        for command in (gravity_bot.start, gravity_bot.help_command):
            with self.subTest(command=command.__name__):
                message = SimpleNamespace(reply_text=AsyncMock())
                update = SimpleNamespace(message=message)
                await command(update, SimpleNamespace())
                text = message.reply_text.await_args.args[0]
                self.assertIn('высоту над уровнем моря', text)
                self.assertIn('Δg', text)

    def test_manual_and_automatic_calculations_render_the_selected_source(self):
        pending = make_pending(gps_altitude=140.0)
        with (
            patch.object(earth_model, 'compute_egm96_undulation', return_value=18.0),
            patch.object(earth_model, 'is_ocean', return_value=False),
        ):
            manual = gravity_bot._calculate_pending_location(
                pending, orthometric_height=100.0
            )
            automatic = gravity_bot._calculate_pending_location(pending)

        self.assertIn('Высота (введена пользователем, над уровнем моря): 100.0 м', manual)
        self.assertIn('Высота GPS (эллипсоид WGS84): 140.0 м', automatic)
        self.assertIn('Высота над уровнем моря: 122.0 м', automatic)
        self.assertIn('Bouguer (земная кора):', manual)
        self.assertIn('Отклонение Δg:', manual)


if __name__ == '__main__':
    unittest.main()
