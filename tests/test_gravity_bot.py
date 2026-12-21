import asyncio
import threading
import unittest

from telegram import Message, Update
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import earth_model
import gravity_bot


def mock_builder():
    builder = Mock()
    for name in ("token", "update_queue", "post_init", "post_stop", "post_shutdown"):
        getattr(builder, name).return_value = builder
    return builder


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
        builder = mock_builder()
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
        builder = mock_builder()
        application = object()
        builder.build.return_value = application

        with patch.object(gravity_bot, "ApplicationBuilder", return_value=builder):
            result = gravity_bot._build_application("telegram-token")

        self.assertIs(result, application)
        builder.token.assert_called_once_with("telegram-token")
        builder.proxy.assert_not_called()
        builder.get_updates_proxy.assert_not_called()

    def test_builder_errors_do_not_log_proxy_credentials(self):
        builder = mock_builder()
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
        builder = mock_builder()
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
            patch.object(gravity_bot, "configure_logging"),
            self.assertRaises(SystemExit) as raised,
        ):
            gravity_bot.main()

        self.assertEqual(raised.exception.code, 1)


class HeightInputHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runtime = gravity_bot.Runtime()
        self.runtime.start()
        self.addAsyncCleanup(self.runtime.stop)
        self.context = SimpleNamespace(bot_data={gravity_bot._RUNTIME_KEY: self.runtime})

    def update(self, chat=42, user=7, thread=None, **fields):
        message = SimpleNamespace(
            reply_text=AsyncMock(), is_topic_message=thread is not None, message_thread_id=thread, **fields
        )
        return SimpleNamespace(
            effective_user=SimpleNamespace(id=user),
            effective_chat=SimpleNamespace(id=chat),
            effective_message=message,
        )

    async def location(self, latitude=55.75, **kwargs):
        update = self.update(location=SimpleNamespace(latitude=latitude, longitude=37.62), **kwargs)
        await gravity_bot.location_handler(update, self.context)
        return update.effective_message.reply_text

    def callback(self, data, **kwargs):
        update = self.update(**kwargs)
        update.callback_query = SimpleNamespace(
            data=data, answer=AsyncMock(), edit_message_text=AsyncMock()
        )
        return update

    async def test_real_telegram_location_without_altitude(self):
        update = Update.de_json(
            {
                "update_id": 1,
                "message": {
                    "message_id": 1, "date": 1,
                    "chat": {"id": 42, "type": "private"},
                    "from": {"id": 7, "first_name": "Fixture", "is_bot": False},
                    "location": {"latitude": 55.75, "longitude": 37.62},
                },
            }, None,
        )
        self.assertFalse(hasattr(update.message.location, "altitude"))
        with patch.object(Message, "reply_text", new_callable=AsyncMock) as reply:
            await gravity_bot.location_handler(update, self.context)
        pending = self.runtime.pending.get((42, 7, None))
        self.assertEqual(pending.latitude, 55.75)
        self.assertEqual(
            reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data,
            gravity_bot._AUTO_CALLBACK_PREFIX + pending.callback_id,
        )
        self.assertIn("синтетической DEM", reply.await_args.args[0])

    async def test_manual_height_accepts_decimal_comma_and_clears_pending(self):
        await self.location()
        update = self.update(text="42,5")
        with patch.object(gravity_bot, "_calculate_pending_location", return_value="result") as calc:
            await gravity_bot.manual_height_handler(update, self.context)
            await self.runtime.queue.join()
        self.assertEqual(calc.call_args.args[1], 42.5)
        update.effective_message.reply_text.assert_awaited_once_with("result")
        self.assertIsNone(self.runtime.pending.get((42, 7, None)))

    async def test_invalid_manual_height_keeps_pending_and_does_not_calculate(self):
        await self.location()
        for value in ("oops", "nan", "inf", "20001"):
            update = self.update(text=value)
            await gravity_bot.manual_height_handler(update, self.context)
            update.effective_message.reply_text.assert_awaited_once()
        self.assertIsNotNone(self.runtime.pending.get((42, 7, None)))
        self.assertTrue(self.runtime.queue.empty())

    async def test_automatic_choice_uses_dem_path_and_clears_pending(self):
        await self.location()
        pending = self.runtime.pending.get((42, 7, None))
        update = self.callback(gravity_bot._AUTO_CALLBACK_PREFIX + pending.callback_id)
        with patch.object(gravity_bot, "_calculate_pending_location", return_value="DEM result") as calc:
            await gravity_bot.automatic_height_callback(update, self.context)
            await self.runtime.queue.join()
        calc.assert_called_once_with(pending, None)
        update.callback_query.edit_message_text.assert_awaited_once_with("DEM result")
        self.assertIsNone(self.runtime.pending.get((42, 7, None)))

    async def test_wrong_chat_thread_or_user_cannot_consume(self):
        await self.location(chat=-42, thread=10)
        pending = self.runtime.pending.get((-42, 7, 10))
        for kw in ({"chat": 42}, {"chat": -42, "thread": 11}, {"chat": -42, "thread": 10, "user": 8}):
            update = self.update(text="42", **kw)
            await gravity_bot.manual_height_handler(update, self.context)
            update.effective_message.reply_text.assert_not_awaited()
            callback = self.callback(gravity_bot._AUTO_CALLBACK_PREFIX + pending.callback_id, **kw)
            await gravity_bot.automatic_height_callback(callback, self.context)
            callback.callback_query.answer.assert_awaited_once_with(gravity_bot._STALE, show_alert=True)
        self.assertIs(self.runtime.pending.get((-42, 7, 10)), pending)

    async def test_old_button_does_not_consume_new_location(self):
        await self.location()
        old = self.runtime.pending.get((42, 7, None))
        await self.location(latitude=54)
        update = self.callback(gravity_bot._AUTO_CALLBACK_PREFIX + old.callback_id)
        await gravity_bot.automatic_height_callback(update, self.context)
        self.assertEqual(self.runtime.pending.get((42, 7, None)).latitude, 54)
        update.callback_query.edit_message_text.assert_not_awaited()

    async def test_plain_text_does_not_create_user_state(self):
        update = self.update(text="42")
        for uid in range(6000):
            update.effective_user.id = uid
            await gravity_bot.manual_height_handler(update, self.context)
        update.effective_message.reply_text.assert_not_awaited()
        self.assertFalse(self.runtime.pending.entries)
        self.assertFalse(self.runtime.rates.buckets)

    async def test_claim_once_and_replacement_not_removed_by_inflight_calculation(self):
        await self.location()
        pending = self.runtime.pending.get((42, 7, None))
        started, release = threading.Event(), threading.Event()

        def slow(*args):
            started.set()
            release.wait(timeout=5)
            return "old"

        manual = self.update(text="42")
        callback = self.callback(gravity_bot._AUTO_CALLBACK_PREFIX + pending.callback_id)
        with patch.object(gravity_bot, "_calculate_pending_location", side_effect=slow) as calc:
            await gravity_bot.manual_height_handler(manual, self.context)
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 1))
                await gravity_bot.automatic_height_callback(callback, self.context)
                self.assertIn("уже", callback.callback_query.answer.await_args.args[0])
                await self.location(latitude=54)
            finally:
                release.set()
            await self.runtime.queue.join()
        calc.assert_called_once()
        self.assertEqual(self.runtime.pending.get((42, 7, None)).latitude, 54)
        manual.effective_message.reply_text.assert_not_awaited()

    async def test_temporary_failure_releases_claim_for_retry(self):
        await self.location()
        pending = self.runtime.pending.get((42, 7, None))
        update = self.update(text="42")
        with patch.object(gravity_bot, "_calculate_pending_location", side_effect=RuntimeError("test")):
            await gravity_bot.manual_height_handler(update, self.context)
            await self.runtime.queue.join()
        update.effective_message.reply_text.assert_awaited_once_with(gravity_bot._FAILED)
        self.assertFalse(pending.claimed)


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

    def test_response_identifies_synthetic_dem_source(self):
        dem_response = gravity_bot._format_gravity_result(55.75, 37.62, self.make_result('dem'))
        self.assertIn('Высота над уровнем моря (синтетическая DEM, оценка): 123 м', dem_response)

    async def test_start_and_help_describe_height_choice_and_delta_g(self):
        for command in (gravity_bot.start, gravity_bot.help_command):
            with self.subTest(command=command.__name__):
                message = SimpleNamespace(reply_text=AsyncMock())
                update = SimpleNamespace(effective_message=message)
                await command(update, SimpleNamespace())
                text = message.reply_text.await_args.args[0]
                self.assertIn('высоту над уровнем моря', text)
                self.assertIn('Δg', text)

    def test_manual_and_automatic_calculations_render_the_selected_source(self):
        pending = gravity_bot.Pending(55.75, 37.62, "a" * 32, 500.0)
        with (
            patch.object(earth_model, 'compute_egm96_undulation', return_value=18.0),
            patch.object(earth_model, 'is_ocean', return_value=False),
            patch.object(earth_model, 'compute_dem_height', return_value=122.0),
        ):
            manual = gravity_bot._calculate_pending_location(
                pending, orthometric_height=100.0
            )
            automatic = gravity_bot._calculate_pending_location(pending)

        self.assertIn('Высота (введена пользователем, над уровнем моря): 100.0 м', manual)
        self.assertIn('Высота над уровнем моря (синтетическая DEM, оценка): 122 м', automatic)
        self.assertIn('Bouguer (земная кора):', manual)
        self.assertIn('Отклонение Δg:', manual)


if __name__ == '__main__':
    unittest.main()
