import asyncio
import io
import logging
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from telegram import Bot, Update
from telegram.ext import Updater
from telegram.request import HTTPXRequest

import gravity_bot as bot
import prepare_data
from gravity_runtime import PendingStore, RateLimiter
from model_data import DEM_FILE, DEM_SHAPE, EGM96_FILE, EGM96_SHAPE
from safe_logging import RedactLogs


class StateTests(unittest.TestCase):
    def test_capacity_expiry_and_replacement(self):
        time = [0]
        store = PendingStore(capacity=2, ttl=10, clock=lambda: time[0])
        a, b, c = (10, 1, None), (11, 1, 2), (11, 2, None)
        first = store.start(a, 0, 0)
        self.assertTrue(store.claim(a, first))
        store.start(b, 1, 2)
        self.assertIsNone(store.start(c, 1, 2))
        replacement = store.start(a, 2, 3)
        store.finish(a, first)
        self.assertIs(store.get(a), replacement)
        time[0] = 10
        store.prune()
        self.assertEqual(len(store.entries), 0)

    def test_rate_limit_has_strict_capacity_and_frees_expired_entries(self):
        time = [0.]
        rates = RateLimiter(capacity=2, limit=2, window=1., clock=lambda: time[0])
        self.assertTrue(rates.allow(1))
        self.assertTrue(rates.allow(1))
        self.assertFalse(rates.allow(1))
        self.assertTrue(rates.allow(2))
        self.assertFalse(rates.allow(3))
        self.assertEqual(len(rates.buckets), 2)
        time[0] = 1.
        rates.prune()
        self.assertEqual(len(rates.buckets), 0)
        self.assertTrue(rates.allow(3))


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_calculations_off_loop_busy_and_shutdown(self):
        runtime = bot.Runtime(max_queued=1)
        runtime.start()
        self.addAsyncCleanup(runtime.stop)
        entered, finish = threading.Event(), threading.Event()

        def slow(*args):
            entered.set()
            finish.wait(3)
            return "OK"

        def work(uid):
            key = (uid, uid, None)
            return bot.Work(key, runtime.pending.start(key, 0, 0), None, AsyncMock())

        active, queued, rejected = (work(i) for i in range(3))
        with patch.object(bot, "_calculate_pending_location", side_effect=slow) as calc:
            self.assertIsNone(runtime.admit(active))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                self.assertIsNone(runtime.admit(queued))
                self.assertEqual(runtime.admit(rejected), bot._BUSY)
                self.assertFalse(rejected.pending.claimed)
                closing = asyncio.create_task(runtime.stop())
                await asyncio.sleep(0)
            finally:
                finish.set()
            await asyncio.wait_for(closing, timeout=2)
            calc.assert_called_once()
        active.send.assert_awaited_once()
        queued.send.assert_not_awaited()
        self.assertTrue(runtime.worker.done())
        self.assertTrue(runtime.janitor.done())
        self.assertFalse(runtime.pending.entries)
        self.assertTrue(runtime.queue.empty())

    async def test_idle_janitor_actually_releases_coordinates(self):
        time = [0.]
        pending = PendingStore(ttl=1, clock=lambda: time[0])
        runtime = bot.Runtime(pending=pending)
        runtime.start()
        self.addAsyncCleanup(runtime.stop)
        pending.start((1, 1, None), 0, 0)
        time[0] = 1.
        async def wait_for_cleanup():
            while pending.entries:
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait_for_cleanup(), timeout=3)

    async def test_pinned_updater_applies_backpressure_without_losing_batch(self):
        async def get_updates(**kwargs):
            if fake.get_updates.await_count == 1:
                return [Update(n) for n in (1, 2, 3)]
            if kwargs["timeout"] == 0:  # final offset acknowledgement on stop
                return []
            await asyncio.Future()

        fake = SimpleNamespace(
            initialize=AsyncMock(), shutdown=AsyncMock(),
            delete_webhook=AsyncMock(), get_updates=AsyncMock(side_effect=get_updates),
        )
        queue = asyncio.Queue(maxsize=1)
        updater = Updater(fake, queue)
        await updater.initialize()
        await updater.start_polling(poll_interval=0, timeout=1, bootstrap_retries=0)
        async def receive_batch():
            while not queue.full():
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(fake.get_updates.await_count, 1)
            received = []
            for _ in range(3):
                update = await queue.get()
                received.append(update.update_id)
                queue.task_done()
            self.assertEqual(received, [1, 2, 3])

        try:
            await asyncio.wait_for(receive_batch(), timeout=2)
        finally:
            await asyncio.wait_for(updater.stop(), timeout=2)
            await updater.shutdown()
        self.assertEqual(fake.get_updates.await_args.kwargs["offset"], 4)


class LoggingTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_httpx_and_ptb_logging_uses_redacted_sink(self):
        token = "123456:FIXTURE_TOKEN"
        proxy = "socks5://fixture-user:fixture%40password@proxy.example:1080"
        sink = io.StringIO()
        handler = logging.StreamHandler(sink)
        handler.addFilter(RedactLogs(token, proxy))
        root = logging.getLogger()
        previous = root.level
        previous_handlers = root.handlers[:]
        root.handlers[:] = [handler]
        root.setLevel(logging.DEBUG)
        request = HTTPXRequest(proxy=proxy)
        await request.shutdown()
        request._client = httpx.AsyncClient(
            trust_env=False,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={
                    "ok": True, "result": {"id": 123456, "first_name": "Fixture", "is_bot": True},
                })
            ),
        )
        # Disable the second, unused transport's environment proxy for this offline fixture.
        with patch.dict(os.environ, {}, clear=True):
            unused = HTTPXRequest()
        telegram_bot = Bot(token=token, request=request, get_updates_request=unused)
        try:
            await telegram_bot.get_me()
            logging.getLogger("httpcore").error("failed %s %s", token, proxy)
            logging.getLogger("fixture-app").warning("failed %s %s %s", token, proxy, "fixture@password")
        finally:
            await request.shutdown()
            await unused.shutdown()
            root.handlers[:] = previous_handlers
            root.setLevel(previous)
        output = sink.getvalue()
        self.assertIn("failed", output)
        for value in (token, "fixture-user", "fixture%40password", "fixture@password"):
            self.assertNotIn(value, output)


class DataReadinessTests(unittest.TestCase):
    def test_check_without_token_on_missing_valid_and_invalid_arrays(self):
        with tempfile.TemporaryDirectory() as root, patch.object(prepare_data, "DATA_DIR", root):
            path = Path(root)
            self.assertEqual(prepare_data.main(["--check"]), 1)
            np.save(path / EGM96_FILE, np.zeros(EGM96_SHAPE))
            np.save(path / DEM_FILE, np.zeros(DEM_SHAPE))
            self.assertEqual(prepare_data.main(["--check"]), 0)
            np.save(path / DEM_FILE, np.full(DEM_SHAPE, np.nan))
            self.assertEqual(prepare_data.main(["--check"]), 1)

    def test_invalid_fingerprint_does_not_replace_existing_data(self):
        with tempfile.TemporaryDirectory() as root, patch.object(prepare_data, "DATA_DIR", root):
            path = Path(root)
            np.save(path / EGM96_FILE, np.zeros(EGM96_SHAPE))
            before = (path / EGM96_FILE).read_bytes()
            (path / "EGM96_data.h").write_text("fixture", encoding="utf-8")
            self.assertEqual(
                prepare_data.main([str(path / "EGM96_data.h"), "--egm96-sha256", "0" * 64]), 1
            )
            self.assertEqual((path / EGM96_FILE).read_bytes(), before)
            self.assertFalse((path / DEM_FILE).exists())

    def test_main_checks_model_before_building_or_polling(self):
        with (
            patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123456:FIXTURE"}, clear=True),
            patch.object(bot, "load_model_data", side_effect=bot.ModelDataError("fixture")),
            patch.object(bot, "_build_application") as builder,
            patch.object(bot, "configure_logging"),
            self.assertRaises(SystemExit) as result,
        ):
            bot.main()
        self.assertEqual(result.exception.code, 1)
        builder.assert_not_called()
