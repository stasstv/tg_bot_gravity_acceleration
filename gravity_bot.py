import asyncio
import logging
import os
from importlib.util import find_spec
from urllib.parse import urlsplit
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

from earth_model import (
    GravityResult,
    compute_gravity_details,
    is_valid_orthometric_height,
    load_model_data,
)

from gravity_runtime import Pending, PendingStore, RateLimiter, RequestKey
from model_data import ModelDataError
from safe_logging import configure_logging

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

_AUTO_CALLBACK_PREFIX = "gravity:auto:"
_RUNTIME_KEY = "gravity_runtime"
_BUSY = "Бот занят. Попробуйте ещё раз через несколько секунд."
_STALE = "Запрос устарел. Отправьте геолокацию ещё раз."
_FAILED = "Не удалось выполнить расчёт. Попробуйте ещё раз."
_UPDATE_QUEUE_SIZE = 64
_CALC_QUEUE_SIZE = 32


@dataclass
class Work:
    key: RequestKey
    pending: Pending
    height: float | None
    send: Callable[[str], Awaitable[object]]


class Runtime:
    def __init__(
        self, pending: PendingStore | None = None, rates: RateLimiter | None = None,
        max_queued: int = _CALC_QUEUE_SIZE,
    ):
        self.pending = pending if pending is not None else PendingStore()
        self.rates = rates if rates is not None else RateLimiter()
        self.queue: asyncio.Queue[Work | None] = asyncio.Queue(maxsize=max_queued)
        self.worker: asyncio.Task | None = None
        self.janitor: asyncio.Task | None = None
        self.closing = False

    def start(self) -> None:
        self.worker = asyncio.create_task(self._run(), name="gravity-worker")
        self.janitor = asyncio.create_task(self._cleanup(), name="gravity-cleanup")

    def admit(self, work: Work) -> str | None:
        if self.closing or self.queue.full():
            return _BUSY
        if not self.pending.claim(work.key, work.pending):
            return "Для этой геолокации расчёт уже выполняется."
        self.queue.put_nowait(work)
        return None

    async def _cleanup(self) -> None:
        while True:
            await asyncio.sleep(1)
            self.pending.prune()
            self.rates.prune()

    async def _run(self) -> None:
        while True:
            work = await self.queue.get()
            try:
                if work is None:
                    return
                if self.closing or self.pending.get(work.key) is not work.pending:
                    continue
                try:
                    response = await asyncio.to_thread(_calculate_pending_location, work.pending, work.height)
                    if self.pending.get(work.key) is work.pending:
                        await work.send(response)
                except Exception as error:
                    logger.warning("Не удалось выполнить или отправить расчёт (%s).", type(error).__name__)
                    if self.pending.get(work.key) is work.pending:
                        try:
                            await work.send(_FAILED)
                        except Exception:
                            logger.warning("Не удалось отправить уведомление об ошибке расчёта.")
                    self.pending.finish(work.key, work.pending, retry=True)
                else:
                    self.pending.finish(work.key, work.pending)
            finally:
                self.queue.task_done()

    async def stop(self) -> None:
        if self.closing:
            return
        self.closing = True
        if self.janitor is not None:
            self.janitor.cancel()
            await asyncio.gather(self.janitor, return_exceptions=True)
        # Discard work not yet started; let at most one running calculation finish.
        while not self.queue.empty():
            self.queue.get_nowait()
            self.queue.task_done()
        if self.worker is not None:
            self.queue.put_nowait(None)
            await self.worker
        self.pending.entries.clear()
        self.rates.buckets.clear()


async def _start_runtime(app) -> None:
    app.bot_data[_RUNTIME_KEY] = runtime = Runtime()
    runtime.start()


async def _stop_runtime(app) -> None:
    runtime = app.bot_data.pop(_RUNTIME_KEY, None)
    if runtime is not None:
        await runtime.stop()


def _request_key(update: Update) -> RequestKey | None:
    user, chat, message = update.effective_user, update.effective_chat, update.effective_message
    if user is None or chat is None or message is None:
        return None
    thread = getattr(message, "message_thread_id", None) if getattr(message, "is_topic_message", False) else None
    return (chat.id, user.id, thread)


def _get_telegram_proxy_url() -> str | None:
    proxy_url = os.getenv("TELEGRAM_PROXY_URL", "").strip()
    if not proxy_url:
        return None

    error_message = (
        "Некорректный TELEGRAM_PROXY_URL: ожидается корректный URL SOCKS5 "
        "с адресом и портом"
    )
    try:
        parsed = urlsplit(proxy_url)
        port = parsed.port
    except ValueError:
        raise ValueError(error_message) from None

    has_credentials = parsed.username is not None or parsed.password is not None
    valid_credentials = (
        not has_credentials
        or bool(parsed.username and parsed.password)
    )
    if (
        parsed.scheme != "socks5"
        or not parsed.hostname
        or port is None
        or not 1 <= port <= 65535
        or not valid_credentials
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(error_message)

    if find_spec("socksio") is None:
        raise ValueError(
            "Для SOCKS5-прокси не установлена SOCKS-поддержка; "
            "установите зависимости из requirements.txt"
        )

    return proxy_url


def _build_application(token: str, proxy_url: str | None = None):
    builder = (
        ApplicationBuilder().token(token).update_queue(asyncio.Queue(maxsize=_UPDATE_QUEUE_SIZE))
        .post_init(_start_runtime).post_stop(_stop_runtime).post_shutdown(_stop_runtime)
    )
    if proxy_url is None:
        return builder.build()

    try:
        builder = builder.proxy(proxy_url).get_updates_proxy(proxy_url)
    except Exception:
        logger.error(
            "Не удалось настроить SOCKS5-прокси; проверьте URL и установленные зависимости"
        )
        raise SystemExit(1) from None
    return builder.build()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Привет! Я бот для расчета ускорения свободного падения.\n\n"
        "Отправь мне свое местоположение (геолокацию), и я рассчитаю:\n"
        "• Ускорение свободного падения (g)\n"
        "• Высоту над уровнем моря\n"
        "• Ундуляцию геоида EGM96\n"
        "• Отклонение от нормальной гравитации (Δg)\n\n"
        "После отправки геолокации можно указать известную высоту над уровнем моря "
        "или продолжить автоматически.\n\n"
        "Модель: WGS84 + Сомильяна + EGM96 (360) + поправка Буге"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Как использовать:\n"
        "1. Отправьте свое местоположение через кнопку скрепки 📎\n"
        "2. После геолокации укажите известную высоту над уровнем моря в метрах "
        "или нажмите «Продолжить автоматически»\n"
        "3. Ручная высота имеет приоритет; автоматически используется синтетическая DEM\n"
        "4. Допустимый диапазон высоты: от -500 до 20000 м\n\n"
        "В ответе указаны итоговое ускорение, высота, ундуляция EGM96, "
        "поправки и Δg относительно нормальной гравитации в мГал.\n\n"
        "Команды:\n"
        "/start - Начать работу\n"
        "/help - Справка\n\n"
        "Модели:\n"
        "• Референц-эллипсоид: WGS84 (G873)\n"
        "• Гравитация: Сомильяна (Somigliana)\n"
        "• Геоид: EGM96 (360x360)\n"
        "• Рельеф: синтетическая DEM 1x1 (оценка, не измерение)\n"
        "• Поправки: free-air + Bouguer"
    )


async def location_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    key = _request_key(update)
    if key is None:
        return
    runtime: Runtime = context.bot_data[_RUNTIME_KEY]
    message = update.effective_message
    if not runtime.rates.allow(key[1]):
        await message.reply_text("Слишком много запросов. Подождите немного.")
        return
    loc = message.location
    lat, lon = loc.latitude, loc.longitude
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        await message.reply_text("Некорректные координаты: широта от −90 до 90, долгота от −180 до 180.")
        return
    pending = runtime.pending.start(key, lat, lon)
    if pending is None:
        await message.reply_text(_BUSY)
        return
    keyboard = InlineKeyboardMarkup(
        [[InlineKeyboardButton("Продолжить автоматически", callback_data=_AUTO_CALLBACK_PREFIX + pending.callback_id)]]
    )
    try:
        await message.reply_text(
            "Если известна высота над уровнем моря, отправьте её в метрах.\n"
            "Или продолжите автоматически: будет использована оценка по синтетической DEM.",
            reply_markup=keyboard,
        )
    except Exception:
        runtime.pending.finish(key, pending)
        raise


def _format_gravity_result(
    latitude: float,
    longitude: float,
    result: GravityResult,
) -> str:
    lines = [f"Координаты: {latitude:.4f}, {longitude:.4f}"]

    if result.height_source == "manual":
        lines.append(f"Высота (введена пользователем, над уровнем моря): {result.orthometric_height:.1f} м")
    else:
        lines.append(
            f"Высота над уровнем моря (синтетическая DEM, оценка): "
            f"{result.orthometric_height:.0f} м"
        )

    lines.append(f"Ундуляция геоида EGM96: {result.geoid_undulation:.2f} м")
    lines.append(f"Ускорение свободного падения: {result.gravity:.5f} м/с2")
    lines.append(f"  нормальная гравитация (Сомильяна): {result.normal_gravity:.5f} м/с2")
    lines.append(f"  free-air: {result.free_air_correction:+.5f} м/с2")
    bouguer_name = "вода" if result.bouguer_model == "water" else "земная кора"
    lines.append(f"  Bouguer ({bouguer_name}): {result.bouguer_correction:+.5f} м/с2")
    lines.append(f"Отклонение Δg: {result.delta_g_mgal:+.1f} мГал")
    return "\n".join(lines)


def _calculate_pending_location(pending: Pending, orthometric_height: float | None = None) -> str:
    result = compute_gravity_details(
        pending.latitude, pending.longitude, orthometric_height=orthometric_height
    )
    return _format_gravity_result(pending.latitude, pending.longitude, result)


async def manual_height_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    key = _request_key(update)
    if key is None:
        return
    runtime: Runtime = context.bot_data[_RUNTIME_KEY]
    pending = runtime.pending.get(key)
    if pending is None:
        return
    message = update.effective_message
    try:
        height = float(message.text.strip().replace(",", "."))
    except (AttributeError, ValueError):
        height = None
    if not is_valid_orthometric_height(height):
        await message.reply_text(
            "Введите высоту над уровнем моря числом от -500 до 20000 м "
            "(можно использовать запятую) или нажмите «Продолжить автоматически»."
        )
        return
    reason = runtime.admit(Work(key, pending, height, message.reply_text))
    if reason is not None:
        await message.reply_text(reason)


async def automatic_height_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    key = _request_key(update)
    runtime: Runtime = context.bot_data[_RUNTIME_KEY]
    pending = runtime.pending.get(key) if key is not None else None
    if pending is None or query.data != _AUTO_CALLBACK_PREFIX + pending.callback_id:
        await query.answer(_STALE, show_alert=True)
        return
    reason = runtime.admit(Work(key, pending, None, query.edit_message_text))
    if reason is None:
        await query.answer()
    else:
        await query.answer(reason, show_alert=True)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Ошибка обработки Telegram (%s).", type(context.error).__name__)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text("Произошла ошибка. Попробуйте позже.")
        except Exception:
            logger.warning("Не удалось отправить уведомление об ошибке обработки.")


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    configure_logging(token)
    if not token:
        logger.error(
            "Токен не найден! Установите TELEGRAM_BOT_TOKEN\n"
            "Пример: export TELEGRAM_BOT_TOKEN='token'"
        )
        raise SystemExit(1)

    try:
        proxy_url = _get_telegram_proxy_url()
    except ValueError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None

    configure_logging(token, proxy_url)
    try:
        load_model_data()
    except ModelDataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from None

    try:
        _run_bot(token, proxy_url)
    except Exception as error:
        # Never pass an uncaught transport/configuration traceback to stderr.
        logger.error("Бот остановлен из-за ошибки запуска или соединения (%s).", type(error).__name__)
        raise SystemExit(1) from None


def _run_bot(token: str, proxy_url: str | None) -> None:
    app = _build_application(token, proxy_url)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.LOCATION, location_handler))
    app.add_handler(
        CallbackQueryHandler(
            automatic_height_callback,
            pattern=f"^{_AUTO_CALLBACK_PREFIX[:-1]}(?::[0-9a-f]{{32}})?$",
        )
    )
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND, manual_height_handler))
    app.add_error_handler(error_handler)

    logger.info("Бот запущен!")
    app.run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY])


if __name__ == "__main__":
    main()
