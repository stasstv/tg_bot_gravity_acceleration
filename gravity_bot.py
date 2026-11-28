import logging
import os
from importlib.util import find_spec
from time import time
from urllib.parse import urlsplit
from uuid import uuid4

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
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

RATE_LIMIT_WINDOW = 1.0
RATE_LIMIT_MAX = 5
_rate_limit_buckets: dict = {}
_PENDING_LOCATION_KEY = "pending_gravity_location"
_AUTO_CALLBACK_PREFIX = "gravity:auto:"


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
    builder = ApplicationBuilder().token(token)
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


def _rate_limit(user_id: int) -> bool:
    now = time()
    ts = [t for t in _rate_limit_buckets.get(user_id, []) if now - t < RATE_LIMIT_WINDOW]
    if len(ts) >= RATE_LIMIT_MAX:
        _rate_limit_buckets[user_id] = ts
        return False
    ts.append(now)
    _rate_limit_buckets[user_id] = ts
    if len(_rate_limit_buckets) > 10000:
        for uid in [u for u, v in _rate_limit_buckets.items() if not v or now - v[-1] >= RATE_LIMIT_WINDOW]:
            del _rate_limit_buckets[uid]
    return True


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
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
    await update.message.reply_text(
        "Как использовать:\n"
        "1. Отправьте свое местоположение через кнопку скрепки 📎\n"
        "2. После геолокации укажите известную высоту над уровнем моря в метрах "
        "или нажмите «Продолжить автоматически»\n"
        "3. Ручная высота имеет приоритет; автоматически используется высота GPS, "
        "а при её отсутствии — синтетическая DEM\n"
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
    user_id = update.effective_user.id if update.effective_user else 0
    if not _rate_limit(user_id):
        await update.message.reply_text("Слишком много запросов. Подождите немного.")
        return

    try:
        loc = update.message.location
        lat = loc.latitude
        lon = loc.longitude
        alt = loc.altitude

        if not (-90 <= lat <= 90):
            await update.message.reply_text("Ошибка: широта должна быть от -90 до 90")
            return
        if not (-180 <= lon <= 180):
            await update.message.reply_text("Ошибка: долгота должна быть от -180 до 180")
            return

        context.user_data[_PENDING_LOCATION_KEY] = {
            "latitude": lat,
            "longitude": lon,
            "gps_altitude": alt,
            "callback_id": uuid4().hex,
        }
        callback_data = _AUTO_CALLBACK_PREFIX + context.user_data[_PENDING_LOCATION_KEY]["callback_id"]
        keyboard = InlineKeyboardMarkup(
            [[InlineKeyboardButton("Продолжить автоматически", callback_data=callback_data)]]
        )
        await update.message.reply_text(
            "Если известна высота над уровнем моря, отправьте её в метрах.\n"
            "Или продолжите автоматически: будет использована высота GPS, "
            "а при её отсутствии — синтетическая DEM.",
            reply_markup=keyboard,
        )

    except Exception as e:
        logger.error(f"Ошибка: {e}")
        await update.message.reply_text("Произошла ошибка при расчете. Попробуйте еще раз.")


def _format_gravity_result(
    latitude: float,
    longitude: float,
    result: GravityResult,
    gps_altitude: float | None = None,
) -> str:
    lines = [f"Координаты: {latitude:.4f}, {longitude:.4f}"]

    if result.height_source == "manual":
        lines.append(f"Высота (введена пользователем, над уровнем моря): {result.orthometric_height:.1f} м")
    elif result.height_source == "gps":
        lines.append(f"Высота GPS (эллипсоид WGS84): {gps_altitude:.1f} м")
        lines.append(f"Высота над уровнем моря: {result.orthometric_height:.1f} м")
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


def _calculate_pending_location(
    pending: dict,
    orthometric_height: float | None = None,
) -> str:
    latitude = pending["latitude"]
    longitude = pending["longitude"]
    gps_altitude = pending["gps_altitude"]
    if orthometric_height is None:
        result = compute_gravity_details(latitude, longitude, altitude=gps_altitude)
    else:
        result = compute_gravity_details(
            latitude,
            longitude,
            altitude=gps_altitude,
            orthometric_height=orthometric_height,
        )
    return _format_gravity_result(latitude, longitude, result, gps_altitude)


async def manual_height_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    pending = context.user_data.get(_PENDING_LOCATION_KEY)
    if pending is None or update.effective_message is None:
        return

    try:
        height = float(update.effective_message.text.strip().replace(",", "."))
    except (AttributeError, ValueError):
        height = None

    if not is_valid_orthometric_height(height):
        await update.effective_message.reply_text(
            "Введите высоту над уровнем моря числом от -500 до 20000 м "
            "(можно использовать запятую) или нажмите «Продолжить автоматически»."
        )
        return

    try:
        response = _calculate_pending_location(pending, orthometric_height=height)
        await update.effective_message.reply_text(response)
        context.user_data.pop(_PENDING_LOCATION_KEY, None)
    except Exception as e:
        logger.error(f"Ошибка: {e}")
        await update.effective_message.reply_text("Произошла ошибка при расчете. Попробуйте еще раз.")


async def automatic_height_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    pending = context.user_data.get(_PENDING_LOCATION_KEY)
    if pending is None or query.data != _AUTO_CALLBACK_PREFIX + pending.get("callback_id", ""):
        await query.edit_message_text("Запрос устарел. Отправьте геолокацию ещё раз.")
        return

    try:
        response = _calculate_pending_location(pending)
        await query.edit_message_text(response)
        context.user_data.pop(_PENDING_LOCATION_KEY, None)
    except Exception as e:
        logger.error(f"Ошибка: {e}")
        await query.edit_message_text("Произошла ошибка при расчете. Попробуйте еще раз.")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(f"Ошибка: {context.error}")
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text("Произошла ошибка. Попробуйте позже.")


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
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

    app = _build_application(token, proxy_url)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.LOCATION, location_handler))
    app.add_handler(
        CallbackQueryHandler(
            automatic_height_callback,
            pattern=f"^{_AUTO_CALLBACK_PREFIX[:-1]}(?::[0-9a-f]{{32}})?$",
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, manual_height_handler))
    app.add_error_handler(error_handler)

    logger.info("Бот запущен!")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
