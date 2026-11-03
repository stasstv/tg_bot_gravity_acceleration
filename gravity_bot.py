import logging
import os
from time import time

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

from earth_model import compute_gravity, compute_somigliana_gravity, compute_dem_height, is_valid_gps_altitude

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
        "• Ундуляцию геоида EGM96\n\n"
        "Модель: WGS84 + Сомильяна + EGM96 (360) + поправка Буге"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Как использовать:\n"
        "1. Отправьте свое местоположение через кнопку скрепки 📎\n"
        "2. Если устройство передает высоту (GPS), она будет использована\n"
        "3. Бот рассчитает ускорение свободного падения\n\n"
        "Команды:\n"
        "/start - Начать работу\n"
        "/help - Справка\n\n"
        "Модели:\n"
        "• Референц-эллипсоид: WGS84 (G873)\n"
        "• Гравитация: Сомильяна (Somigliana)\n"
        "• Геоид: EGM96 (360x360)\n"
        "• Рельеф: DEM 1x1\n"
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

        g, h, N = compute_gravity(lat, lon, alt)
        g0 = compute_somigliana_gravity(lat)

        lines = [f"Координаты: {lat:.4f}, {lon:.4f}"]

        if is_valid_gps_altitude(alt):
            h_dem = compute_dem_height(lat, lon)
            lines.append(f"Высота GPS (эллипсоид): {alt:.1f} м")
            lines.append(f"Высота над уровнем моря: {h:.1f} м")
            lines.append(f"DEM (справочно): {h_dem:.0f} м")
        else:
            lines.append(f"Высота над уровнем моря (DEM): {h:.0f} м")

        lines.append(f"Ундуляция геоида EGM96: {N:.2f} м")
        lines.append(f"Ускорение свободного падения: {g:.5f} м/с2")
        lines.append(f"  на эллипсоиде WGS84: {g0:.5f} м/с2")
        lines.append(f"  free-air: -{3.086e-6 * h:.5f} м/с2")
        lines.append(f"  Bouguer: +{1.119e-6 * h:.5f} м/с2")

        await update.message.reply_text("\n".join(lines))

    except Exception as e:
        logger.error(f"Ошибка: {e}")
        await update.message.reply_text("Произошла ошибка при расчете. Попробуйте еще раз.")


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
        return

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.LOCATION, location_handler))
    app.add_error_handler(error_handler)

    logger.info("Бот запущен!")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
