import logging
import math
import json
from telegram import Update, ForceReply
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("Токен бота не найден! Проверьте переменные окружения.")

# Включаем логирование
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# Функция для расчета высоты
def calculate_height(latitude, longitude):
    # Примерная модель высоты на основе широты
    height = 1000 * math.sin(math.radians(latitude))  # Примерная модель
    return height

# Функция для расчета ускорения свободного падения
def calculate_gravity(latitude, longitude):
    # Получение высоты математически
    height = calculate_height(latitude, longitude)

    # Константы
    g0 = 9.80665  # стандартное ускорение свободного падения на уровне моря (м/с²)
    R = 6371000   # радиус Земли (м)

    # Преобразование широты в радианы
    phi = math.radians(latitude)

    # Расчет ускорения свободного падения
    g = g0 * (1 + height / R) * (1 - 0.0026373 * math.cos(2 * phi) + 0.0000059 * math.cos(2 * phi) ** 2)

    # Округление результата до 5 знаков после запятой
    g_rounded = round(g, 5)
    return g_rounded

# Функция для сохранения результатов в файл
def save_results_to_file(data, filename="results.json"):
    try:
        with open(filename, 'a', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)
            file.write('\n')  # добавляем новую строку для удобства чтения
    except Exception as e:
        logger.error(f"Ошибка при сохранении в файл: {e}")

# Обработчик команды /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text('Привет! Отправь мне свое местоположение, и я рассчитаю ускорение свободного падения.')

# Обработчик местоположения
async def location_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_location = update.message.location
    latitude = user_location.latitude
    longitude = user_location.longitude
    gravity = calculate_gravity(latitude, longitude)
    height = calculate_height(latitude, longitude)

    # Подготовка данных для сохранения
    data = {
        'latitude': latitude,
        'longitude': longitude,
        'height': height,
        'gravity': gravity
    }

    # Сохранение данных в файл
    save_results_to_file(data)

    # Ответ пользователю
    await update.message.reply_text(f'Ускорение свободного падения на широте {latitude}°: {gravity:.5f} м/с², Высота: {height:.1f} м')

def main() -> None:
    # Создаем приложение и передаем ему токен вашего бота
    application = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    # Регистрация обработчиков
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.LOCATION, location_handler))

    # Запуск бота
    application.run_polling()

if __name__ == '__main__':
    main()
