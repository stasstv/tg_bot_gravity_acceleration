"""
Скрипт подготовки данных: конвертация EGM96 и генерация DEM.
Запустить один раз: python prepare_data.py
"""
import argparse
import hashlib
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from model_data import DEM_FILE, DEM_SHAPE, EGM96_FILE, EGM96_SHAPE, ModelDataError, load_array, validate_array

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
_EGM96_RECORD_COUNT = EGM96_SHAPE[0]


def _save_atomic(path: str, array: np.ndarray) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as stream:
            temporary = stream.name
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def convert_egm96_c_to_npy(src_path: str = "", *, sha256: str | None = None):
    """Конвертирует EGM96 коэффициенты из C-заголовка в numpy .npy
    Аргументы:
        src_path: путь к файлу EGM96_data.h с коэффициентами
    """
    if not src_path:
        src_path = os.environ.get("EGM96_SRC", "")
    if not src_path:
        raise ModelDataError("Укажите путь к EGM96_data.h или EGM96_SRC; см. README.md")
    dst_path = os.path.join(DATA_DIR, EGM96_FILE)

    raw = Path(src_path).read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256.lower():
        raise ModelDataError("SHA-256 заголовка EGM96 не совпадает с заданной")
    content = raw.decode("utf-8")

    start_match = re.search(r'\{\s*0\s*,\s*0\s*,\s*0\s*,\s*0\s*\}', content)
    if start_match is None:
        raise ValueError("В EGM96-заголовке не найден маркер начала коэффициентов")
    end = content.find('};', start_match.end())
    if end < 0:
        raise ValueError("В EGM96-заголовке не найден конец массива коэффициентов")

    data_str = content[start_match.start():end]
    entries = re.findall(r'\{([^{}]*)\}', data_str)
    rows = []
    for index, entry in enumerate(entries, start=1):
        parts = [part.strip() for part in entry.split(',')]
        if len(parts) != 4 or any(not part for part in parts):
            raise ValueError(f"Некорректная запись коэффициентов EGM96 №{index}")
        try:
            row = [float(part) for part in parts]
        except ValueError as error:
            raise ValueError(f"Некорректное число в записи EGM96 №{index}") from error
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"Неконечное число в записи EGM96 №{index}")
        rows.append(row)

    if len(rows) != _EGM96_RECORD_COUNT:
        raise ValueError(
            f"Некорректное число коэффициентов EGM96: ожидалось {_EGM96_RECORD_COUNT}, "
            f"получено {len(rows)}"
        )

    arr = np.asarray(rows, dtype=np.float64)
    n = len(rows)

    _save_atomic(dst_path, validate_array(EGM96_FILE, arr, EGM96_SHAPE))
    print(f'EGM96: {n} записей сохранено в {dst_path} ({os.path.getsize(dst_path)//1024} KB)')
    return arr

def generate_dem_1deg():
    """Генерирует 1°×1° DEM (модель рельефа)"""
    dst_path = os.path.join(DATA_DIR, DEM_FILE)

    dem = np.zeros((180, 360), dtype=np.float32)

    for i in range(180):
        lat = 90.0 - i - 0.5
        lat_rad = math.radians(lat)

        if lat > 75:
            base = 50.0
        elif lat > 60:
            base = 200.0 + 100 * math.sin(lat_rad)  #北极
        elif lat > 45:
            base = 300.0
        elif lat > 30:
            base = 400.0
        elif lat > 15:
            base = 350.0
        elif lat > 0:
            base = 250.0
        elif lat > -15:
            base = 200.0
        elif lat > -30:
            base = 350.0
        elif lat > -45:
            base = 250.0
        elif lat > -60:
            base = 150.0
        elif lat > -75:
            base = 500.0
        else:
            base = 2200.0 + 1500 * abs(math.sin(lat_rad))  # Антарктида

        for j in range(360):
            lon = j + 0.5
            if lon > 180:
                lon -= 360
            lon_rad = math.radians(lon)
            h = base

            # Континентальная модуляция (суша/океан)
            # Приблизительные континентальные блоки
            is_land = False

            # Евразия
            if 35 <= lat <= 70 and -10 <= lon <= 40:
                is_land = True
                h += 100
            if 30 <= lat <= 70 and 40 <= lon <= 140:
                is_land = True
                if 55 <= lon <= 100 and lat >= 45:
                    h += 100
            # Индия
            if 8 <= lat <= 30 and 68 <= lon <= 90:
                is_land = True
                h += 200

            # Северная Америка
            if 25 <= lat <= 70 and -130 <= lon <= -60:
                is_land = True
                h += 50

            # Южная Америка
            if -55 <= lat <= 10 and -80 <= lon <= -35:
                is_land = True
                h += 200

            # Африка
            if -35 <= lat <= 35 and -20 <= lon <= 50:
                is_land = True
                h += 150

            # Австралия
            if -40 <= lat <= -10 and 110 <= lon <= 155:
                is_land = True
                h += 100

            # Горы: Гималаи
            dl = lat - 28
            dm = lon - 85
            dist = math.sqrt(dl*dl + dm*dm*math.cos(lat_rad)**2)
            if dist < 15 and is_land:
                h += 5000 * math.exp(-dist*dist/100)

            # Горы: Анды
            if -50 <= lat <= 5 and -75 <= lon <= -65 and is_land:
                dlat = lat - (-15)
                h += 3500 * math.exp(-dlat*dlat/400)

            # Горы: Кордильеры
            if 35 <= lat <= 60 and -125 <= lon <= -115 and is_land:
                dlat = lat - 45
                h += 2500 * math.exp(-dlat*dlat/200)

            # Горы: Альпы
            if 44 <= lat <= 47 and 5 <= lon <= 15 and is_land:
                h += 3000 * math.exp(-((lat-46)**2 + (lon-10)**2*math.cos(lat_rad)**2)/20)

            # Горы: Тибет
            if 28 <= lat <= 38 and 75 <= lon <= 100 and is_land:
                h += 3000

            # Горы: Восточно-Африканский рифт
            if -10 <= lat <= 5 and 30 <= lon <= 40 and is_land:
                h += 2000 * math.exp(-((lat+2)**2 + (lon-35)**2*math.cos(lat_rad)**2)/100)

            # Горы: Урал
            if 50 <= lat <= 65 and 55 <= lon <= 65 and is_land:
                dlat = lat - 57
                h += 1000 * math.exp(-dlat*dlat/100)

            # Горы: Тянь-Шань
            if 40 <= lat <= 45 and 70 <= lon <= 85 and is_land:
                h += 4000 * math.exp(-((lat-42)**2 + (lon-78)**2*math.cos(lat_rad)**2)/30)

            # Горы: Кавказ
            if 40 <= lat <= 44 and 40 <= lon <= 50 and is_land:
                h += 3500 * math.exp(-((lat-42)**2 + (lon-45)**2*math.cos(lat_rad)**2)/10)

            # Горы: Скандинавские
            if 58 <= lat <= 70 and 5 <= lon <= 25 and is_land:
                h += 1500 * math.exp(-((lat-63)**2 + (lon-15)**2*math.cos(lat_rad)**2)/100)

            # Горы: Аппалачи
            if 35 <= lat <= 45 and -80 <= lon <= -70 and is_land:
                h += 1000 * math.exp(-((lat-40)**2 + (lon-75)**2*math.cos(lat_rad)**2)/100)

            if not is_land:
                h = 0.0

            # Гренландия
            if 60 <= lat <= 82 and -55 <= lon <= -20:
                is_land = True
                h = 1500 + 1000 * math.exp(-((lat-72)**2 + (lon+42)**2*math.cos(lat_rad)**2)/300)

            # Антарктида - ледяной щит
            if lat < -70:
                h = 2500 + 1500 * (1 + math.sin(2*lon_rad)) * 0.3

            dem[i, j] = max(-400.0, min(8848.0, h))

    _save_atomic(dst_path, validate_array(DEM_FILE, dem, DEM_SHAPE))
    print(f'DEM 1°: {dem.shape} сохранен в {dst_path} ({os.path.getsize(dst_path)//1024} KB)')
    print(f'  мин: {dem.min():.0f} м, макс: {dem.max():.0f} м, среднее: {dem.mean():.0f} м')
    return dem


def check_data() -> None:
    load_array(DATA_DIR, EGM96_FILE, EGM96_SHAPE)
    load_array(DATA_DIR, DEM_FILE, DEM_SHAPE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Подготовка данных Gravity Bot")
    parser.add_argument("source", nargs="?", help="путь к EGM96_data.h")
    parser.add_argument("--egm96-sha256", help="проверенная SHA-256 исходного заголовка")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="проверить оба массива без сети")
    modes.add_argument("--dem-only", action="store_true", help="подготовить только синтетическую DEM")
    args = parser.parse_args(argv)
    if (args.check or args.dem_only) and (args.source or args.egm96_sha256):
        parser.error("путь и SHA-256 несовместимы с --check и --dem-only")

    try:
        if args.check:
            check_data()
            print("Данные EGM96 и DEM готовы.")
            return 0
        if args.dem_only:
            generate_dem_1deg()
            print("Подготовлена только DEM; готовность EGM96 не проверялась.")
            return 0

        src = args.source or os.environ.get("EGM96_SRC", "")
        if args.egm96_sha256:
            if not src or not re.fullmatch(r"[a-fA-F0-9]{64}", args.egm96_sha256):
                raise ModelDataError("Для проверки SHA-256 укажите корректный хеш и источник EGM96")
        if src:
            if args.egm96_sha256:
                convert_egm96_c_to_npy(src, sha256=args.egm96_sha256)
            else:
                convert_egm96_c_to_npy(src)
        else:
            load_array(DATA_DIR, EGM96_FILE, EGM96_SHAPE)
        generate_dem_1deg()
        check_data()
    except (OSError, ValueError) as error:
        print(f"Данные модели не готовы: {error}", file=sys.stderr)
        return 1
    print("Данные EGM96 и DEM готовы.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
