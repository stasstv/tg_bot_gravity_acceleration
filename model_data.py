"""Offline loader for the model files used by both the bot and deployment."""
import os
from zipfile import BadZipFile
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
EGM96_FILE = "egm96_coeff.npy"
DEM_FILE = "dem_1deg.npy"
EGM96_SHAPE = (65342, 4)
DEM_SHAPE = (180, 360)


class ModelDataError(ValueError):
    """Missing or unusable model data."""


def validate_array(name: str, data: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if data.shape != shape:
        raise ModelDataError(f"Некорректная форма {name}: ожидалась {shape}, получена {data.shape}")
    real = np.issubdtype(data.dtype, np.integer) or np.issubdtype(data.dtype, np.floating)
    if not real or not np.isfinite(data).all():
        raise ModelDataError(f"{name} должен содержать только конечные вещественные числа")
    return data


def load_array(directory: os.PathLike | str, name: str, shape: tuple[int, ...]) -> np.ndarray:
    loaded = None
    try:
        # Keep ownership of the stream even if NumPy encounters a wrong container type.
        with (Path(directory) / name).open("rb") as stream:
            loaded = np.load(stream, allow_pickle=False)
            if isinstance(loaded, np.ndarray):
                return validate_array(name, loaded, shape)
    except ModelDataError:
        raise
    except (OSError, ValueError, EOFError, BadZipFile):
        pass
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()
    raise ModelDataError(f"Не удалось прочитать {name}; подготовьте данные: см. README.md")
