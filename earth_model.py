"""
Earth Model: WGS84 + Somigliana + EGM96 (360) + DEM 1 + Bouguer
"""
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from model_data import DEM_FILE, DEM_SHAPE, EGM96_FILE, EGM96_SHAPE, MODEL_DIR, load_array

A = 6378137.0
F = 1.0 / 298.257223563
# Public constants retained for compatibility with callers outside the repository.
B = A * (1.0 - F)
E2 = 2.0 * F - F * F
E = math.sqrt(E2)

GM = 3.986004418e14
OMEGA = 7.2921150e-5

G_E = 9.7803253359
G_P = 9.8321849378
K_SOM = 0.00193185265241

FREE_AIR = 3.086e-6
G = 6.67430e-11
RHO_CRUST = 2670.0
RHO_WATER = 1030.0
BOUGUER_CRUST = 2.0 * math.pi * G * RHO_CRUST
BOUGUER_WATER = 2.0 * math.pi * G * RHO_WATER

_NMAX = 360
_COEFFS = 65341
_NMAX2P = 2 * _NMAX + 1

# Load on demand, so a clean source checkout can import and run unit tests.
_EGM96 = None
_DEM = None


def load_model_data() -> None:
    global _EGM96, _DEM
    coefficients = load_array(MODEL_DIR, EGM96_FILE, EGM96_SHAPE)
    terrain = load_array(MODEL_DIR, DEM_FILE, DEM_SHAPE)
    _EGM96 = coefficients
    _DEM = terrain


_sqrt_arr = np.sqrt(np.arange(_NMAX2P + 1, dtype=np.float64))
_DRTS = np.zeros(_NMAX2P + 1, dtype=np.float64)
_DIRT = np.zeros(_NMAX2P + 1, dtype=np.float64)
_DRTS[1:] = _sqrt_arr[1:]
_DIRT[1:] = np.where(_sqrt_arr[1:] > 0, 1.0 / _sqrt_arr[1:], 0.0)

_OCEAN_THRESHOLD = 5.0
ALT_MIN = -500.0
ALT_MAX = 20000.0


@dataclass(frozen=True)
class GravityResult:
    """Named gravity calculation result with the height source identified."""

    gravity: float
    orthometric_height: float
    geoid_undulation: float
    normal_gravity: float
    height_source: Literal['manual', 'gps', 'dem']
    free_air_correction: float
    bouguer_correction: float
    bouguer_model: Literal['crust', 'water']
    delta_g_mgal: float


def compute_somigliana_gravity(lat_deg: float) -> float:
    sin_phi = math.sin(math.radians(lat_deg))
    sin2 = sin_phi * sin_phi
    return G_E * (1.0 + K_SOM * sin2) / math.sqrt(1.0 - E2 * sin2)


def _radgra(lat_rad: float, lon_rad: float):
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    sin2 = sin_lat * sin_lat

    n = A / math.sqrt(1.0 - E2 * sin2)
    t2 = n * cos_lat
    x = t2 * math.cos(lon_rad)
    y = t2 * math.sin(lon_rad)
    z = n * (1.0 - E2) * sin_lat

    re = math.sqrt(x * x + y * y + z * z)
    rlat = math.atan2(z, math.sqrt(x * x + y * y))
    gr = G_E * (1.0 + K_SOM * sin2) / math.sqrt(1.0 - E2 * sin2)
    return re, rlat, gr


def _legfdn(m: int, theta: float):
    nmax1 = _NMAX + 1
    rleg = np.zeros(nmax1 + 1, dtype=np.float64)
    cothet = math.cos(theta)
    sithet = math.sin(theta)

    rlnn = np.zeros(nmax1 + 1, dtype=np.float64)
    rlnn[1] = 1.0
    rlnn[2] = sithet * _DRTS[3]
    for n1 in range(3, m + 2):
        n = n1 - 1
        n2 = 2 * n
        rlnn[n1] = _DRTS[n2 + 1] * _DIRT[n2] * sithet * rlnn[n]

    rleg[m + 1] = rlnn[m + 1]

    if m + 2 <= nmax1:
        rleg[m + 2] = _DRTS[2 * (m + 1) + 1] * cothet * rleg[m + 1]
        for n1 in range(m + 3, nmax1 + 1):
            n = n1 - 1
            n2 = 2 * n
            rleg[n1] = (_DRTS[n2 + 1] * _DIRT[n + m] * _DIRT[n - m] *
                       (_DRTS[n2 - 1] * cothet * rleg[n1 - 1] -
                        _DRTS[n + m - 1] * _DRTS[n - m - 1] *
                        _DIRT[n2 - 3] * rleg[n1 - 2]))
    return rleg


def _dscml(rlon: float):
    sinml = np.zeros(_NMAX + 2, dtype=np.float64)
    cosml = np.zeros(_NMAX + 2, dtype=np.float64)
    a = math.sin(rlon)
    b = math.cos(rlon)
    sinml[1] = a
    cosml[1] = b
    sinml[2] = 2.0 * b * a
    cosml[2] = 2.0 * b * b - 1.0
    for m in range(3, _NMAX + 1):
        sinml[m] = 2.0 * b * sinml[m - 1] - sinml[m - 2]
        cosml[m] = 2.0 * b * cosml[m - 1] - cosml[m - 2]
    return sinml, cosml


def _hundu(p, sinml, cosml, gr, re):
    global _EGM96
    if _EGM96 is None:
        _EGM96 = load_array(MODEL_DIR, EGM96_FILE, EGM96_SHAPE)
    coefficients = _EGM96
    ar = A / re
    arn = ar
    ac = 0.0
    a = 0.0
    k = 3
    for n in range(2, _NMAX + 1):
        arn *= ar
        k += 1
        sumc = p[k] * coefficients[k, 0]
        sum_ = p[k] * coefficients[k, 2]
        E = coefficients[k + 1:k + n + 1]
        pp = p[k + 1:k + n + 1]
        cm = cosml[1:n + 1]
        sm = sinml[1:n + 1]
        sumc += np.dot(pp, E[:, 0] * cm + E[:, 1] * sm)
        sum_ += np.dot(pp, E[:, 2] * cm + E[:, 3] * sm)
        k += n
        ac += sumc
        a += sum_ * arn

    ac += (coefficients[1, 0] + p[2] * coefficients[2, 0] +
           p[3] * (coefficients[3, 0] * cosml[1] + coefficients[3, 1] * sinml[1]))

    return (a * GM) / (gr * re) + ac / 100.0 - 0.53


@lru_cache(maxsize=512)
def _compute_egm96_cached(lat_key: int, lon_key: int) -> float:
    lat_deg = lat_key * 0.5
    lon_deg = lon_key * 0.5 - 180.0
    return _compute_egm96_uncached(lat_deg, lon_deg)


def _compute_egm96_uncached(lat_deg: float, lon_deg: float) -> float:
    lat_rad = math.radians(lat_deg)
    lon_rad = math.radians(lon_deg)
    re, rlat, gr = _radgra(lat_rad, lon_rad)
    theta = math.pi / 2.0 - rlat
    nmax1 = _NMAX + 1
    p = np.zeros(_COEFFS + 1, dtype=np.float64)
    for j in range(1, nmax1 + 1):
        mv = j - 1
        rleg = _legfdn(mv, theta)
        for i in range(j, nmax1 + 1):
            idx = ((i - 1) * i) // 2 + mv + 1
            p[idx] = rleg[i]
    sinml, cosml = _dscml(lon_rad)
    return _hundu(p, sinml, cosml, gr, re)


def compute_egm96_undulation(lat_deg: float, lon_deg: float) -> float:
    lat_key = round(lat_deg * 2)
    lon_key = round((lon_deg + 180.0) * 2) % 1440
    return float(_compute_egm96_cached(lat_key, lon_key))


def compute_dem_height(lat_deg: float, lon_deg: float) -> float:
    if not math.isfinite(lat_deg) or not math.isfinite(lon_deg):
        raise ValueError("Координаты DEM должны быть конечными числами")

    # DEM samples are at cell centers: latitude 89.5..-89.5 and longitude
    # 0.5..359.5. Clamp beyond the polar centers and wrap longitude across
    # the 360-degree seam before finding the surrounding samples.
    row = min(max(89.5 - lat_deg, 0.0), 179.0)
    i0 = int(math.floor(row))
    i1 = min(i0 + 1, 179)
    fi = row - i0

    column = (lon_deg % 360.0) - 0.5
    west = math.floor(column)
    j0 = west % 360
    j1 = (west + 1) % 360
    fj = column - west

    global _DEM
    if _DEM is None:
        _DEM = load_array(MODEL_DIR, DEM_FILE, DEM_SHAPE)
    terrain = _DEM
    h00 = terrain[i0, j0]
    h10 = terrain[i1, j0]
    h01 = terrain[i0, j1]
    h11 = terrain[i1, j1]

    h0 = h00 * (1.0 - fj) + h01 * fj
    h1 = h10 * (1.0 - fj) + h11 * fj
    return float(h0 * (1.0 - fi) + h1 * fi)


def is_ocean(lat_deg: float, lon_deg: float) -> bool:
    h = compute_dem_height(lat_deg, lon_deg)
    return h < _OCEAN_THRESHOLD


def is_valid_gps_altitude(altitude: float | None) -> bool:
    return altitude is not None and ALT_MIN <= altitude <= ALT_MAX


def is_valid_orthometric_height(height: float | None) -> bool:
    return height is not None and ALT_MIN <= height <= ALT_MAX


def compute_gravity_details(
    lat_deg: float,
    lon_deg: float,
    altitude: float | None = None,
    *,
    orthometric_height: float | None = None,
) -> GravityResult:
    """Calculate gravity using GPS ellipsoidal or manual orthometric height.

    ``altitude`` retains the historical meaning: height above the WGS84
    ellipsoid. ``orthometric_height`` is a user-provided height above the
    geoid and therefore must not have the geoid undulation subtracted again.
    When both are supplied, the explicit orthometric height takes precedence.
    """
    g0 = compute_somigliana_gravity(lat_deg)
    N = compute_egm96_undulation(lat_deg, lon_deg)

    if orthometric_height is not None:
        if not is_valid_orthometric_height(orthometric_height):
            raise ValueError(f'Недопустимая высота над уровнем моря: {orthometric_height}')
        h_ortho = float(orthometric_height)
        height_source: Literal['manual', 'gps', 'dem'] = 'manual'
    elif is_valid_gps_altitude(altitude):
        h_ortho = float(altitude) - N
        height_source = 'gps'
    else:
        h_ortho = compute_dem_height(lat_deg, lon_deg)
        height_source = 'dem'

    free_air_correction = -FREE_AIR * h_ortho
    ocean = is_ocean(lat_deg, lon_deg)
    if ocean:
        bouguer_coefficient = BOUGUER_WATER
        bouguer_model: Literal['crust', 'water'] = 'water'
    else:
        bouguer_coefficient = BOUGUER_CRUST
        bouguer_model = 'crust'
    bouguer_correction = bouguer_coefficient * h_ortho
    g = g0 + free_air_correction + bouguer_correction

    return GravityResult(
        gravity=g,
        orthometric_height=h_ortho,
        geoid_undulation=N,
        normal_gravity=g0,
        height_source=height_source,
        free_air_correction=free_air_correction,
        bouguer_correction=bouguer_correction,
        bouguer_model=bouguer_model,
        delta_g_mgal=(g - g0) * 100000.0,
    )


def compute_gravity(
    lat_deg: float,
    lon_deg: float,
    altitude: float | None = None,
) -> tuple[float, float, float]:
    """Backward-compatible tuple interface; altitude is ellipsoidal GPS height."""
    result = compute_gravity_details(lat_deg, lon_deg, altitude)
    return result.gravity, result.orthometric_height, result.geoid_undulation
