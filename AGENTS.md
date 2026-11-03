# AGENTS.md

Telegram bot that takes a user's shared location and reports gravity (g), height above geoid, and EGM96 undulation. Small flat Python project with a unittest suite and no linter.

## Layout
- `gravity_bot.py`: Telegram entrypoint (python-telegram-bot, async `ApplicationBuilder`, polling). Handles `/start`, `/help`, and location messages. Bot texts are in Russian; keep them Russian.
- `earth_model.py`: all physics. `compute_gravity(lat, lon, alt)` returns `(g, h_ortho, N)`. Module load reads `egm96_coeff.npy` and `dem_1deg.npy` from its own directory, so the bot fails at import if they are missing.
- `prepare_data.py`: one-off generator for both `.npy` files. Run as `python prepare_data.py /path/to/EGM96_data.h` (or set `EGM96_SRC`). Without the header it only regenerates the DEM.
- `requirements.txt`: pinned deps (`python-telegram-bot==21.6`, `httpx[socks]==0.27.2`, `numpy==2.1.1`, `python-dotenv==1.0.1`).
- `.env.example`: safe template for local configuration; copy it to the ignored `.env` and set the bot token.
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`: container deployment (see Running).
- `gravity_bot.service`: systemd unit for production. Runs as user `gravitybot` from `/opt/gravity_bot`, with venv at `/opt/gravity_bot/venv` and env from `/opt/gravity_bot/.env`.

## Running
- Needs `TELEGRAM_BOT_TOKEN`. It is read from the environment, or from `.env` if `python-dotenv` is installed. Compose reads values via `env_file: .env`, so `.env` must exist or `docker compose` fails. Start from `.env.example` when creating it.
- Optional `TELEGRAM_PROXY_URL` routes all Telegram API requests, including polling, through a SOCKS5 proxy. Example: `socks5://user:password@proxy.example:1080`. Leave it unset or empty for a direct connection. URL-encode reserved characters in the username or password (for example, `@` as `%40`); never commit the real credentials.
- Docker (current deployment path): `docker compose up -d --build`, logs with `docker compose logs -f`.
- Local: `pip install -r requirements.txt`, then `python gravity_bot.py` from the repo root. There is no build or lint command.
- systemd: the service reads `/opt/gravity_bot/.env` via `EnvironmentFile`; set `TELEGRAM_PROXY_URL` there and restart the service. Docker Compose uses the same variable from its `.env` file; no extra Compose or unit-file setting is needed.
- Python 3.10+ is required (code uses `float | None`). The Docker image uses 3.12.
- The image copies the `.npy` files in (`.dockerignore` deliberately does not exclude them). A build on a clone without them still succeeds, but the container crashes at startup when `earth_model` loads them.
- Tests: `python -m unittest discover -s tests`. Quick sanity check of the physics: `python -c "import earth_model as m; print(m.compute_egm96_undulation(0,0))"` should print about `17.16` (known EGM96 value at 0°,0°). Use this after any change to `earth_model.py`.

## Gotchas
- `*.npy`, `.env`, and `venv/` are gitignored. The `.npy` files exist locally but are not in version control, so they must be regenerated on a fresh clone (EGM96 needs the external header; DEM does not).
- `dem_1deg.npy` is a synthetic approximation built from hand-coded continent and mountain rules in `prepare_data.py`, not real terrain data. Don't present its output as measured elevation.
- EGM96 results are cached on a 0.5° grid (`compute_egm96_undulation` rounds lat/lon to 0.5°). Changing that resolution changes outputs.
- Altitude handling: a GPS altitude outside -500..20000 m is discarded and the DEM is used instead. With a GPS altitude, the ellipsoidal height is `altitude - N`. Without one, the DEM height is used directly.
- Ocean vs land Bouguer correction is chosen from `DEM < 5 m` inside `compute_gravity`. The breakdown lines in `location_handler` (`free-air`, `Bouguer`) are hard-coded as `3.086e-6` and `1.119e-6` and always use the crust Bouguer value, so they can disagree with the total `g` over ocean. Update them together with `earth_model.py` if the model changes.
- Rate limiting is in-memory per user: 5 requests per 1 s window. It resets on restart.
- The EGM96 Legendre/harmonic code is numerically delicate. Verify any change against known undulation values before shipping it.
