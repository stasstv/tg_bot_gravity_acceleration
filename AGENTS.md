# AGENTS.md

Telegram bot that takes a user's shared location and reports gravity (g), height above geoid, and EGM96 undulation. Small flat Python project with a unittest suite and no linter.

## Layout
- `gravity_bot.py`: Telegram entrypoint (python-telegram-bot, async `ApplicationBuilder`, polling). Handles `/start`, `/help`, and location messages. Bot texts are in Russian; keep them Russian.
- `earth_model.py`: all physics. `compute_gravity(lat, lon, alt)` returns `(g, h_ortho, N)`. Loads model arrays on demand; the bot explicitly checks both before starting polling.
- `prepare_data.py`: one-off generator for both `.npy` files. Run as `python prepare_data.py /path/to/EGM96_data.h` (or set `EGM96_SRC`). Supports offline `--check` and explicit `--dem-only`. See README.md for trusted input and checksum verification.
- `gravity_runtime.py`: bounded per-dialogue pending state and per-user rate limit.
- `requirements.txt`: pinned deps (`python-telegram-bot==21.6`, `httpx[socks]==0.27.2`, `numpy==2.1.1`, `python-dotenv==1.0.1`).
- `.env.example`: safe template for local configuration; copy it to the ignored `.env` and set the bot token.
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`: container deployment (see Running).
- `gravity_bot.service`: systemd unit for production. Runs as user `gravitybot` from `/opt/gravity_bot`, with venv at `/opt/gravity_bot/venv` and env from `/opt/gravity_bot/.env`.

## Running
- Needs `TELEGRAM_BOT_TOKEN`. It is read from the environment, or from `.env` if `python-dotenv` is installed. Compose reads values via `env_file: .env`, so `.env` must exist or `docker compose` fails. Start from `.env.example` when creating it.
- Optional `TELEGRAM_PROXY_URL` routes all Telegram API requests, including polling, through a SOCKS5 proxy. Example: `socks5://user:password@proxy.example:1080`. Leave it unset or empty for a direct connection. URL-encode reserved characters in the username or password (for example, `@` as `%40`); never commit the real credentials.
- Docker (current deployment path): `docker compose up -d --build`, logs with `docker compose logs -f`.
- Local: `pip install -r requirements.txt`, then `python gravity_bot.py` from the repo root. Run `python prepare_data.py --check` before launch.
- systemd: the service reads `/opt/gravity_bot/.env` via `EnvironmentFile`; set `TELEGRAM_PROXY_URL` there and restart the service. Docker Compose uses the same variable from its `.env` file; no extra Compose or unit-file setting is needed.
- Python 3.10+ is required (code uses `float | None`). The Docker image uses 3.12.
- The image copies the `.npy` files in (`.dockerignore` deliberately does not exclude them). The Docker build fails early if either array is missing or invalid; systemd checks them again before launch.
- Tests: `python -m unittest discover -s tests`. Quick sanity check of the physics: `python -c "import earth_model as m; print(m.compute_egm96_undulation(0,0))"` should print about `17.16` (known EGM96 value at 0°,0°). Use this after any change to `earth_model.py`.

## Gotchas
- `*.npy`, `.env`, and `venv/` are gitignored. The `.npy` files exist locally but are not in version control, so they must be regenerated on a fresh clone (EGM96 needs the external header; DEM does not).
- `dem_1deg.npy` is a synthetic approximation built from hand-coded continent and mountain rules in `prepare_data.py`, not real terrain data. Don't present its output as measured elevation.
- EGM96 results are cached on a 0.5° grid (`compute_egm96_undulation` rounds lat/lon to 0.5°). Changing that resolution changes outputs.
- Standard Telegram locations have no altitude. The bot uses manual orthometric height or the synthetic DEM. The Python model API still accepts ellipsoidal GPS altitude and converts it using `altitude - N`.
- Ocean vs land Bouguer correction is chosen from `DEM < 5 m` inside `compute_gravity_details`. `_format_gravity_result` displays the signed `free_air_correction`, `bouguer_model`, and `bouguer_correction` returned by `GravityResult`, so the breakdown matches the calculation.
- Location rate limiting: 5 requests per user per second. Pending data expires in 10 minutes and is scoped to chat, user, and forum topic; state is not persisted.
- The EGM96 Legendre/harmonic code is numerically delicate. Verify any change against known undulation values before shipping it.
