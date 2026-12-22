"""Do not let Telegram/HTTP transport details expose credentials to logs."""
import logging
import re
from urllib.parse import quote, unquote, urlsplit

# Telegram tokens can appear outside a URL, including in an exception message.
_TOKEN = re.compile(r"(?<![\w-])\d{3,}(?::|%3[aA])[A-Za-z0-9_-]+")
_USERINFO = re.compile(r"(?i)((?:socks5h?|https?)://)[^\s/@]+@")
_NETWORK_LOGGERS = ("httpx", "httpcore", "telegram", "socksio")


class RedactLogs(logging.Filter):
    def __init__(self, token: str, proxy_url: str | None):
        super().__init__()
        secrets = {token}
        if proxy_url:
            parsed = urlsplit(proxy_url)
            secrets.update(x for x in (parsed.username, parsed.password) if x)
        self.secrets = sorted(
            {v for s in secrets if s for v in (s, unquote(s), quote(unquote(s), safe=""))},
            key=len, reverse=True,
        )

    def filter(self, record: logging.LogRecord) -> bool:
        if any(record.name == ns or record.name.startswith(ns + ".") for ns in _NETWORK_LOGGERS):
            if record.levelno < logging.WARNING:
                return False
            record.msg = "Сетевая библиотека сообщила об ошибке; проверьте соединение и настройки."
            record.args = ()
        else:
            message = _TOKEN.sub("[скрыто]", record.getMessage())
            message = _USERINFO.sub(r"\1[скрыто]@", message)
            for secret in self.secrets:
                message = message.replace(secret, "[скрыто]")
            record.msg = message
            record.args = ()
        # A rendered traceback can include an unredacted URL, credentials, or parameters.
        record.exc_info = record.exc_text = record.stack_info = None
        return True


def configure_logging(token: str = "", proxy_url: str | None = None) -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    for handler in logging.getLogger().handlers:
        for old_filter in handler.filters[:]:
            if isinstance(old_filter, RedactLogs):
                handler.removeFilter(old_filter)
        handler.addFilter(RedactLogs(token, proxy_url))
