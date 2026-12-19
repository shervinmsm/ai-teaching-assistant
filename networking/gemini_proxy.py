"""SOCKS5 configuration and shared Google GenAI client construction."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
import os
from threading import Lock
from typing import Any, AsyncGenerator, Generator, cast
from urllib.parse import quote

from PySide6.QtCore import QSettings

PROXY_CREDENTIAL_SERVICE = "ClassroomAI SOCKS5 proxy"
PROXY_CREDENTIAL_USERNAME = "socks5"


class ProxyConfigurationError(RuntimeError):
    """The configured SOCKS5 proxy cannot be used."""


@dataclass(frozen=True)
class Socks5ProxySettings:
    enabled: bool = False
    host: str = ""
    port: int = 1080
    username: str = ""


_websocket_proxy_lock = Lock()


def build_socks5_url(
    host: str,
    port: int,
    username: str = "",
    password: str = "",
) -> str:
    normalized_host = host.strip()
    if not normalized_host:
        raise ProxyConfigurationError("Enter a SOCKS5 proxy host.")
    if any(
        character.isspace() or character in "/?#@\\"
        for character in normalized_host
    ):
        raise ProxyConfigurationError(
            "Enter a host name or IP address, not a URL or path."
        )
    if not 1 <= port <= 65_535:
        raise ProxyConfigurationError("The SOCKS5 port must be between 1 and 65535.")
    if bool(username) != bool(password):
        raise ProxyConfigurationError(
            "Enter both a SOCKS5 username and password, or leave both blank."
        )
    if any(
        ord(character) < 32 or ord(character) == 127
        for character in username + password
    ):
        raise ProxyConfigurationError(
            "SOCKS5 credentials cannot contain control characters."
        )
    if ":" in normalized_host and not normalized_host.startswith("["):
        normalized_host = f"[{normalized_host}]"

    credentials = ""
    if username:
        credentials = f"{quote(username, safe='')}:{quote(password, safe='')}@"
    return f"socks5h://{credentials}{normalized_host}:{port}"


def load_socks5_settings() -> Socks5ProxySettings:
    settings = QSettings("ClassroomAI", "ClassroomAI")
    return Socks5ProxySettings(
        enabled=cast(
            bool,
            settings.value("network/socks5/enabled", False, type=bool),
        ),
        host=str(settings.value("network/socks5/host", "", type=str)),
        port=cast(int, settings.value("network/socks5/port", 1080, type=int)),
        username=str(settings.value("network/socks5/username", "", type=str)),
    )


def save_socks5_settings(
    settings: Socks5ProxySettings,
    password: str = "",
) -> None:
    username = settings.username.strip()
    if settings.enabled:
        build_socks5_url(settings.host, settings.port)

    if username:
        keyring = _load_keyring()
        if password:
            try:
                keyring.set_password(
                    PROXY_CREDENTIAL_SERVICE,
                    PROXY_CREDENTIAL_USERNAME,
                    f"{username}\n{password}",
                )
            except Exception as error:
                raise ProxyConfigurationError(
                    "Could not securely save the SOCKS5 credentials to the "
                    "Windows Credential Manager."
                ) from error
        elif not _saved_proxy_password(keyring, username):
            raise ProxyConfigurationError(
                "Enter the SOCKS5 password. Passwords are stored in the Windows "
                "Credential Manager, not in application settings."
            )
    elif not settings.username:
        _delete_saved_credentials()

    store = QSettings("ClassroomAI", "ClassroomAI")
    store.setValue("network/socks5/enabled", settings.enabled)
    store.setValue("network/socks5/host", settings.host.strip())
    store.setValue("network/socks5/port", settings.port)
    store.setValue("network/socks5/username", username)
    store.sync()
    if store.status() != QSettings.Status.NoError:
        raise ProxyConfigurationError(
            "Could not save SOCKS5 settings to the current Windows user profile."
        )


def configured_socks5_url() -> str | None:
    settings = load_socks5_settings()
    if not settings.enabled:
        return None

    password = ""
    if settings.username:
        keyring = _load_keyring()
        saved = _saved_proxy_password(keyring, settings.username)
        if not saved:
            raise ProxyConfigurationError(
                "The saved SOCKS5 password is unavailable. Re-enter it in "
                "Assistant preferences."
            )
        _, _, password = saved.partition("\n")

    proxy_url = build_socks5_url(
        settings.host,
        settings.port,
        settings.username,
        password,
    )
    return proxy_url


@contextmanager
def websocket_proxy_environment(
    proxy_url: str | None,
) -> Generator[None, None, None]:
    """Temporarily configure websockets without persisting proxy credentials."""
    with _websocket_proxy_lock:
        if proxy_url is None:
            yield
            return

        original = {
            key: value
            for key, value in os.environ.items()
            if key.casefold() == "wss_proxy"
        }
        for key in original:
            os.environ.pop(key, None)
        os.environ["wss_proxy"] = proxy_url
        try:
            yield
        finally:
            for key in tuple(os.environ):
                if key.casefold() == "wss_proxy":
                    os.environ.pop(key, None)
            os.environ.update(original)


@asynccontextmanager
async def gemini_live_connect(
    client: Any,
    *,
    model: str,
    config: Any,
) -> AsyncGenerator[Any, None]:
    """Open a GenAI Live session with the configured SOCKS5 WebSocket proxy."""
    proxy_url = configured_socks5_url()
    stack = AsyncExitStack()
    try:
        await stack.__aenter__()
        with websocket_proxy_environment(proxy_url):
            session = await stack.enter_async_context(
                client.aio.live.connect(model=model, config=config)
            )
        yield session
    except BaseException as error:
        await stack.__aexit__(type(error), error, error.__traceback__)
        raise
    else:
        await stack.aclose()


def create_gemini_client(
    genai_module: Any,
    api_key: str,
    types_module: Any,
    *,
    timeout_ms: int | None = None,
    api_version: str | None = None,
) -> Any:
    """Create a GenAI client with matching HTTP and Live WebSocket proxy routes."""
    proxy_url = configured_socks5_url()
    options: dict[str, object] = {}
    if timeout_ms is not None:
        options["timeout"] = timeout_ms
    if api_version is not None:
        options["api_version"] = api_version

    if proxy_url is not None:
        try:
            import httpx
        except ImportError as error:
            raise ProxyConfigurationError(
                "SOCKS5 support dependencies are missing. Run "
                "'.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
            ) from error

        timeout_seconds = timeout_ms / 1_000 if timeout_ms is not None else 30.0
        sync_client: Any | None = None
        async_client: Any | None = None
        try:
            sync_client = httpx.Client(
                proxy=proxy_url,
                timeout=timeout_seconds,
            )
            async_client = httpx.AsyncClient(
                proxy=proxy_url,
                timeout=timeout_seconds,
            )
        except Exception as error:
            if sync_client is not None:
                sync_client.close()
            raise ProxyConfigurationError(
                "Could not configure the SOCKS5 transport. Check the proxy "
                "address and SOCKS5 dependencies."
            ) from error
        options["httpx_client"] = sync_client
        options["httpx_async_client"] = async_client

    try:
        return genai_module.Client(
            api_key=api_key,
            http_options=types_module.HttpOptions(**options),
        )
    except Exception:
        sync_client = options.get("httpx_client")
        async_client = options.get("httpx_async_client")
        if sync_client is not None:
            sync_client.close()
        if async_client is not None:
            import asyncio

            asyncio.run(async_client.aclose())
        raise


def _load_keyring() -> Any:
    try:
        import keyring
    except ImportError as error:
        raise ProxyConfigurationError(
            "Secure SOCKS5 credential storage is unavailable. Install "
            "'keyring' from requirements.txt."
        ) from error
    return keyring


def _delete_saved_credentials() -> None:
    keyring = _load_keyring()
    try:
        keyring.delete_password(
            PROXY_CREDENTIAL_SERVICE,
            PROXY_CREDENTIAL_USERNAME,
        )
    except keyring.errors.PasswordDeleteError:
        pass
    except Exception as error:
        raise ProxyConfigurationError(
            "Could not remove SOCKS5 credentials from the Windows Credential "
            "Manager."
        ) from error


def _saved_proxy_password(keyring: Any, username: str) -> str | None:
    try:
        saved = keyring.get_password(
            PROXY_CREDENTIAL_SERVICE,
            PROXY_CREDENTIAL_USERNAME,
        )
    except Exception as error:
        raise ProxyConfigurationError(
            "Could not read the SOCKS5 credentials from the Windows Credential "
            "Manager."
        ) from error
    if not saved:
        return None
    saved_username, separator, password = saved.partition("\n")
    if not separator or saved_username != username:
        return None
    return password
