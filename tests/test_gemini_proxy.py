from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from google import genai
from google.genai import types
from PySide6.QtCore import QSettings

from networking.gemini_proxy import (
    PROXY_CREDENTIAL_SERVICE,
    PROXY_CREDENTIAL_USERNAME,
    ProxyConfigurationError,
    Socks5ProxySettings,
    build_socks5_url,
    create_gemini_client,
    gemini_live_connect,
    save_socks5_settings,
)


class Socks5ProxyTests(unittest.TestCase):
    def test_builds_remote_dns_proxy_url_and_encodes_credentials(self) -> None:
        self.assertEqual(
            build_socks5_url("proxy.example", 1080),
            "socks5h://proxy.example:1080",
        )
        self.assertEqual(
            build_socks5_url(
                "2001:db8::1",
                1081,
                "user@domain",
                "p@ss:word",
            ),
            "socks5h://user%40domain:p%40ss%3Aword@[2001:db8::1]:1081",
        )

    def test_rejects_missing_host_and_partial_authentication(self) -> None:
        with self.assertRaisesRegex(ProxyConfigurationError, "host"):
            build_socks5_url("", 1080)
        with self.assertRaisesRegex(ProxyConfigurationError, "both"):
            build_socks5_url("proxy.example", 1080, username="user")

    def test_saves_proxy_password_only_to_the_credential_store(self) -> None:
        stored_values: dict[str, object] = {}
        store = Mock()
        store.setValue.side_effect = (
            lambda name, value: stored_values.__setitem__(name, value)
        )
        store.status.return_value = QSettings.Status.NoError
        keyring = Mock()

        class FakeQSettings:
            Status = QSettings.Status

            def __new__(cls, organization: str, application: str) -> Mock:
                del cls, organization, application
                return store

        settings = Socks5ProxySettings(
            enabled=True,
            host="proxy.example",
            port=1080,
            username="student",
        )

        with (
            patch("networking.gemini_proxy.QSettings", FakeQSettings),
            patch("networking.gemini_proxy._load_keyring", return_value=keyring),
        ):
            save_socks5_settings(settings, "private-proxy-password")

        keyring.set_password.assert_called_once_with(
            PROXY_CREDENTIAL_SERVICE,
            PROXY_CREDENTIAL_USERNAME,
            "student\nprivate-proxy-password",
        )
        self.assertNotIn("private-proxy-password", repr(stored_values))
        self.assertEqual(stored_values["network/socks5/host"], "proxy.example")
        self.assertEqual(stored_values["network/socks5/username"], "student")

    def test_creates_sdk_http_clients_that_use_the_socks_proxy(self) -> None:
        with patch(
            "networking.gemini_proxy.configured_socks5_url",
            return_value="socks5h://proxy.example:1080",
        ):
            client = create_gemini_client(
                genai,
                "not-a-real-api-key",
                types,
                timeout_ms=2_000,
                api_version="v1beta",
            )
        try:
            import httpx

            sdk_client = client._api_client
            self.assertIsInstance(sdk_client._httpx_client, httpx.Client)
            self.assertIsInstance(sdk_client._async_httpx_client, httpx.AsyncClient)
            self.assertEqual(sdk_client._http_options.api_version, "v1beta")
        finally:
            client.close()
            asyncio.run(client.aio.aclose())

    def test_live_connection_uses_proxy_temporarily_without_leaking_credentials(self) -> None:
        class FakeLiveConnection:
            async def __aenter__(self) -> str:
                self.proxy_during_connect = os.environ.get("wss_proxy")
                return "session"

            async def __aexit__(
                self,
                exception_type: object,
                exception: object,
                traceback: object,
            ) -> None:
                del exception_type, exception, traceback

        connection = FakeLiveConnection()
        live = Mock()
        live.connect.return_value = connection
        client = SimpleNamespace(aio=SimpleNamespace(live=live))

        async def open_session() -> str:
            async with gemini_live_connect(client, model="test-model", config={}):
                self.assertEqual(
                    os.environ.get("wss_proxy"),
                    "existing-proxy-value",
                )
                return "connected"

        with (
            patch.dict(os.environ, {"wss_proxy": "existing-proxy-value"}),
            patch(
                "networking.gemini_proxy.configured_socks5_url",
                return_value="socks5h://user:secret@proxy.example:1080",
            ),
        ):
            self.assertEqual(asyncio.run(open_session()), "connected")
            self.assertEqual(
                connection.proxy_during_connect,
                "socks5h://user:secret@proxy.example:1080",
            )
            self.assertEqual(os.environ["wss_proxy"], "existing-proxy-value")


if __name__ == "__main__":
    unittest.main()
