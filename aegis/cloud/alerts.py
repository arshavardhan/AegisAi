"""Delivery of alerts to webhooks and email."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import smtplib
import socket
import ssl
import time
from email.message import EmailMessage
from typing import Any
from urllib.parse import urlsplit

import httpx

from aegis.cloud.errors import ApiError
from aegis.cloud.settings import CloudSettings


class DeliveryError(Exception):
    """An alert could not be delivered."""


def check_webhook_url(url: str) -> None:
    """Accept only plain HTTPS addresses."""
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme == "https"
            and bool(parts.hostname)
            and parts.port in (None, 443)
            and parts.username is None
        )
    except ValueError:
        valid = False
    if not valid or len(url) > 2000:
        raise ApiError(
            422, "invalid_input", "Enter a web address that starts with https://."
        )


async def _public_address(host: str) -> str:
    """Resolve a host, refusing addresses inside our own network."""
    try:
        found = await asyncio.get_running_loop().getaddrinfo(
            host, 443, type=socket.SOCK_STREAM
        )
    except (OSError, UnicodeError) as exc:
        raise DeliveryError(f"{host} could not be found.") from exc
    addresses = [ipaddress.ip_address(info[4][0]) for info in found]
    if not addresses or not all(
        address.is_global and not address.is_multicast for address in addresses
    ):
        raise DeliveryError(f"{host} is not a public address.")
    return str(addresses[0])


async def send_webhook(
    http: httpx.AsyncClient, url: str, secret: str, payload: dict[str, Any]
) -> None:
    """Post a signed JSON alert."""
    parts = urlsplit(url)
    address = await _public_address(parts.hostname)
    body = json.dumps(payload, ensure_ascii=False).encode()
    timestamp = str(int(time.time()))
    signature = hmac.new(
        secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256
    ).hexdigest()
    # Connect to the address that was checked. Resolving the name again could
    # give a different, internal one.
    target = httpx.URL(url).copy_with(host=address)
    try:
        response = await http.post(
            target,
            content=body,
            headers={
                "Host": parts.hostname,
                "Content-Type": "application/json",
                "X-Aegis-Timestamp": timestamp,
                "X-Aegis-Signature": signature,
            },
            extensions={"sni_hostname": parts.hostname},
            follow_redirects=False,
            timeout=10,
        )
    except httpx.HTTPError as exc:
        raise DeliveryError(f"{parts.hostname} did not respond.") from exc
    if not response.is_success:
        raise DeliveryError(f"{parts.hostname} answered HTTP {response.status_code}.")


def _send_email(settings: CloudSettings, to: str, subject: str, text: str) -> None:
    message = EmailMessage()
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = " ".join(subject.split())
    message.set_content(text)
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20) as server:
        server.starttls(context=ssl.create_default_context())
        if settings.smtp_username and settings.smtp_password:
            server.login(
                settings.smtp_username, settings.smtp_password.get_secret_value()
            )
        server.send_message(message)


async def deliver(
    settings: CloudSettings,
    http: httpx.AsyncClient,
    channel: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    """Send one alert. ``payload["text"]`` is also what Slack displays."""
    if channel["kind"] == "webhook":
        await send_webhook(http, channel["target"], channel["secret"], payload)
        return
    try:
        await asyncio.to_thread(
            _send_email, settings, channel["target"], payload["title"], payload["text"]
        )
    except (OSError, smtplib.SMTPException) as exc:
        raise DeliveryError(f"The email was not accepted: {exc!r}") from exc
