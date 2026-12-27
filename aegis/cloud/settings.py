"""Environment configuration of AegisAI Cloud."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class CloudSettings(BaseSettings):
    """Settings read from the environment or a ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    # Supabase
    supabase_url: str
    supabase_publishable_key: str
    database_url: SecretStr
    db_pool_size: int = Field(default=10, ge=1)

    # Claim checking. Without a key the endpoint answers 503.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(
        default="gemini-3.8-flash", validation_alias="AEGIS_GEMINI_MODEL"
    )
    gemini_timeout_seconds: float = Field(default=60.0, gt=0)
    gemini_max_concurrency: int = Field(default=20, ge=1)
    #: Claims per day over all workspaces: the ceiling on provider spending.
    daily_claims_cap: int = Field(
        default=1000, ge=0, validation_alias="AEGIS_DAILY_CLAIMS_CAP"
    )

    #: Google's terms restrict automated collection of search-grounded answers.
    #: Enable only if your agreement with Google allows it.
    claims_via_api_key: bool = Field(
        default=False, validation_alias="AEGIS_CLAIMS_VIA_API_KEY"
    )

    #: Agent investigations per day over all workspaces.
    daily_investigations_cap: int = Field(
        default=500, ge=0, validation_alias="AEGIS_DAILY_INVESTIGATIONS_CAP"
    )

    #: Signs trained models. Without it, training is switched off, because a
    #: model that was altered in the database could run code when loaded.
    artifact_key: SecretStr | None = Field(
        default=None, validation_alias="AEGIS_ARTIFACT_KEY"
    )
    #: Run background jobs inside the web process. Turn off when separate
    #: workers (python -m aegis.cloud.worker) do them.
    embedded_worker: bool = Field(
        default=True, validation_alias="AEGIS_EMBEDDED_WORKER"
    )
    public_url: str = Field(
        default="http://127.0.0.1:8000", validation_alias="AEGIS_PUBLIC_URL"
    )

    # Alert emails. Without a host only webhooks are offered.
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from: str | None = None

    # Billing. Without these only the free plan is offered.
    razorpay_key_id: str | None = None
    razorpay_key_secret: SecretStr | None = None
    razorpay_webhook_secret: SecretStr | None = None

    max_items_per_request: int = Field(default=1000, ge=1)
    max_body_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)

    @property
    def auth_url(self) -> str:
        return self.supabase_url.rstrip("/") + "/auth/v1"

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)

    @property
    def billing_enabled(self) -> bool:
        return bool(
            self.razorpay_key_id
            and self.razorpay_key_secret
            and self.razorpay_webhook_secret
        )


STATIC_DIR = Path(__file__).parent / "static"
