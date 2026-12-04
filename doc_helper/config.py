import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_PROVIDER_DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    "custom": ("", ""),
}


@dataclass(frozen=True)
class Config:
    docs_dir: Path = PROJECT_ROOT / "docs"
    data_dir: Path = PROJECT_ROOT / ".data"
    provider: str = "openai"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str | None = field(default=None, repr=False)

    @property
    def configured(self) -> bool:
        return bool(self.model and self.base_url and (self.api_key or self.provider == "custom"))

    @classmethod
    def from_env(cls) -> "Config":
        settings = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}

        def setting(name: str) -> str:
            return (settings.get(name) or "").strip()

        provider = setting("PROVIDER").lower() or "openai"
        if provider not in _PROVIDER_DEFAULTS:
            raise ValueError("PROVIDER must be openai, openrouter, or custom.")
        default_url, default_model = _PROVIDER_DEFAULTS[provider]
        model = setting("MODEL") or default_model
        base_url = setting("BASE_URL") or default_url
        if not model or not base_url:
            raise ValueError("The custom provider requires MODEL and BASE_URL.")
        try:
            url = urlsplit(base_url)
            if url.scheme not in {"http", "https"} or not url.hostname or "@" in url.netloc:
                raise ValueError
            url.port
        except ValueError:
            raise ValueError("BASE_URL must be an HTTP(S) URL without embedded credentials.") from None

        data_dir = setting("DOC_HELPER_DATA_DIR")
        return cls(
            data_dir=Path(data_dir).expanduser().resolve() if data_dir else PROJECT_ROOT / ".data",
            provider=provider,
            base_url=base_url,
            model=model,
            api_key=setting("API_KEY") or None,
        )
