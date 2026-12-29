"""Settings for pricing_agent, read from the environment (see .env.example)."""
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dsd_common.secrets import load_key_vault

load_key_vault()  # D52: secrets from Azure Key Vault when AZURE_KEYVAULT_URL is set, else .env


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    # How an arm's sampled posterior p is ranked. "best": p alone, because since D41 p is how often that discount was
    # the best one by replay, so the price is already inside it. "revenue": p x price, for POSTERIOR_UPDATE=sell_through
    # in learning, where p is a sell-through rate.
    bandit_score: str = "best"
    # Deepest discount while a batch can still be sold tomorrow (D48); its last day keeps every arm. 1 turns it off.
    hold_back_max_cut: float = Field(default=0.1, ge=0, le=1)
    memory_url: str = "http://memory:8005"  # sell-through rates (st: keys) for expected_recovery
    rates_timeout_s: float = 1.0


settings = Settings()
