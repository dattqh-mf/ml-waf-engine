from typing import Literal

from pydantic import BaseModel, Field


class InspectRequest(BaseModel):
    ip: str = Field(max_length=64)
    method: str = Field("GET", max_length=16)
    path: str = Field("/", max_length=8192)
    query: str = Field("", max_length=65536)
    body: str = Field("", max_length=1_000_000)
    headers: dict[str, str] = {}
    cookies: dict[str, str] = {}


class LoginResult(BaseModel):
    ip: str = Field(max_length=64)
    username: str = Field("", max_length=256)
    success: bool


class Verdict(BaseModel):
    action: Literal["allow", "block"]
    attack_type: str | None = None  # sqli | xss | anomalous | csrf | bruteforce
    score: float
    reason: str
    latency_ms: float = 0.0
