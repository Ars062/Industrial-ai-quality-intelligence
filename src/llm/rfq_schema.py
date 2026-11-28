from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RFQExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    rfq_number: str | None = None
    buyer: str | None = None
    supplier: str | None = None
    part_number: str | None = None
    part_name: str | None = None
    description: str | None = None
    quantity: int | None = None
    unit: str | None = None
    unit_price: float | None = None
    currency: str | None = None
    lead_time_days: int | None = None
    delivery_date: str | None = None
    incoterm: str | None = None
    quality_requirements: list[str] = Field(default_factory=list)
    notes: str | None = None
