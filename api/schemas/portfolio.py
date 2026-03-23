from __future__ import annotations
from typing import Optional
from pydantic import BaseModel


class Position(BaseModel):
    symbol: str
    net_qty: int
    avg_price: float
    ltp: float
    pnl: float
    product_type: Optional[str] = None


class Holding(BaseModel):
    symbol: str
    quantity: int
    cost_price: float
    ltp: float
    pnl: float
    pnl_pct: float


class FundItem(BaseModel):
    title: str
    amount: float


class PortfolioResponse(BaseModel):
    positions: list[Position] = []
    holdings: list[Holding] = []
    funds: list[FundItem] = []
    total_pnl: float = 0.0
    available_balance: float = 0.0
