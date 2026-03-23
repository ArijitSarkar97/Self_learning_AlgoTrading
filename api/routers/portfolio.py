from __future__ import annotations
from fastapi import APIRouter
from api.schemas.portfolio import PortfolioResponse, Position, Holding, FundItem
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/portfolio", response_model=PortfolioResponse)
async def get_portfolio():
    try:
        from data.ingestion.fyers_fetcher import get_positions, get_holdings, get_funds

        pos_resp = get_positions()
        hld_resp = get_holdings()
        fund_resp = get_funds()

        positions = []
        for p in (pos_resp.get("netPositions") or []):
            positions.append(Position(
                symbol=p.get("symbol", ""),
                net_qty=int(p.get("netQty", 0)),
                avg_price=float(p.get("avgPrice", 0)),
                ltp=float(p.get("ltp", 0)),
                pnl=float(p.get("pl", 0)),
                product_type=p.get("productType"),
            ))

        holdings = []
        for h in (hld_resp.get("holdings") or []):
            cost = float(h.get("costPrice", 0))
            ltp = float(h.get("ltp", 0))
            qty = int(h.get("quantity", 0))
            pnl = (ltp - cost) * qty
            pnl_pct = ((ltp - cost) / cost * 100) if cost else 0
            holdings.append(Holding(
                symbol=h.get("symbol", ""),
                quantity=qty,
                cost_price=cost,
                ltp=ltp,
                pnl=pnl,
                pnl_pct=pnl_pct,
            ))

        funds = []
        total_avail = 0.0
        for f in (fund_resp.get("fund_limit") or []):
            amt = float(f.get("equityAmount", 0))
            funds.append(FundItem(title=f.get("title", ""), amount=amt))
            if "available" in f.get("title", "").lower():
                total_avail = amt

        total_pnl = sum(p.pnl for p in positions) + sum(h.pnl for h in holdings)

        return PortfolioResponse(
            positions=positions,
            holdings=holdings,
            funds=funds,
            total_pnl=total_pnl,
            available_balance=total_avail,
        )
    except Exception as exc:
        logger.error("Portfolio fetch failed: %s", exc)
        return PortfolioResponse()
