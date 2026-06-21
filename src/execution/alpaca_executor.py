import os
import logging
from typing import Dict, List, Any, Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from src.config import APCA_API_KEY_ID, APCA_API_SECRET_KEY, APCA_API_BASE_URL

logger = logging.getLogger(__name__)

class AlpacaExecutor:
    """
    Module 5: Algorithmic Execution and Complex Order Management.
    Handles the execution of trades in Alpaca Markets using Bracket Orders (OCO),
    and enforces quantitative safety guardrails like daily loss limits,
    position duplicates check, and a manual emergency kill switch.
    """
    def __init__(self, daily_loss_limit_pct: float = 0.02):
        self.daily_loss_limit_pct = daily_loss_limit_pct
        
        # Connect to Alpaca Trading Client using keys from config
        try:
            self.client = TradingClient(
                api_key=APCA_API_KEY_ID,
                secret_key=APCA_API_SECRET_KEY,
                url_override=APCA_API_BASE_URL
            )
            print("✅ Conectado a Alpaca Trading API.")
        except Exception as e:
            print(f"❌ Error al conectar con Alpaca Trading API: {e}")
            raise

    def check_daily_loss_limit(self) -> bool:
        """
        Checks if the daily loss limit has been breached.
        Uses account.equity and account.last_equity.
        
        :return: True if the daily loss limit is breached, False otherwise.
        """
        try:
            account = self.client.get_account()
            equity = float(account.equity)
            last_equity = float(account.last_equity)
            
            if last_equity <= 0:
                return False
                
            daily_pnl_pct = (equity - last_equity) / last_equity
            
            # If loss exceeds the threshold (e.g. -2% daily draw)
            if daily_pnl_pct <= -self.daily_loss_limit_pct:
                logger.error(f"🛡️ Risk limit breach: Daily return is {daily_pnl_pct*100:.2f}% which is <= -{self.daily_loss_limit_pct*100:.2f}% limit.")
                return True
                
            return False
        except Exception as e:
            logger.error(f"Error checking daily loss limit: {e}")
            # Err on the side of caution: block if check fails
            return True

    def has_open_position(self, symbol: str) -> bool:
        """
        Checks if there is already an active position for the given symbol.
        
        :param symbol: Ticker symbol to query.
        :return: True if a position is open, False otherwise.
        """
        try:
            positions = self.client.get_all_positions()
            for pos in positions:
                if pos.symbol == symbol.upper():
                    return True
            return False
        except Exception as e:
            logger.error(f"Error checking position status for {symbol}: {e}")
            # Block trade on error to avoid duplicate execution
            return True

    def place_bracket_order(self, 
                            symbol: str, 
                            qty: int, 
                            stop_loss_price: float, 
                            take_profit_price: float) -> Optional[Any]:
        """
        Submits a market buy order with nested Stop-Loss and Take-Profit as a Bracket Order (OCO).
        
        :param symbol: Ticker symbol to purchase.
        :param qty: Quantity of shares to buy.
        :param stop_loss_price: Trigger price for the Stop-Loss.
        :param take_profit_price: Limit price for the Take-Profit.
        :return: Submitted order response if successful, None otherwise.
        """
        symbol = symbol.upper()
        
        if qty <= 0:
            logger.error(f"Order rejected: Quantity must be greater than 0. Got {qty}.")
            return None
            
        # Safety check: Daily loss limit
        if self.check_daily_loss_limit():
            logger.error("Order rejected: Account has breached the daily loss limit.")
            return None
            
        # Safety check: Duplicate positions
        if self.has_open_position(symbol):
            logger.warning(f"Order rejected: Already holding an active position in {symbol}.")
            return None
            
        try:
            # Construct Bracket sub-requests
            stop_loss = StopLossRequest(stop_price=round(stop_loss_price, 2))
            take_profit = TakeProfitRequest(limit_price=round(take_profit_price, 2))
            
            # Construct Bracket Market Order
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                order_class=OrderClass.BRACKET,
                stop_loss=stop_loss,
                take_profit=take_profit
            )
            
            logger.info(f"Submitting bracket order for {qty} shares of {symbol}. SL: {stop_loss_price:.2f}, TP: {take_profit_price:.2f}")
            order = self.client.submit_order(order_data=order_request)
            logger.info(f"✅ Bracket order submitted successfully. Order ID: {order.id}")
            return order
        except Exception as e:
            logger.error(f"❌ Failed to submit bracket order for {symbol}: {e}")
            return None

    def kill_switch(self) -> Dict[str, int]:
        """
        Emergency Kill Switch: Cancels all open orders and liquidates all open positions immediately.
        
        :return: Dict summarizing actions taken.
        """
        logger.warning("🚨 EMERGENCY KILL SWITCH TRIGGERED: Canceling all orders and liquidating all positions.")
        canceled_orders_count = 0
        closed_positions_count = 0
        
        try:
            # Cancel all active/open orders
            cancel_results = self.client.cancel_orders()
            canceled_orders_count = len(cancel_results) if cancel_results else 0
            logger.info(f"Canceled {canceled_orders_count} active orders.")
        except Exception as e:
            logger.error(f"Error canceling orders in kill switch: {e}")
            
        try:
            # Liquidate all open positions (automatically cancels orders associated with those assets too)
            close_results = self.client.close_all_positions(cancel_orders=True)
            closed_positions_count = len(close_results) if close_results else 0
            logger.info(f"Closed {closed_positions_count} open positions.")
        except Exception as e:
            logger.error(f"Error liquidating positions in kill switch: {e}")
            
        return {
            "canceled_orders": canceled_orders_count,
            "closed_positions": closed_positions_count
        }
