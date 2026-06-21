import pandas as pd
import numpy as np

class RiskManager:
    """
    Calcula dinámicamente los niveles de riesgo usando
    el Average True Range (ATR) para fijar Stop-Loss y Take-Profit.
    """
    def __init__(self, period=14, sl_multiplier=2.0, tp_multiplier=3.0):
        self.period = period
        self.sl_multiplier = sl_multiplier
        self.tp_multiplier = tp_multiplier

    def calculate_atr(self, df: pd.DataFrame) -> float:
        """
        Calcula el valor del ATR basado en un DataFrame OHLCV histórico.
        """
        if len(df) < self.period + 1:
            return 0.0 # No hay suficientes datos
            
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        
        # Promedio móvil simple o exponencial del TR
        atr = true_range.rolling(self.period).mean()
        return atr.iloc[-1]

    def get_exit_levels(self, entry_price: float, atr_value: float, is_long: bool = True):
        """
        Retorna los precios de Stop-Loss y Take-Profit basados en el ATR.
        """
        if is_long:
            stop_loss = entry_price - (atr_value * self.sl_multiplier)
            take_profit = entry_price + (atr_value * self.tp_multiplier)
        else:
            stop_loss = entry_price + (atr_value * self.sl_multiplier)
            take_profit = entry_price - (atr_value * self.tp_multiplier)
            
        return {
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "atr_value": atr_value
        }
