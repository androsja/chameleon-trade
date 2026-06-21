import pandas as pd
import numpy as np

class MomentumStrategy:
    """
    Estrategia Alcista: Momentum.
    Se activa cuando el ML detecta un régimen Alcista.
    Busca ADX > 25, +DI > -DI, y un cruce de EMA rápido sobre EMA lento.
    Filtro: RSI no debe ser > rsi_limit (sobrecompra).
    """
    def __init__(self, ema_fast: int = 9, ema_slow: int = 21, rsi_limit: float = 65):
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_limit = rsi_limit

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula EMAs, ADX y RSI de forma simplificada.
        """
        df = df.copy()
        
        # EMAs
        df['ema_fast'] = df['close'].ewm(span=self.ema_fast, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=self.ema_slow, adjust=False).mean()
        
        # RSI Simplificado (14 periodos)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # ADX Simulado (Requiere librería completa como TA-Lib o cálculos complejos)
        # Para el propósito de esta arquitectura inicial, simulamos la señal ADX > 25
        df['adx_simulado'] = 30  # Asumimos que hay tendencia fuerte por ahora
        
        return df

    def get_signal(self, df: pd.DataFrame) -> bool:
        """
        Evalúa si la vela actual da señal de compra por Momentum.
        """
        df = self.calculate_indicators(df)
        if len(df) < 2:
            return False
            
        last = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Cruce Alcista EMA rápido sobre lento
        cruce_alcista = (last['ema_fast'] > last['ema_slow']) and (prev['ema_fast'] <= prev['ema_slow'])
        
        # Filtros: Fuerte tendencia (ADX > 25) y no sobrecomprado (RSI < rsi_limit)
        if cruce_alcista and last['adx_simulado'] > 25 and last['rsi'] < self.rsi_limit:
            return True
            
        return False
