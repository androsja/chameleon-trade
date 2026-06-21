import pandas as pd

class MeanReversionStrategy:
    """
    Estrategia de Rango: Reversión a la Media.
    Se activa cuando el ML detecta un régimen Lateral (Ranging).
    Busca acciones sobrevendidas (RSI < rsi_oversold).
    """
    def __init__(self, rsi_period: int = 14, rsi_oversold: float = 35):
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold

    def calculate_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        return df

    def get_signal(self, df: pd.DataFrame) -> bool:
        """
        Evalúa si hay una oportunidad de reversión al alza.
        """
        df = self.calculate_rsi(df)
        if len(df) < 1:
            return False
            
        last_rsi = df['rsi'].iloc[-1]
        
        # Señal de compra si RSI está por debajo del límite de sobreventa
        if last_rsi < self.rsi_oversold:
            return True
            
        return False
