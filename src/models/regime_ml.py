from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np

class RegimeClassifier:
    """
    Clasificador de Machine Learning para detectar el régimen de mercado.
    Dictamina si el mercado está Alcista (1), Bajista (-1) o Lateral (0).
    """
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False

    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crea características técnicas para entrenar el modelo.
        """
        df = df.copy()
        df['returns'] = df['close'].pct_change()
        df['volatility'] = df['returns'].rolling(window=14).std()
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        
        # Etiquetado simple para entrenamiento (Ejemplo de lógica para régimen futuro)
        # 1: Sube más de 1%, -1: Cae más de 1%, 0: Rango
        future_returns = df['close'].shift(-5) / df['close'] - 1
        
        conditions = [
            (future_returns > 0.01),
            (future_returns < -0.01)
        ]
        choices = [1, -1]
        df['target'] = np.select(conditions, choices, default=0)
        
        return df.dropna()

    def train(self, df: pd.DataFrame):
        """
        Entrena el modelo con datos históricos del índice base (Ej. SPY).
        """
        df_features = self._create_features(df)
        
        features = ['returns', 'volatility', 'sma_20', 'sma_50']
        X = df_features[features]
        y = df_features['target']
        
        if not X.empty:
            self.model.fit(X, y)
            self.is_trained = True
            print("✅ Modelo de regímenes entrenado exitosamente.")

    def predict_regime(self, df: pd.DataFrame) -> int:
        """
        Predice el régimen actual para la última vela.
        Retorna: 1 (Alcista), -1 (Bajista), 0 (Lateral/Ranging)
        """
        if not self.is_trained:
            print("⚠️ El modelo no está entrenado. Usando régimen por defecto (Neutral).")
            return 0
            
        df_features = self._create_features(df)
        if df_features.empty:
            return 0
            
        features = ['returns', 'volatility', 'sma_20', 'sma_50']
        latest_data = df_features[features].iloc[[-1]]
        
        prediction = self.model.predict(latest_data)
        return int(prediction[0])
