import pandas as pd
from datetime import datetime, timedelta
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from src.config import APCA_API_KEY_ID, APCA_API_SECRET_KEY

class AlpacaDataIngestor:
    """
    Módulo 1: Orquestación de Datos y Conectividad.
    Se encarga de descargar el historial de velas japonesas (OHLCV)
    usando la API de Alpaca.
    """
    def __init__(self):
        # Inicializar el cliente histórico con las credenciales de lectura
        try:
            self.client = StockHistoricalDataClient(
                api_key=APCA_API_KEY_ID,
                secret_key=APCA_API_SECRET_KEY
            )
            print("✅ Conectado a Alpaca Historical Data API.")
        except Exception as e:
            print(f"❌ Error al conectar con Alpaca API: {e}")
            raise

    def get_daily_historical_data(self, symbols: list, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """
        Extrae datos históricos diarios para una lista de símbolos.
        
        :param symbols: Lista de tickers (ej. ["SPY", "QQQ", "AAPL", "NU", "PAYO"])
        :param start_date: Fecha de inicio de los datos
        :param end_date: Fecha de fin de los datos
        :return: DataFrame de pandas con los datos OHLCV
        """
        try:
            # Crear la solicitud de barras (velas japonesas)
            request_params = StockBarsRequest(
                symbol_or_symbols=symbols,
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date
            )

            # Extraer las barras desde Alpaca
            print(f"⏳ Descargando datos para {symbols} desde {start_date.date()} hasta {end_date.date()}...")
            bars = self.client.get_stock_bars(request_params)

            # Convertir a DataFrame de Pandas usando la funcionalidad nativa de alpaca-py
            df = bars.df
            print("✅ Datos descargados exitosamente.")
            return df

        except Exception as e:
            print(f"❌ Error descargando datos históricos: {e}")
            return pd.DataFrame()

# =====================================================================
# BLOQUE DE PRUEBA LOCAL (Solo se ejecuta si corres este script directamente)
# =====================================================================
if __name__ == "__main__":
    ingestor = AlpacaDataIngestor()
    
    # Definir el marco temporal (últimos 30 días)
    end = datetime.now()
    start = end - timedelta(days=30)
    
    # Lista de activos líquidos solicitada en el PlanTrabajo
    activos = ["SPY", "QQQ", "AAPL", "NU", "PAYO"]
    
    # Extraer datos
    df_historico = ingestor.get_daily_historical_data(
        symbols=activos,
        start_date=start,
        end_date=end
    )
    
    # Mostrar resultados si la extracción fue exitosa
    if not df_historico.empty:
        print("\n📊 Vista previa de los datos extraídos:")
        print(df_historico.head(10))
        print("\nResumen estructural del DataFrame:")
        print(df_historico.info())
