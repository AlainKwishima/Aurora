"""
Rwanda Airport Weather Forecasting System
=========================================

Demonstration of point-based weather forecasting for Rwanda's airports
using the customized Aurora model.
"""

import torch
import pandas as pd
from datetime import datetime, timedelta
from rwanda.config import RwandaConfig
from rwanda.model import create_rwanda_model, RwandaAirportAviationSystem
from rwanda.data_processing import MemoryEfficientDataProcessor

def main():
    print("🌍 Initializing Rwanda Airport Weather Forecasting System...")
    config = RwandaConfig()

    # 1. Initialize model
    print("📦 Loading model...")
    model = create_rwanda_model(config, model_type='lightning', pretrained=False)

    # 2. Setup Aviation System
    aviation_system = RwandaAirportAviationSystem(model, config)

    # 3. Generate sample data
    print("📊 Generating sample data for analysis...")
    processor = MemoryEfficientDataProcessor(config)
    synthetic_data = processor.generate_synthetic_rwanda_data(
        start_date="2024-01-01",
        end_date="2024-01-02"
    )

    full_dataset = synthetic_data['surface']
    for k in ['atmospheric', 'static']:
        if k in synthetic_data:
            full_dataset = full_dataset.merge(synthetic_data[k], compat='override')

    sequences = processor.create_sequences(
        full_dataset,
        sequence_length=config.DATA_CONFIG['sequence_length'],
        prediction_horizon=1
    )

    input_batch, _ = processor.convert_to_aurora_format(sequences[0])

    # 4. Generate forecasts
    print(f"\n✈️ Generating forecasts for {len(aviation_system.airports)} airports...\n")
    forecasts = aviation_system.get_airport_forecasts(input_batch)

    # 5. Display results
    results = []
    for name, forecast in forecasts.items():
        weather = forecast['weather']
        risks = forecast['risks']
        temp_c = weather.get('2t', 273.15) - 273.15
        u, v = weather.get('10u', 0), weather.get('10v', 0)
        wind_speed_knots = (u**2 + v**2)**0.5 * 1.94384

        results.append({
            'Airport': name.replace('_', ' '),
            'ICAO': forecast['metadata']['icao'],
            'Temp (°C)': f"{temp_c:.1f}",
            'Wind (kt)': f"{wind_speed_knots:.1f}",
            'Rain (mm)': f"{weather.get('tp', 0):.2f}",
            'Wind Risk': risks['wind'],
            'Vis Risk': risks['visibility'],
            'TS Risk': risks['thunderstorm']
        })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
