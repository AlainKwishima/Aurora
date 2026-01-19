"""Example script showing how to use Aurora for 10-hour advance weather predictions."""

from datetime import datetime, timedelta
import torch
from aurora import AuroraSmallPretrained, Aurora10h, Batch, Metadata

def main():
    # Option 1: Using the new specialized Aurora10h class
    print("Option 1: Using Aurora10h class")
    model_10h = Aurora10h(use_lora=False)
    # model_10h.load_checkpoint() # Uncomment to load actual weights

    # Option 2: Using the flexible forward method with a standard model
    print("\nOption 2: Using flexible forward method")
    model = AuroraSmallPretrained(use_lora=False)
    # model.load_checkpoint() # Uncomment to load actual weights

    # Create dummy data for Rwanda region
    H, W = 17, 32
    batch = Batch(
        surf_vars={k: torch.randn(1, 2, H, W) for k in ("2t", "10u", "10v", "msl")},
        static_vars={k: torch.randn(H, W) for k in ("lsm", "z", "slt")},
        atmos_vars={k: torch.randn(1, 2, 4, H, W) for k in ("z", "u", "v", "t", "q")},
        metadata=Metadata(
            lat=torch.linspace(2.0, 1.0, H),
            lon=torch.linspace(28.8, 30.9, W),
            time=(datetime(2020, 1, 1, 12, 0),),
            atmos_levels=(100, 250, 500, 850),
        ),
    )

    # Predict with 10-hour lead time using flexible forward
    ten_hours = timedelta(hours=10)
    print(f"Generating prediction with {ten_hours} lead time...")

    with torch.inference_mode():
        prediction = model.forward(batch, lead_time=ten_hours)

    print(f"Prediction target time: {prediction.metadata.time[0]}")
    print(f"Temperature prediction shape: {prediction.surf_vars['2t'].shape}")

    # Verify the time difference
    original_time = batch.metadata.time[0]
    predicted_time = prediction.metadata.time[0]
    difference = predicted_time - original_time
    print(f"Lead time verified: {difference}")

if __name__ == "__main__":
    main()
