"""Example script showing how to use Aurora for ensemble weather forecasting."""

from datetime import datetime, timedelta
import torch
import numpy as np
from aurora import AuroraSmallPretrained, ensemble_rollout, Batch, Metadata

def main():
    print("Initializing Aurora ensemble rollout...")
    model = AuroraSmallPretrained(use_lora=False)

    # Create dummy data
    H, W = 16, 16
    batch = Batch(
        surf_vars={k: torch.randn(1, 2, H, W) for k in ("2t", "10u", "10v", "msl")},
        static_vars={k: torch.randn(H, W) for k in ("lsm", "z", "slt")},
        atmos_vars={k: torch.randn(1, 2, 4, H, W) for k in ("z", "u", "v", "t", "q")},
        metadata=Metadata(
            lat=torch.linspace(2.0, 1.0, H),
            lon=torch.linspace(28.8, 30.9, W),
            time=(datetime(2020, 1, 1, 12, 0), datetime(2020, 1, 1, 18, 0)),
            atmos_levels=(100, 250, 500, 850),
        ),
    )

    # Perform ensemble rollout with 3 members and 2 steps (12 hours)
    n_members = 3
    steps = 2
    noise_std = 0.05

    print(f"Running ensemble rollout with {n_members} members for {steps} steps...")

    with torch.inference_mode():
        # ensemble_rollout yields a list of batches at each step
        for i, ensemble_members in enumerate(ensemble_rollout(model, batch, steps=steps, n=n_members, noise_std=noise_std)):
            print(f"\nStep {i+1} (Lead time: {(i+1)*6}h):")

            # Extract temperature for all members to calculate mean and spread
            temps = [member.surf_vars['2t'].cpu().numpy() for member in ensemble_members]
            ensemble_mean = np.mean(temps)
            ensemble_spread = np.std(temps)

            print(f"  Ensemble Mean Temperature: {ensemble_mean:.2f} K")
            print(f"  Ensemble Spread (Uncertainty): {ensemble_spread:.4f}")

            for j, member in enumerate(ensemble_members):
                print(f"    Member {j+1} prediction: {member.surf_vars['2t'].mean().item():.2f} K")

    print("\nEnsemble forecasting complete. Higher spread indicates lower confidence in the prediction.")

if __name__ == "__main__":
    main()
