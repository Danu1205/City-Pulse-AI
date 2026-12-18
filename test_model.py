
import torch

from models.cnn_model import CityPulseCNN

model = CityPulseCNN()

# Simulate one training batch
dummy_input = torch.randn(32, 1, 128, 173)

# Forward pass
output = model(dummy_input)

# Parameter count
total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

assert output.shape == (32, 10)

print("\nSUCCESS: CNN forward pass working!")
