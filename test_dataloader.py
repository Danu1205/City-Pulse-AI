
import torch

from preprocessing.dataloader import create_dataloaders

print("Creating DataLoaders...")

train_loader, val_loader, test_loader = create_dataloaders()

print("\nNumber of batches:")
print("Training:", len(train_loader))
print("Validation:", len(val_loader))
print("Testing:", len(test_loader))

# Get one training batch
features, labels = next(iter(train_loader))

print("\nTraining batch:")
print("Features shape:", features.shape)
print("Labels shape:", labels.shape)
print("Feature dtype:", features.dtype)
print("Label dtype:", labels.dtype)

assert features.shape[1:] == (1, 128, 173)
assert labels.dtype == torch.long

print("\nSUCCESS: DataLoaders are working!")
