
import torch

from preprocessing.dataset import create_datasets

print("Creating datasets...")

train_dataset, val_dataset, test_dataset = create_datasets()

print("\nDataset sizes:")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

print("\nLoading one training sample...")

features, label = train_dataset[0]

print("Feature shape:", features.shape)
print("Feature dtype:", features.dtype)
print("Label:", label.item())
print("Label dtype:", label.dtype)

assert features.shape == (1, 128, 173)
assert features.dtype == torch.float32
assert label.dtype == torch.long
assert 0 <= label.item() < 10

print("\nSUCCESS: Dataset is working correctly!")
