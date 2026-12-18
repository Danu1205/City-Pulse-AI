
import kagglehub
from pathlib import Path

print("Starting UrbanSound8K download...")
print("Please keep this terminal open.")

try:
    dataset_path = kagglehub.dataset_download(
        "chrisfilo/urbansound8k"
    )

    print("\nDownload completed successfully!")
    print("Dataset location:", dataset_path)

    dataset_path = Path(dataset_path)

    print("\nDownloaded files:")
    for item in list(dataset_path.iterdir())[:15]:
        print(item.name)

except Exception as error:
    print("\nDownload failed:")
    print(error)

    