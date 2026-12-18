import csv
import random
from pathlib import Path
import numpy as np
import torch

RESULT_FIELDS = ["model", "dataset", "metoda", "rezolucija", "optimizator", "lr", "epohe", "najbolja_epoha", "val_acc", "test_acc", "vrijeme_min"]

def set_seed(seed=42):
    random.seed(seed) # za Python generator
    np.random.seed(seed) # za numpy generator
    torch.manual_seed(seed) # za pytorch generator na cpu
    torch.cuda.manual_seed_all(seed) # na gpu

# True -> ako nvidia gpu
# kreira objekt koji odreduje kamo slati podatke
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

#upis jednog reda u tablicu rezultata
def save_result(row, path="results/results.csv"):
    missing = set(RESULT_FIELDS) - set(row) # provjera popunjenosti stupaca
    if missing:
        raise ValueError(f"Nedostaju stupci: {sorted(missing)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({k: row[k] for k in RESULT_FIELDS})

# prikaz n slika iz prvog batcha - provjera augmentacije
def show_images(loader, mean, std, classes=None, n=16):
    import matplotlib.pyplot as plt

    images, labels = next(iter(loader))
    images, labels = images[:n], labels[:n]          
    images = images * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)

    cols = 8
    rows = (len(images) + cols - 1) // cols        
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    for ax in axes.flat:                             
        ax.axis("off")
    for ax, img, label in zip(axes.flat, images, labels):
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(classes[label] if classes else int(label), fontsize=8)
    plt.tight_layout()
    plt.show()