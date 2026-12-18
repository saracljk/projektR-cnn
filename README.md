# ProjektR-CNN
Usporedba metoda klasifikacije slika temeljenih na konvolucijskim neuronskim mrežama – Projekt R, FER 2026./2027.
## Instalacija

```
git clone https://github.com/saracljk/projektR-cnn.git
cd projektR-cnn
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (na Macu/Linuxu: source .venv/bin/activate)
pip install -r requirements.txt
```

## Podaci (`src/data.py`)

Skupovi podataka se skidaju automatski u mapu `data/` (nije na GitHubu) pri prvom pokretanju.

| Dataset | Train | Val | Test | Klase |
|---|---|---|---|---|
| CIFAR-10 | 45 000 | 5 000 | 10 000 | 10 |
| CIFAR-100 | 45 000 | 5 000 | 10 000 | 100 |
| Imagenette (160px) | 8 523 | 946 | 3 925 | 10 |

Val je 10 % službenog train skupa, uvijek ista podjela (seed 42). Test je službeni test skup
(kod Imagenettea službeni "val").

### Korištenje

```python
from src.data import get_dataloaders

# treniranje iz nule (CIFAR 32x32, Imagenette 128x128, s augmentacijom)
train_loader, val_loader, test_loader, num_classes = get_dataloaders("cifar10")

# predtrenirani modeli / fine-tuning (224x224, ImageNet normalizacija)
train_loader, val_loader, test_loader, num_classes = get_dataloaders("cifar100", pretrained=True, batch_size=64)

# izvlačenje značajki za linear probe / SVM (bez augmentacija)
train_loader, val_loader, test_loader, num_classes = get_dataloaders("imagenette", pretrained=True, augment=False)

for images, labels in train_loader:   # jedna epoha
    ...
```

### Parametri `get_dataloaders`

| Parametar | Zadano | Opis |
|---|---|---|
| `dataset` | – | `"cifar10"`, `"cifar100"` ili `"imagenette"` |
| `batch_size` | 128 | broj slika po batchu (smanjiti za velike modele na 224x224) |
| `pretrained` | False | True = 224x224 i ImageNet normalizacija |
| `augment` | True | False = train bez augmentacija |
| `val_percent` | 0.1 | udio traina koji ide u validaciju |
| `seed` | 42 | ne mijenjati, da svi imaju istu podjelu |
| `num_workers` | 2 | lokalno na Windowsima staviti 0 |

### Provjera

```
python -m src.data
```
Ispiše veličine skupova i oblik jednog batcha za sva tri dataseta.

## Pokretanje na Colabu
https://colab.research.google.com/github/saracljk/projektR-cnn/blob/main/notebooks/colab_run.ipynb
(Runtime → Change runtime type → T4 GPU, pa pokrenuti ćelije redom)