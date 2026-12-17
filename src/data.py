# učitavanje skupova podataka, podjela train/val/test
import torch
from torchvision.transforms import v2
from pathlib import Path
from torchvision import datasets
from torch.utils.data import DataLoader, Subset

data_dir = Path(__file__).resolve().parent.parent / "data"
#normalizacijske vrijednosti za svaki skup slika (R,G,B)
cifar10_mean = [0.4914, 0.4822, 0.4465]
cifar10_std = [0.2470, 0.2435, 0.2616]
cifar100_mean = [0.5071, 0.4867, 0.4408]
cifar100_std = [0.2675, 0.2565, 0.2761]
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

num_classes = {"cifar10": 10, "cifar100": 100, "imagenette": 10}
#transform- 6 train i 5 eval - (dataset, ImageNet/iz nule)
#augmentacija - train, val/test - priprema velicine i normalizacija
#predtrenirani modeli - velicina 224*224, ImageNet normalizacija
#Imagenette - razlicite velicine slika - crop na fiksnu

#dio isti za sve transforme
def transform_end(mean, std):
    return [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]

# ----- treniranje iz nule
# CIFAR, 32x32
cifar10_train = v2.Compose([v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]+transform_end(cifar10_mean,cifar10_std))
cifar10_val = v2.Compose(transform_end(cifar10_mean, cifar10_std))

cifar100_train = v2.Compose([v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]+transform_end(cifar100_mean,cifar100_std))
cifar100_val = v2.Compose(transform_end(cifar100_mean, cifar100_std))
# Imagenette, 128x128
imagenette_train = v2.Compose([v2.RandomResizedCrop(128), v2.RandomHorizontalFlip()]+transform_end(imagenet_mean, imagenet_std))
imagenette_val = v2.Compose([v2.Resize(146), v2.CenterCrop(128)]+transform_end(imagenet_mean, imagenet_std))

# ----- predtrenirani modeli
cifar_pre_train = v2.Compose([v2.Resize(224), v2.RandomCrop(224, padding=16),
                              v2.RandomHorizontalFlip()] + transform_end(imagenet_mean, imagenet_std))
cifar_pre_val  = v2.Compose([v2.Resize(224)] + transform_end(imagenet_mean, imagenet_std))

imagenette_pre_train = v2.Compose([v2.RandomResizedCrop(224),
                                   v2.RandomHorizontalFlip()] + transform_end(imagenet_mean, imagenet_std))
imagenette_pre_val  = v2.Compose([v2.Resize(256), v2.CenterCrop(224)] + transform_end(imagenet_mean, imagenet_std))


# (dataset, pretrained) -> (train transform, val transform)
TRANSFORMS = {
    ("cifar10",    False): (cifar10_train,        cifar10_val),
    ("cifar100",   False): (cifar100_train,       cifar100_val),
    ("imagenette", False): (imagenette_train,     imagenette_val),
    ("cifar10",    True):  (cifar_pre_train,      cifar_pre_val),
    ("cifar100",   True):  (cifar_pre_train,      cifar_pre_val),
    ("imagenette", True):  (imagenette_pre_train, imagenette_pre_val),
}

def get_transforms(dataset, pretrained=False, augment=True):
    # vrati (train_transform, eval_transform), augment=False -> train bez augmentacija
    train_tf, val_tf = TRANSFORMS[(dataset, pretrained)]
    return (train_tf if augment else val_tf), val_tf


#uvod i podjela datasetova
def get_dataset(dataset, data_dir, split, transform):
    # jedan torchvision Dataset, split je 'train' ili 'test'
    root = Path(data_dir)
    if dataset == "cifar10":
        return datasets.CIFAR10(root, train=(split == "train"), download=True, transform=transform)
    if dataset == "cifar100":
        return datasets.CIFAR100(root, train=(split == "train"), download=True, transform=transform)
    # Imagenette - download=True baca gresku ako mapa postoji
    already = (root / "imagenette2-160").exists()
    return datasets.Imagenette(root, split=("train" if split == "train" else "val"), size="160px", download=not already, transform=transform)

#podjela train skupa na train i val(10% traina - val_percent)
# n - len(train)
def split_val_train(n, val_percent = 0.1, seed = 42): # konst. seed da podjela bude konstantna
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(n*val_percent)
    return perm[n_val:], perm[:n_val] #vraca train_index, val_index

# glavna funkcija 
def get_dataloaders(dataset, batch_size = 128, pretrained = False, augment=True, val_percent = 0.1, seed = 42, data_dir = data_dir, num_workers = 2):
    # vraca train_loader, val_loader, test_loader, broj_klasa
    # pretrained - True ->224x224 i ImageNet normalizacija (fine-tuning, linear probe)
    # augmentacija - False -> train bez augmentacija
    dataset=dataset.lower()
    if dataset not in num_classes:
        raise ValueError(f"Nepoznat dataset, odaberi jedan od {list(num_classes)}")

    train_tf, val_tf = get_transforms(dataset, pretrained, augment)

    # dva objekta -> s augmentacijom(train) i bez (za val)
    train_aug = get_dataset(dataset, data_dir, "train", train_tf)
    train_plain = get_dataset(dataset, data_dir, "train", val_tf)
    test_set = get_dataset(dataset, data_dir, "test", val_tf)

    train_idx, val_idx = split_val_train(len(train_aug), val_percent, seed)
    train_set = Subset(train_aug, train_idx)
    val_set = Subset(train_plain, val_idx)

    pin = torch.cuda.is_available() # brze prebacivanje na GPU
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle = True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle = False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle = False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader, num_classes[dataset]

if __name__ == "__main__":
    for name in ["cifar10", "cifar100", "imagenette"]:
        for pre in [False, True]:
            tr, va, te, n = get_dataloaders(name, pretrained=pre, num_workers=0)
            images, labels = next(iter(tr))
            print(f"{name:10} pretrained={pre!s:5}  train={len(tr.dataset)} "
                  f"val={len(va.dataset)} test={len(te.dataset)} "
                  f"klase={n} batch={tuple(images.shape)}")