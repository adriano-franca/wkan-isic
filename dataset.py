import numpy as np, albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def shades_of_gray(img, p=6):
    """Constância de cor Shades of Gray (Finlayson & Trezzi, 2004), comum no ISIC: estima a cor
    da iluminação pela norma-p de cada canal e a remove. Reduz a variação de cor/brilho entre
    dermatoscópios, que é justamente o que confunde a rede nas lesões de baixo contraste."""
    x = img.astype(np.float32)
    illum = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1.0 / p)
    illum = illum / (np.linalg.norm(illum) + 1e-6) * np.sqrt(3)
    return np.clip(x / (illum + 1e-6), 0, 255).astype(np.uint8)


class ISICDataset(Dataset):
    def __init__(self, root, split, train, color_constancy=False, strong_color=False):
        d = np.load(f"{root}/{split}.npz")
        self.x, self.y = d["x"], d["y"]
        if color_constancy:                    # aplicado uma vez, em treino E avaliação
            self.x = np.stack([shades_of_gray(im) for im in self.x])
        norm = [A.Normalize(), ToTensorV2()]   # média/desvio do ImageNet
        if train:
            aug = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                   A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05),
                            rotate=(-30, 30), p=0.5)]
            if strong_color:
                aug += [A.ColorJitter(0.3, 0.3, 0.3, 0.05, p=0.8), A.RandomGamma((80, 120), p=0.3)]
            else:
                aug += [A.ColorJitter(0.2, 0.2, 0.2, 0.02, p=0.5)]
            self.tf = A.Compose(aug + norm)
        else:
            self.tf = A.Compose(norm)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        o = self.tf(image=self.x[i], mask=self.y[i])
        return o["image"], o["mask"].unsqueeze(0).float()