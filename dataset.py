import cv2, numpy as np, torch, albumentations as A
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


def lab_channels(img):
    """Lab (cv2, a partir do RGB uint8) escalado para ~[-1, 1]: L, a, b em 0..255 -> (v - 127,5) / 127,5."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return torch.from_numpy((lab - 127.5) / 127.5).permute(2, 0, 1)


class ISICDataset(Dataset):
    """lab=True: devolve 6 canais, RGB normalizado (ImageNet) + Lab calculado no uint8 já aumentado.
    clahe=True: A.CLAHE(clip_limit=2.0, p=0.3) nas augmentations de treino, antes da normalização."""
    def __init__(self, root, split, train, color_constancy=False, strong_color=False, lab=False, clahe=False,
                 strong_crop=False):
        d = np.load(f"{root}/{split}.npz")
        self.x, self.y = d["x"], d["y"]
        # resolução maior que 256 (data_<size>): avaliação sempre contra a máscara de 256 (y256)
        self.y_eval = d["y256"] if (not train and "y256" in d.files) else None
        if color_constancy:                    # aplicado uma vez, em treino E avaliação
            self.x = np.stack([shades_of_gray(im) for im in self.x])
        norm = [A.Normalize(), ToTensorV2()]   # média/desvio do ImageNet
        if train:
            aug = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                   # strong_crop: recorte/zoom mais forte, que tira parte da lesão do quadro em parte das amostras
                   A.Affine(scale=(0.6, 1.4) if strong_crop else (0.85, 1.15),
                            translate_percent=(-0.2, 0.2) if strong_crop else (-0.05, 0.05),
                            rotate=(-30, 30), p=0.5)]
            if strong_color:
                aug += [A.ColorJitter(0.3, 0.3, 0.3, 0.05, p=0.8), A.RandomGamma((80, 120), p=0.3)]
            else:
                aug += [A.ColorJitter(0.2, 0.2, 0.2, 0.02, p=0.5)]
            if clahe:
                aug += [A.CLAHE(clip_limit=2.0, p=0.3)]
        else:
            aug = []
        self.lab = lab
        if lab:                                # augmentation em uint8 -> Lab -> normalização (pipelines separados)
            self.aug, self.norm = (A.Compose(aug) if aug else None), A.Compose(norm)
        else:                                  # caminho original, inalterado
            self.tf = A.Compose(aug + norm)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        if self.lab:
            x, y = self.x[i], (self.y_eval if self.y_eval is not None else self.y)[i]
            if self.aug is not None:
                o = self.aug(image=x, mask=y); x, y = o["image"], o["mask"]
            img = torch.cat([self.norm(image=x)["image"], lab_channels(x)], 0)
            return img, torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0).float()
        if self.y_eval is not None:                # máscara em outra resolução: fora do albumentations
            return self.tf(image=self.x[i])["image"], torch.from_numpy(self.y_eval[i]).unsqueeze(0).float()
        o = self.tf(image=self.x[i], mask=self.y[i])
        return o["image"], o["mask"].unsqueeze(0).float()

def make_dataset(cfg, split, root=None):
    """Dataset de AVALIAÇÃO (sem augmentation) montado a partir do config.json de um run, para que
    scripts de análise usem a mesma entrada que o treino usou."""
    return ISICDataset(root or data_dir(cfg), split, False, cfg.get("color_constancy", False),
                       lab=cfg.get("lab_enc1", False))


def data_dir(cfg):
    """Pasta dos dados do run: <data> em 256, <data>_<size> nas outras resoluções."""
    d, s = cfg.get("data", "data"), cfg.get("img_size", 256)
    return d if s == 256 else f"{d}_{s}"


class ISICDatasetMLU(Dataset):
    """Protocolo do MambaLiteUNet (loader.py, isic_loader): entrada só /255 (sem média/desvio) e,
    no treino, p=0.5 rot90(k∈{0..3}) + flip num eixo aleatório; p=0.5 rotação de randint(20, 80)
    graus com vizinho mais próximo (order=0), sem reshape, borda preenchida com 0."""
    def __init__(self, root, split, train):
        d = np.load(f"{root}/{split}.npz")
        self.x, self.y, self.train = d["x"], d["y"], train

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import torch
        from scipy import ndimage
        x, y = self.x[i], self.y[i]
        if self.train:
            if np.random.random() > 0.5:
                k = np.random.randint(0, 4); x, y = np.rot90(x, k), np.rot90(y, k)
                ax = np.random.randint(0, 2); x, y = np.flip(x, ax), np.flip(y, ax)
            if np.random.random() > 0.5:
                ang = np.random.randint(20, 80)
                x = ndimage.rotate(x, ang, order=0, reshape=False)
                y = ndimage.rotate(y, ang, order=0, reshape=False)
        x = torch.from_numpy(np.ascontiguousarray(x).transpose(2, 0, 1).astype(np.float32) / 255.0)
        y = torch.from_numpy(np.ascontiguousarray(y)[None].astype(np.float32))
        return x, y
