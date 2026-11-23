import numpy as np, albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

class ISICDataset(Dataset):
    def __init__(self, root, split, train):
        d = np.load(f"{root}/{split}.npz")
        self.x, self.y = d["x"], d["y"]
        norm = [A.Normalize(), ToTensorV2()]   # média/desvio do ImageNet
        if train:
            aug = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
                   A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05),
                            rotate=(-30, 30), p=0.5),
                   A.ColorJitter(0.2, 0.2, 0.2, 0.02, p=0.5)]
            self.tf = A.Compose(aug + norm)
        else:
            self.tf = A.Compose(norm)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        o = self.tf(image=self.x[i], mask=self.y[i])
        return o["image"], o["mask"].unsqueeze(0).float()