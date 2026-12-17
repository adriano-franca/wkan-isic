import time, torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from model import WKANUNet

torch.backends.cudnn.benchmark = True
x = torch.randn(16, 3, 256, 256, device="cuda")
y = (torch.rand(16, 1, 256, 256, device="cuda") > 0.5).float()

def make(w, k):
    m = WKANUNet(use_wavelet=w, use_kan=k).cuda()
    opt = torch.optim.AdamW(m.parameters())
    def step():
        loss = F.binary_cross_entropy_with_logits(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return step

for name, (w, k) in {"unet": (False, False), "kanunet": (False, True),
                     "wunet": (True, False), "wkanunet": (True, True)}.items():
    step = make(w, k)
    for _ in range(5): step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(20): step()
    torch.cuda.synchronize()
    print(f"{name:9s} {(time.time()-t)/20*1000:.0f} ms/it")

step = make(True, True)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(3): step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))