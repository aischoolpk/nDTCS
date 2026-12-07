import torch
import torch.nn as nn
from torchvision.ops import DeformConv2d

class DTCSA(nn.Module):
    def __init__(self, c1, c2 = None):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.c1 = c1
        self.c2 = c2
        # ---------- DCN #1 ----------
        self.offset1 = nn.Conv2d(c1,18,kernel_size=3,padding=1)
        self.dcn1 = DeformConv2d(c1,2,kernel_size=3,padding=1)
        # ---------- DCN #2 ----------
        self.offset2 = nn.Conv2d(2,18,kernel_size=3,padding=1)
        self.dcn2 = DeformConv2d(2,1,kernel_size=3,padding=1)
        self.relu = nn.ReLU(inplace=True)
        # local averaging operation
        k=7
        self.avg_conv = nn.Conv2d(1,1,kernel_size=k,padding=3,bias=False)
        nn.init.constant_(self.avg_conv.weight,1.0 / (k * k))
        self.avg_conv.weight.requires_grad = False
        self.attn = nn.Sigmoid()

    def forward(self, x):
        # -------------------
        # Thermal map T
        # -------------------
        off1 = self.offset1(x)
        t = self.dcn1(x, off1)
        t = self.relu(t)
        off2 = self.offset2(t)
        t = self.dcn2(t, off2)

        # -------------------
        # Local map M
        # -------------------
        m = self.avg_conv(t)
        # -------------------
        # Contrast map
        # -------------------
        c = torch.abs(t - m)
        # -------------------
        # Attention map
        # -------------------
        a = self.attn(c)
        # -------------------
        # Output
        # -------------------
        y = x * a + x
        return y