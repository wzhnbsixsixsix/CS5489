"""Local forensic segmenter, operating on the unresized decoded image grid."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(a, b, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, stride, k//2, bias=False),
                         nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.body(x), inplace=True)


def residual_filters():
    # Zero-sum spatial filters on luminance, green and opponent colours.
    colour = torch.tensor([[.25, .5, .25], [1., -1., 0], [0., -1., 1.], [0., 1., 0.]])
    kernel = torch.tensor([[[0.,0,0], [1,-2,1], [0,0,0]],
                           [[0.,1,0], [0,-2,0], [0,1,0]],
                           [[1.,-2,1], [-2,4,-2], [1,-2,1]],
                           [[1.,0,-1], [0,0,0], [-1,0,1]]])
    return (colour[:,None,:,None,None]*kernel[None,:,None]).reshape(16,3,3,3)


class NativeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filters", residual_filters())
        self.shallow = nn.Sequential(conv(16, 32, 2), conv(32, 32))
        self.mid = nn.Sequential(conv(32, 48, 2), Res(48))
        self.deep = nn.Sequential(conv(48, 80, 2), Res(80), Res(80))
        self.context = nn.Sequential(conv(80, 112, 2), Res(112), Res(112))
        self.up8 = conv(192, 64)
        self.up4 = conv(112, 48)
        self.up2 = conv(80, 32)
        self.out = nn.Sequential(conv(32, 32), nn.Conv2d(32, 4, 1), nn.PixelShuffle(2))

    @staticmethod
    def join(a, b):
        return torch.cat((F.interpolate(a, scale_factor=2, mode="nearest"), b), dim=1)

    def forward(self, rgb):
        # Feed raw RGB values in [0,255]. Small integer residuals must survive.
        x = F.conv2d(rgb, self.filters, padding=1).clamp(-8, 8) * .25
        a = self.shallow(x)
        b = self.mid(a)
        c = self.deep(b)
        d = self.context(c)
        x = self.up8(self.join(d, c))
        x = self.up4(self.join(x, b))
        return self.out(self.up2(self.join(x, a)))


def objective(logits, y):
    z = logits.float()
    p = z.sigmoid()
    axes = (1, 2, 3)
    area = y.sum(axes)
    dice = (2*(p*y).sum(axes)+1)/(p.sum(axes)+area+1)
    return F.binary_cross_entropy_with_logits(z, y) + .6*((1-dice)*(area>0)).mean()

