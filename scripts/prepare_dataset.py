import torch 
import torch.nn as nn 

class Double_conv (nn.Module):
    def __init(self,in_c,out_c):
        super().__init()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)
)
    def forward (self,x):
        return self.block(x)


class Unet (nn.Module) :
    def __init__ (self,in_c=3,out_c=1,base=32):
        super.__init__()
        self.enc1 = Double_conv(in_c, base)
        self.enc2 = Double_conv(base, base * 2)
        self.enc3 = Double_conv(base * 2, base * 4)
        self.pool= nn.MaxPool2d(2)

        self.bottleneck = Double_conv(base * 4, base * 8)

        # --- Decoder (expanding path) ---
        # ConvTranspose2d is the "upsampling" convolution: it doubles the spatial
        # size back up (the mirror image of pool). After each upsample, we
        # torch.cat (concatenate) it with the matching encoder output saved 12
        # earlier -- this is the "skip connection" that hands back the fine
        # spatial detail (e.g. thin lane-line edges) that pooling discarded.
        self.up3= nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = Double_conv(base * 8, base * 4) # base*8 in = upsampled + self.up2= nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = Double_conv(base * 4, base * 2)
        self.up1= nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = Double_conv(base * 2, base)
        # Final 1x1 conv collapses features down to 1 channel: a per-pixel
        # "how likely is this a lane pixel" score.
        self.out = nn.Conv2d(base, out_c, 1)
