import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from torchvision import models
import torch.nn as nn
import torch
class PairedDataset(Dataset):
    def __init__(self, dir_A, dir_B, img_size=512): # 512px olarak güncellendi
        self.dir_A = dir_A
        self.dir_B = dir_B

        # Sadece ortak dosyaları al (Eşleşme hatasını önlemek için)
        files_A = set(os.listdir(dir_A))
        files_B = set(os.listdir(dir_B))
        self.image_names = sorted(list(files_A & files_B))

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)), # Küçültme yok, detay koruma var
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]

        path_A = os.path.join(self.dir_A, img_name)
        path_B = os.path.join(self.dir_B, img_name)

        img_A = Image.open(path_A).convert('RGB')
        img_B = Image.open(path_B).convert('RGB')

        return self.transform(img_A), self.transform(img_B)

# HÜCRE 4: Gelişmiş Modeller (Pix2Pix U-Net & PatchGAN)

# --- U-Net Building Block ---
class UnetSkipConnectionBlock(nn.Module):
    def __init__(self, outer_nc, inner_nc, input_nc=None, submodule=None, outer_most=False, innermost=False, norm_layer=nn.BatchNorm2d, use_dropout=False):
        super(UnetSkipConnectionBlock, self).__init__()
        self.outer_most = outer_most
        if input_nc is None: input_nc = outer_nc

        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=False)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outer_most:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=False)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outer_most: return self.model(x)
        else: return torch.cat([x, self.model(x)], 1) # Skip Connection

# --- U-Net Generator ---
class UNetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, num_downs=8, ngf=64):
        super(UNetGenerator, self).__init__()
        # En içten en dışa doğru blokları oluşturuyoruz
        unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=nn.BatchNorm2d, innermost=True)
        for i in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(ngf * 8, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=nn.BatchNorm2d, use_dropout=True)
        unet_block = UnetSkipConnectionBlock(ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=nn.BatchNorm2d)
        unet_block = UnetSkipConnectionBlock(ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=nn.BatchNorm2d)
        unet_block = UnetSkipConnectionBlock(ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=nn.BatchNorm2d)
        self.model = UnetSkipConnectionBlock(output_nc, ngf, input_nc=input_nc, submodule=unet_block, outer_most=True, norm_layer=nn.BatchNorm2d)

    def forward(self, input):
        return self.model(input)

# --- Discriminator (Spectral Normalization ile) ---
class Discriminator(nn.Module):
    def __init__(self, input_nc=6, ndf=64): # input_nc=6 çünkü (Real_A + Fake_B) birleşiyor
        super(Discriminator, self).__init__()
        # Spectral Norm eğitimi stabilize eder
        self.model = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(input_nc, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, True),

            nn.utils.spectral_norm(nn.Conv2d(ndf, ndf * 2, 4, 2, 1)),
            nn.InstanceNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, True),

            nn.utils.spectral_norm(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1)),
            nn.InstanceNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, True),

            nn.utils.spectral_norm(nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1)),
            nn.InstanceNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf * 8, 1, 4, 1, 1) # Çıkış: 1 kanal (Gerçek/Sahte haritası)
        )

    def forward(self, x):
        return self.model(x)

# HÜCRE 5: Loss Fonksiyonları (Perceptual Loss Dahil)

class VGG19PerceptualLoss(nn.Module):
    def __init__(self):
        super(VGG19PerceptualLoss, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.slice_indices = [2, 7, 12, 21, 30]
        self.slices = nn.ModuleList()
        current_idx = 0
        for i in self.slice_indices:
            self.slices.append(nn.Sequential(*list(vgg.children())[current_idx:i+1]))
            current_idx = i + 1

        # Parametreleri dondur (Eğitilmeyecek)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x, y):
        # Normalizasyon [-1, 1] -> [0, 1] arası VGG için
        x = (x + 1) / 2
        y = (y + 1) / 2
        loss = 0.0
        for block in self.slices:
            x = block(x)
            y = block(y)
            loss += nn.L1Loss()(x, y)
        return loss

# Loss Tanımları

# Loss Tanımları (Commented out for inference-only usage)
# criterion_GAN = nn.MSELoss()
# criterion_L1 = nn.L1Loss()
# criterion_VGG = VGG19PerceptualLoss() # Removed .to(device) to avoid import error