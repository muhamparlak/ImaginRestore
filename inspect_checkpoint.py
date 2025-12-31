import torch
from model import UNetGenerator

device = torch.device('cpu')
model = UNetGenerator(input_nc=3, output_nc=3, num_downs=8, ngf=64)

checkpoint = torch.load("v10_v2_1_ep25.pth", map_location=device)
if 'G_state' in checkpoint:
    state_dict = checkpoint['G_state']
else:
    state_dict = checkpoint

print("Checkpoint keys (sample):", list(state_dict.keys())[:5])
print("Model keys (sample):", list(model.state_dict().keys())[:5])

# check for mismatch
model_keys = set(model.state_dict().keys())
ckpt_keys = set(state_dict.keys())

print("Keys in ckpt but not in model:", list(ckpt_keys - model_keys)[:5])
print("Keys in model but not in ckpt:", list(model_keys - ckpt_keys)[:5])
