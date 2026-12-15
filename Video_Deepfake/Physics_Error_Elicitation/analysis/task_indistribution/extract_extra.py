"""I3D features for FVD (used by task_comparison/wisa_floor.py, task_wisa/fvd.py, task_pilot/fvd_pilot.py).

Trimmed for release to the I3D extractor only, unchanged: Kinetics-400 I3D features as FVD computes them, from the
StyleGAN-V torchscript (`i3d_torchscript.pt`): shorter side to 224, centre crop 224x224, [0,1] -> [-1,1], called with
rescale=False, resize=False, return_features=True.
"""
import os

I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"
I3D_PATH = os.path.expanduser("~/.cache/torch/hub/checkpoints/i3d_torchscript.pt")


def fetch_i3d():
    if not os.path.exists(I3D_PATH):
        import torch
        os.makedirs(os.path.dirname(I3D_PATH), exist_ok=True)
        torch.hub.download_url_to_file(I3D_URL, I3D_PATH, progress=False)
    return I3D_PATH


class I3D:
    def __init__(self, device):
        import torch
        self.torch = torch
        self.m = torch.jit.load(fetch_i3d(), map_location=device).eval()
        self.device = device

    def __call__(self, frames):
        """frames float32 [T,H,W,3] in 0-255 -> [400]."""
        torch = self.torch
        import torch.nn.functional as F
        v = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2) / 255.0  # T,C,H,W
        h, w = v.shape[-2:]
        s = 224 / min(h, w)
        v = F.interpolate(v, size=(int(round(h * s)), int(round(w * s))), mode="bilinear",
                          align_corners=False)
        h, w = v.shape[-2:]
        top, left = (h - 224) // 2, (w - 224) // 2
        v = v[..., top:top + 224, left:left + 224]
        v = (v - 0.5) * 2
        v = v.permute(1, 0, 2, 3).unsqueeze(0).contiguous()  # 1,C,T,H,W
        with torch.no_grad():
            f = self.m(v, rescale=False, resize=False, return_features=True)
        return f[0].float().cpu().numpy()
