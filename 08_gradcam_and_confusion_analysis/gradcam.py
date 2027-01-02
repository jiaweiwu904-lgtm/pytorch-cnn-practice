import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()

        # Global average pooling over spatial dims gives channel importance weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        conf = float(probs[0, class_idx].item()) * 100.0
        return cam, class_idx, conf

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def overlay_heatmap(img_rgb, cam, alpha=0.45):
    cmap = matplotlib.colormaps["jet"]
    heatmap = cmap(cam)[..., :3]
    blended = (1.0 - alpha) * img_rgb + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)
