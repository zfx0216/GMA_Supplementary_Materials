from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision import transforms
from torchvision.models import alexnet


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


class NormalizedModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pixels: Tensor) -> Tensor:
        return self.model((pixels - self.mean) / self.std)


class SigmaZeroAttacker:
    def __init__(
        self,
        model: nn.Module,
        k: int,
        iters: int = 1000,
        lr: float = 1.0,
        sigma: float = 1e-3,
        threshold: float = 0.3,
        threshold_rate: float = 0.01,
    ) -> None:
        self.model = model
        self.k = k
        self.iters = iters
        self.lr = lr
        self.sigma = sigma
        self.threshold = threshold
        self.threshold_rate = threshold_rate

    def attack(self, img_tensor: Tensor, label: int) -> Tensor:
        labels = torch.tensor([label], device=img_tensor.device)
        delta = torch.zeros_like(img_tensor, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.iters, eta_min=self.lr / 10
        )
        best_delta = torch.zeros_like(img_tensor)
        best_l0 = labels.new_full((1,), img_tensor.numel())
        threshold = img_tensor.new_tensor(self.threshold)

        for _ in range(self.iters):
            logits = self.model(img_tensor + delta)
            logit_mask = torch.zeros_like(logits).scatter_(1, labels[:, None], float("inf"))
            label_logits = logits.gather(1, labels[:, None]).squeeze(1)
            other_logits = (logits - logit_mask).amax(dim=1)
            margin = (label_logits - other_logits).clamp_min(0)
            is_not_adv = logits.argmax(dim=1).eq(labels)

            flat_delta = delta.flatten(1)
            smooth_l0 = (flat_delta.square() / (flat_delta.square() + self.sigma)).sum(dim=1)
            smooth_l0 = smooth_l0 / flat_delta.shape[1]
            loss = (is_not_adv + margin + smooth_l0).mean()

            with torch.no_grad():
                current_l0 = delta.flatten(1).ne(0).sum(dim=1)
                improved = ~is_not_adv & (current_l0 < best_l0)
                best_l0 = torch.where(improved, current_l0, best_l0)
                best_delta = torch.where(improved.view(1, 1, 1, 1), delta, best_delta)

            gradient, = torch.autograd.grad(loss, delta)
            grad_norm = gradient.flatten(1).norm(p=torch.inf, dim=1).clamp_min(1e-12)
            delta.grad = gradient / grad_norm.view(1, 1, 1, 1)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                delta.copy_((delta + img_tensor).clamp_(0, 1) - img_tensor)
                threshold_step = self.threshold_rate * scheduler.get_last_lr()[0]
                direction = torch.where(is_not_adv, -1, 1).squeeze(0)
                threshold.add_(direction * threshold_step).clamp_(0, 1)
                delta.masked_fill_(delta.abs() < threshold, 0)

            if best_l0.item() <= self.k:
                break

        return img_tensor + best_delta


actual_images_folder = Path(r"...")  # Absolute path to the folder containing original PNG images
output_directory = Path(r"...")  # Absolute path to the adversarial output folder
weight_path = Path(r"...")  # Absolute path to the matching model weights (.pth)
k = 100


def main() -> None:
    model = alexnet(num_classes=1000)
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model = NormalizedModel(model).to(device).eval().requires_grad_(False)

    image_files = sorted(path for path in actual_images_folder.iterdir()
                         if path.is_file() and path.suffix.lower() == ".png")
    if not image_files:
        raise ValueError(f"No PNG images found in directory: {actual_images_folder}")

    output_directory.mkdir(parents=True, exist_ok=True)
    attacker = SigmaZeroAttacker(model, k=k)
    float_successes = 0
    png_successes = 0

    for img_path in image_files:
        print(f"Processing: {img_path.name} | k={k}", flush=True)
        with Image.open(img_path) as image:
            raw_image = image.convert("RGB").resize((224, 224))
        raw_np_orig = np.asarray(raw_image)
        input_tensor = data_transform(raw_image).unsqueeze(0).to(device)

        with torch.no_grad():
            orig_label = model(input_tensor).argmax(dim=1).item()

        adv_tensor = attacker.attack(input_tensor, orig_label)

        with torch.no_grad():
            float_l0 = adv_tensor.ne(input_tensor).sum().item()
            float_pred = model(adv_tensor).argmax(dim=1).item()
            float_success = float_pred != orig_label and float_l0 <= k

            adv_np = (adv_tensor.squeeze(0).permute(1, 2, 0) * 255).round()
            adv_np = adv_np.to(dtype=torch.uint8, device="cpu").numpy()
            adv_image = Image.fromarray(adv_np)
            png_tensor = data_transform(adv_image).unsqueeze(0).to(device)
            png_pred = model(png_tensor).argmax(dim=1).item()

        png_l0 = np.count_nonzero(adv_np != raw_np_orig)
        png_success = png_pred != orig_label and png_l0 <= k
        float_successes += int(float_success)
        png_successes += int(png_success)
        adv_image.save(output_directory / img_path.name)

        float_status = "success" if float_success else "failure"
        png_status = "success" if png_success else "failure"
        print(f"Float: {float_status} (L0={float_l0}) | PNG: {png_status} (L0={png_l0})", flush=True)

    total = len(image_files)
    print(f"k={k} | Float ASR: {float_successes}/{total} ({float_successes / total:.2%})"
          f" | PNG ASR: {png_successes}/{total} ({png_successes / total:.2%})", flush=True)


if __name__ == "__main__":
    main()
