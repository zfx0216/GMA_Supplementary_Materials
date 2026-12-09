from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision import transforms
from torchvision.models import alexnet


resize = transforms.Resize((224, 224))
to_tensor = transforms.ToTensor()


class NormalizedModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pixels: Tensor) -> Tensor:
        return self.model((pixels - self.mean) / self.std)


def sort_func(path: Path) -> tuple[int | float, str]:
    digits = "".join(filter(str.isdecimal, path.stem))
    return int(digits) if digits else float("inf"), path.name


def sigma_zero_targeted(
    model: nn.Module,
    inputs: Tensor,
    target: Tensor,
    steps: int = 1000,
    lr: float = 1.0,
    sigma: float = 1e-3,
    threshold: float = 0.3,
    epsilon_budget: int | None = None,
    grad_norm: float = torch.inf,
    t: float = 0.01,
) -> Tensor:
    delta = torch.zeros_like(inputs, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr / 10)
    best_delta = torch.zeros_like(inputs)
    best_l0 = target.new_full((inputs.shape[0],), inputs[0].numel())
    query_mask = torch.ones_like(target, dtype=torch.bool)
    thresholds = torch.full_like(inputs, threshold)

    for _ in range(steps):
        active_delta = delta[query_mask].detach().requires_grad_(True)
        active_target = target[query_mask]
        logits = model(inputs[query_mask] + active_delta)

        target_columns = active_target.unsqueeze(1)
        target_logits = logits.gather(1, target_columns).squeeze(1)
        logit_mask = torch.zeros_like(logits).scatter_(1, target_columns, float("inf"))
        other_logits = (logits - logit_mask).amax(dim=1)
        margin = (other_logits - target_logits).clamp_min(0)
        is_adv = logits.argmax(dim=1).eq(active_target)

        flat_delta = active_delta.flatten(1)
        smooth_l0 = (flat_delta.square() / (flat_delta.square() + sigma)).sum(dim=1)
        smooth_l0 = smooth_l0 / flat_delta.shape[1]
        loss = (~is_adv + margin + smooth_l0).mean()

        with torch.no_grad():
            current_l0 = flat_delta.ne(0).sum(dim=1)
            improved = is_adv & (current_l0 < best_l0[query_mask])
            best_l0[query_mask] = torch.where(improved, current_l0, best_l0[query_mask])
            best_delta[query_mask] = torch.where(
                improved[:, None, None, None], active_delta, best_delta[query_mask]
            )

        (active_gradient,) = torch.autograd.grad(loss, active_delta)
        delta.grad = torch.zeros_like(delta)
        delta.grad[query_mask] = active_gradient
        norm = delta.grad.flatten(1).norm(p=grad_norm, dim=1).clamp_min(1e-12)
        delta.grad.div_(norm[:, None, None, None])
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            delta.copy_((delta + inputs).clamp_(0, 1) - inputs)
            active_thresholds = thresholds[query_mask]
            threshold_step = t * scheduler.get_last_lr()[0]
            active_thresholds[is_adv] += threshold_step
            active_thresholds[~is_adv] -= threshold_step
            thresholds[query_mask] = active_thresholds.clamp_(0, 1)
            delta.masked_fill_(delta.abs() < thresholds, 0)

            if epsilon_budget is not None:
                query_mask[best_l0 <= epsilon_budget] = False
                if not query_mask.any():
                    break

    return inputs + best_delta


weight_path = Path(r"...")  # Absolute path to the matching model weights (.pth)
image_dir = Path(r"...")  # Absolute path to the folder containing original PNG images
output_dir = Path(r"...")  # Absolute path to the adversarial output folder
k = 100


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = alexnet(weights=None)
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model = NormalizedModel(model).to(device).eval().requires_grad_(False)

    image_files = sorted(
        (path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"),
        key=sort_func,
    )
    if not image_files:
        raise ValueError(f"No PNG images found in directory: {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    float_successes = 0
    png_successes = 0

    for path in image_files:
        with Image.open(path) as image:
            original = resize(image.convert("RGB"))
        inputs = to_tensor(original).unsqueeze(0).to(device)

        with torch.no_grad():
            clean_logits = model(inputs)
            target_label = clean_logits.topk(500, dim=1).indices[:, -1]
            target_class = target_label.item()

        print(f"Processing: {path.name} | k={k} | Target class={target_class}", flush=True)
        adv = sigma_zero_targeted(model, inputs, target_label, epsilon_budget=k)

        with torch.no_grad():
            float_l0 = adv.ne(inputs).sum().item()
            float_pred = model(adv).argmax(dim=1).item()
            float_success = float_pred == target_class and float_l0 <= k

            adv_pixels = (adv[0].permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()
            png_image = Image.fromarray(adv_pixels)
            png_tensor = to_tensor(png_image).unsqueeze(0).to(device)
            png_pred = model(png_tensor).argmax(dim=1).item()

        png_l0 = np.count_nonzero(adv_pixels != np.asarray(original))
        png_success = png_pred == target_class and png_l0 <= k
        float_successes += int(float_success)
        png_successes += int(png_success)
        png_image.save(output_dir / path.name)

        float_status = "success" if float_success else "failure"
        png_status = "success" if png_success else "failure"
        print(f"Float: {float_status} (prediction={float_pred}, L0={float_l0}) | "
              f"PNG: {png_status} (prediction={png_pred}, L0={png_l0})", flush=True)

    total = len(image_files)
    print(f"k={k} | Float ASR: {float_successes}/{total} ({float_successes / total:.2%}) | "
          f"PNG ASR: {png_successes}/{total} ({png_successes / total:.2%})", flush=True)


if __name__ == "__main__":
    main()
