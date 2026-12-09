import os
import math
import time
from collections import OrderedDict
from collections import abc as container_abcs

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import vit_b_32


# ======================== Global configuration ========================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Path configuration
folder_path = r"..."  # Absolute path to the folder containing original images
save_path_for_adversarial_samples = r"..."  # Absolute path to the adversarial output folder
weights_path = r"..."  # Absolute path to the matching model weights (.pth)

# Attack hyperparameters
NORM = "Linf"                    # Options: "Linf" or "L2"
EPS = 32 / 255                   # Maximum perturbation in [0, 1] pixel space (32 levels in uint8 RGB units)
STEP_SIZE = 1 / 255              # Perturbation step size per iteration (1/255)
USE_ADAPTIVE_STEP_SIZE = False   # False: fixed step size 1/255; True: halve the step size at APGD checkpoints
RANDOM_START = False             # False: start from the original image without random noise
EARLY_STOP = True                # True: lock each successful sample and stop its iterations after confirming success under uint8 quantization
MAX_STEPS = 100                  # Maximum number of attack iterations
SQUARE_QUERIES = 5000            # Maximum Square queries (used for samples not broken by the preceding three attacks)

VERSION = "standard"             # Options: "standard", "plus", "rand"
N_CLASSES = 1000                 # Number of ImageNet classes (APGDT / FAB use up to the nine highest-scoring alternative classes)
SEED = 0                         # Random seed
BATCH_SIZE = 8                   # Batch size (each image is independently locked at its first successful iteration)
VERBOSE = False                  # Print detailed iteration logs

# Apply Resize and ToTensor([0, 1]) only; NormalizedModel performs normalization in its forward pass
to_tensor_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================== Model wrapper with input normalization ========================
class NormalizedModel(nn.Module):
    """Apply ImageNet normalization in the model forward pass so AutoAttack operates in [0, 1] pixel space."""

    def __init__(self, model, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.model = model
        self.register_buffer("_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self._mean) / self._std)


# ======================== Attack base class ========================
def wrapper_method(func):
    def wrapper_func(self, *args, **kwargs):
        result = func(self, *args, **kwargs)
        for atk in self.__dict__.get("_attacks").values():
            getattr(atk, func.__name__)(*args, **kwargs)
        return result

    return wrapper_func


class Attack(object):
    def __init__(self, name, model):
        self.attack = name
        self._attacks = OrderedDict()

        self.set_model(model)
        try:
            self.device = next(model.parameters()).device
        except Exception:
            self.device = None
            print("Failed to set device automatically, please try set_device() manual.")

        self.attack_mode = "default"
        self.supported_mode = ["default"]
        self.targeted = False
        self._target_map_function = None

        self.normalization_used = None
        self._normalization_applied = None

        self._model_training = False
        self._batchnorm_training = False
        self._dropout_training = False

    def forward(self, inputs, labels=None, *args, **kwargs):
        raise NotImplementedError

    @wrapper_method
    def set_model(self, model):
        self.model = model
        self.model_name = model.__class__.__name__

    def get_logits(self, inputs, labels=None, *args, **kwargs):
        if self._normalization_applied is False:
            inputs = self.normalize(inputs)
        return self.model(inputs)

    @torch.no_grad()
    def _check_quantized_misclassified(self, x_cand, y_cand):
        """Check attack success after uint8 quantization to avoid saving borderline samples that revert to the original class."""
        x_q = torch.clamp(torch.round(x_cand * 255.0), 0.0, 255.0) / 255.0
        return self.get_logits(x_q).argmax(dim=1) != y_cand

    @wrapper_method
    def _set_normalization_applied(self, flag):
        self._normalization_applied = flag

    @wrapper_method
    def set_device(self, device):
        self.device = device

    @wrapper_method
    def set_normalization_used(self, mean, std):
        self.normalization_used = {}
        n_channels = len(mean)
        self.normalization_used["mean"] = torch.tensor(mean).reshape(1, n_channels, 1, 1)
        self.normalization_used["std"] = torch.tensor(std).reshape(1, n_channels, 1, 1)
        self._set_normalization_applied(True)

    def normalize(self, inputs):
        mean = self.normalization_used["mean"].to(inputs.device)
        std = self.normalization_used["std"].to(inputs.device)
        return (inputs - mean) / std

    def inverse_normalize(self, inputs):
        mean = self.normalization_used["mean"].to(inputs.device)
        std = self.normalization_used["std"].to(inputs.device)
        return inputs * std + mean

    @wrapper_method
    def _change_model_mode(self, given_training):
        if self._model_training:
            self.model.train()
            for _, m in self.model.named_modules():
                if not self._batchnorm_training and "BatchNorm" in m.__class__.__name__:
                    m.eval()
                if not self._dropout_training and "Dropout" in m.__class__.__name__:
                    m.eval()
        else:
            self.model.eval()

    @wrapper_method
    def _recover_model_mode(self, given_training):
        if given_training:
            self.model.train()

    def get_target_label(self, inputs, labels=None):
        if self._target_map_function is None:
            raise ValueError("target_map_function is not initialized by set_mode_targeted.")
        if self.attack_mode == "targeted(label)":
            return labels
        return self._target_map_function(inputs, labels)

    def __call__(self, inputs, labels=None, *args, **kwargs):
        given_training = self.model.training
        self._change_model_mode(given_training)

        if self._normalization_applied is True:
            inputs = self.inverse_normalize(inputs)
            self._set_normalization_applied(False)
            adv_inputs = self.forward(inputs, labels, *args, **kwargs)
            adv_inputs = self.normalize(adv_inputs)
            self._set_normalization_applied(True)
        else:
            adv_inputs = self.forward(inputs, labels, *args, **kwargs)

        self._recover_model_mode(given_training)
        return adv_inputs

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        attacks = self.__dict__.get("_attacks")

        def get_all_values(items, stack=None):
            if stack is None:
                stack = []
            if id(items) not in stack:
                stack.append(id(items))
                if isinstance(items, list):
                    for item in items:
                        yield from get_all_values(item, stack)
                elif isinstance(items, dict):
                    for item in list(items.keys()) + list(items.values()):
                        yield from get_all_values(item, stack)
                elif isinstance(items, Attack):
                    yield items

        if attacks is not None:
            for num, val in enumerate(get_all_values(value)):
                attacks[name + "." + str(num)] = val
                for subname, subvalue in val.__dict__.get("_attacks").items():
                    attacks[name + "." + subname] = subvalue


# ======================== MultiAttack ========================
class MultiAttack(Attack):
    def __init__(self, attacks, verbose=False):
        super().__init__("MultiAttack", attacks[0].model)
        self.attacks = attacks
        self.verbose = verbose
        self.supported_mode = ["default"]
        self.check_validity()

    def check_validity(self):
        if len(self.attacks) < 2:
            raise ValueError("More than two attacks should be given.")
        ids = [id(attack.model) for attack in self.attacks]
        if len(set(ids)) != 1:
            raise ValueError("At least one of attacks is referencing a different model.")

    def forward(self, images, labels):
        batch_size = images.shape[0]
        fails = torch.arange(batch_size, device=self.device)
        final_images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)

        for attack in self.attacks:
            adv_images = attack(images[fails], labels[fails])

            wrongs = self._check_quantized_misclassified(adv_images, labels[fails])
            corrects = ~wrongs

            if wrongs.any():
                final_images[fails[wrongs]] = adv_images[wrongs]

            fails = fails[corrects]
            if fails.numel() == 0:
                break

        return final_images


# ======================== APGD (zero perturbation initialization and early stopping on success) ========================
class APGD(Attack):
    def __init__(
        self,
        model,
        norm="Linf",
        eps=32 / 255,
        step_size=1 / 255,
        adaptive_step_size=False,
        random_start=False,
        early_stop=True,
        steps=100,
        n_restarts=1,
        seed=0,
        loss="ce",
        eot_iter=1,
        rho=0.75,
        verbose=False,
    ):
        super().__init__("APGD", model)
        self.eps = eps
        self.step_size = step_size
        self.adaptive_step_size = adaptive_step_size
        self.random_start = random_start
        self.early_stop = early_stop
        self.steps = steps
        self.norm = norm
        self.n_restarts = n_restarts
        self.seed = int(seed)
        self.loss = loss
        self.eot_iter = eot_iter
        self.thr_decr = rho
        self.verbose = verbose
        self.supported_mode = ["default"]

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        _, adv_images = self.perturb(images, labels, cheap=True)
        return adv_images

    def check_oscillation(self, x, j, k, y5, k3=0.75):
        t = np.zeros(x.shape[1])
        for counter5 in range(k):
            t += x[j - counter5] > x[j - counter5 - 1]
        return t <= k * k3 * np.ones(t.shape)

    def dlr_loss(self, x, y):
        x_sorted, ind_sorted = x.sort(dim=1)
        ind = (ind_sorted[:, -1] == y).float()
        u = torch.arange(x.shape[0], device=x.device)
        return -(
            x[u, y] - x_sorted[:, -2] * ind - x_sorted[:, -1] * (1.0 - ind)
        ) / (x_sorted[:, -1] - x_sorted[:, -3] + 1e-12)

    def attack_single_run(self, x_in, y_in):
        x = x_in.clone() if x_in.ndim == 4 else x_in.clone().unsqueeze(0)
        y = y_in.clone() if y_in.ndim == 1 else y_in.clone().unsqueeze(0)

        self.steps_2 = max(int(0.22 * self.steps), 1)
        self.steps_min = max(int(0.06 * self.steps), 1)
        self.size_decr = max(int(0.03 * self.steps), 1)

        # Zero perturbation initialization: start from the original image without random noise
        if self.random_start:
            if self.norm == "Linf":
                t = 2 * torch.rand(x.shape, device=self.device) - 1
                t_max = t.view(t.shape[0], -1).abs().max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
                x_adv = x.detach() + self.eps * t / (t_max + 1e-12)
            elif self.norm == "L2":
                t = torch.randn(x.shape, device=self.device)
                t_norm = (t ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                x_adv = x.detach() + self.eps * t / t_norm
            else:
                raise ValueError(f"Unsupported norm: {self.norm}")
            x_adv = x_adv.clamp(0.0, 1.0)
        else:
            x_adv = x.detach().clone()

        x_best = x_adv.clone()
        x_best_adv = x_adv.clone()
        loss_steps = torch.zeros([self.steps, x.shape[0]]) if self.adaptive_step_size else None

        if self.loss == "ce":
            criterion_indiv = nn.CrossEntropyLoss(reduction="none")
        elif self.loss == "dlr":
            criterion_indiv = self.dlr_loss
        else:
            raise ValueError("unknown loss")

        x_adv.requires_grad_(True)
        grad = torch.zeros_like(x)
        for _ in range(self.eot_iter):
            with torch.enable_grad():
                logits = self.get_logits(x_adv)
                loss_indiv = criterion_indiv(logits, y)
                loss = loss_indiv.sum()
            grad += torch.autograd.grad(loss, [x_adv])[0].detach()

        grad /= float(self.eot_iter)
        grad_best = grad.clone()

        acc = logits.detach().argmax(dim=1) == y
        loss_best = loss_indiv.detach().clone()

        if self.early_stop and (not acc.any()):
            return x_best, acc, loss_best, x_best_adv

        init_step = (2.0 * self.eps) if self.step_size is None else float(self.step_size)
        step_size = torch.full((x.shape[0], 1, 1, 1), init_step, device=self.device)
        x_adv_old = x_adv.clone()
        k = self.steps_2
        counter3 = 0

        loss_best_last_check = loss_best.clone()
        reduced_last_check = np.zeros(loss_best.shape, dtype=bool)

        for i in range(self.steps):
            with torch.no_grad():
                x_adv = x_adv.detach()
                grad2 = x_adv - x_adv_old
                x_adv_old = x_adv.clone()
                a = 0.75 if i > 0 else 1.0

                if self.norm == "Linf":
                    x_adv_1 = x_adv + step_size * torch.sign(grad)
                    x_adv_1 = torch.clamp(torch.min(torch.max(x_adv_1, x - self.eps), x + self.eps), 0.0, 1.0)
                    x_adv_1 = torch.clamp(
                        torch.min(
                            torch.max(x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a), x - self.eps),
                            x + self.eps,
                        ),
                        0.0,
                        1.0,
                    )
                elif self.norm == "L2":
                    grad_norm = (grad ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = x_adv + step_size * grad / grad_norm
                    diff = x_adv_1 - x
                    diff_norm = (diff ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = torch.clamp(x + diff / diff_norm * torch.clamp(diff_norm, max=self.eps), 0.0, 1.0)

                    x_adv_1 = x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a)
                    diff = x_adv_1 - x
                    diff_norm = (diff ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = torch.clamp(x + diff / diff_norm * torch.clamp(diff_norm, max=self.eps), 0.0, 1.0)

                x_adv = x_adv_1.clone()

            # Forward pass and early-stopping check (skip backpropagation once all samples are successful)
            x_adv.requires_grad_(True)
            grad = torch.zeros_like(x)
            early_stopped = False
            for eot_idx in range(self.eot_iter):
                with torch.enable_grad():
                    logits = self.get_logits(x_adv)
                    loss_indiv = criterion_indiv(logits, y)
                    loss = loss_indiv.sum()

                if self.early_stop and eot_idx == self.eot_iter - 1:
                    with torch.no_grad():
                        pred = logits.detach().argmax(dim=1) == y
                        cand_mask = acc & (~pred)
                        if cand_mask.any():
                            cand_idx = cand_mask.nonzero(as_tuple=False).view(-1)
                            q_fooled = self._check_quantized_misclassified(x_adv[cand_idx], y[cand_idx])
                            if q_fooled.any():
                                succ_idx = cand_idx[q_fooled]
                                x_best_adv[succ_idx] = x_adv[succ_idx].detach().clone()
                                acc[succ_idx] = False
                        if not acc.any():
                            early_stopped = True
                            break

                grad += torch.autograd.grad(loss, [x_adv])[0].detach()

            if early_stopped:
                if self.verbose:
                    print(f"APGD early stopped at iter {i + 1}/{self.steps}")
                break

            grad /= float(self.eot_iter)

            if not self.early_stop:
                pred = logits.detach().argmax(dim=1) == y
                acc = acc & pred
                miscl = ~pred
                if miscl.any():
                    x_best_adv[miscl] = x_adv[miscl].detach().clone()

            if self.verbose:
                print(f"APGD iter {i + 1}/{self.steps}: unfooled={acc.sum().item()}/{x.shape[0]}")

            with torch.no_grad():
                y1 = loss_indiv.detach()
                improved = y1 > loss_best
                if improved.any():
                    x_best[improved] = x_adv[improved].detach().clone()
                    grad_best[improved] = grad[improved].clone()
                    loss_best[improved] = y1[improved]

                if self.adaptive_step_size:
                    loss_steps[i] = y1.cpu()
                    counter3 += 1
                    if counter3 == k:
                        fl_oscillation = self.check_oscillation(
                            loss_steps.numpy(),
                            i,
                            k,
                            loss_best.cpu().numpy(),
                            k3=self.thr_decr,
                        )
                        fl_reduce_no_impr = (~reduced_last_check) & (
                            loss_best_last_check.cpu().numpy() >= loss_best.cpu().numpy()
                        )
                        fl_oscillation = fl_oscillation | fl_reduce_no_impr
                        reduced_last_check = fl_oscillation.copy()
                        loss_best_last_check = loss_best.clone()

                        if np.any(fl_oscillation):
                            osc_mask = torch.as_tensor(fl_oscillation, dtype=torch.bool, device=self.device)
                            step_size[osc_mask] /= 2.0
                            x_adv[osc_mask] = x_best[osc_mask].clone()
                            grad[osc_mask] = grad_best[osc_mask].clone()

                        counter3 = 0
                        k = max(k - self.size_decr, self.steps_min)

        return x_best, acc, loss_best, x_best_adv

    def perturb(self, x_in, y_in, best_loss=False, cheap=True):
        assert self.norm in ["Linf", "L2"]
        x = x_in.clone() if x_in.ndim == 4 else x_in.clone().unsqueeze(0)
        y = y_in.clone() if y_in.ndim == 1 else y_in.clone().unsqueeze(0)

        adv = x.clone()
        with torch.no_grad():
            acc = self.get_logits(x).argmax(dim=1) == y

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)

        for _ in range(self.n_restarts):
            ind_to_fool = acc.nonzero(as_tuple=False).view(-1)
            if ind_to_fool.numel() == 0:
                break
            _, acc_curr, _, adv_curr = self.attack_single_run(
                x[ind_to_fool].clone(), y[ind_to_fool].clone()
            )
            fooled = ~acc_curr
            if fooled.any():
                acc[ind_to_fool[fooled]] = False
                adv[ind_to_fool[fooled]] = adv_curr[fooled].clone()

        return acc, adv


# ======================== APGDT (zero perturbation initialization and early stopping on success) ========================
class APGDT(Attack):
    def __init__(
        self,
        model,
        norm="Linf",
        eps=32 / 255,
        step_size=1 / 255,
        adaptive_step_size=False,
        random_start=False,
        early_stop=True,
        steps=100,
        n_restarts=1,
        seed=0,
        eot_iter=1,
        rho=0.75,
        verbose=False,
        n_classes=1000,
    ):
        super().__init__("APGDT", model)
        self.eps = eps
        self.step_size = step_size
        self.adaptive_step_size = adaptive_step_size
        self.random_start = random_start
        self.early_stop = early_stop
        self.steps = steps
        self.norm = norm
        self.n_restarts = n_restarts
        self.seed = int(seed)
        self.eot_iter = eot_iter
        self.thr_decr = rho
        self.verbose = verbose
        self.target_class = None
        self.n_target_classes = min(n_classes - 1, 9)
        self.supported_mode = ["default"]

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        _, adv_images = self.perturb(images, labels, cheap=True)
        return adv_images

    def check_oscillation(self, x, j, k, y5, k3=0.5):
        t = np.zeros(x.shape[1])
        for counter5 in range(k):
            t += x[j - counter5] > x[j - counter5 - 1]
        return t <= k * k3 * np.ones(t.shape)

    def dlr_loss_targeted(self, x, y, y_target):
        x_sorted, _ = x.sort(dim=1)
        u = torch.arange(x.shape[0], device=x.device)
        return -(x[u, y] - x[u, y_target]) / (
            x_sorted[:, -1] - 0.5 * x_sorted[:, -3] - 0.5 * x_sorted[:, -4] + 1e-12
        )

    def attack_single_run(self, x_in, y_in):
        x = x_in.clone() if x_in.ndim == 4 else x_in.clone().unsqueeze(0)
        y = y_in.clone() if y_in.ndim == 1 else y_in.clone().unsqueeze(0)

        self.steps_2 = max(int(0.22 * self.steps), 1)
        self.steps_min = max(int(0.06 * self.steps), 1)
        self.size_decr = max(int(0.03 * self.steps), 1)

        # Zero perturbation initialization: start from the original image without random noise
        if self.random_start:
            if self.norm == "Linf":
                t = 2 * torch.rand(x.shape, device=self.device) - 1
                t_max = t.view(t.shape[0], -1).abs().max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
                x_adv = x.detach() + self.eps * t / (t_max + 1e-12)
            elif self.norm == "L2":
                t = torch.randn(x.shape, device=self.device)
                t_norm = (t ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                x_adv = x.detach() + self.eps * t / t_norm
            else:
                raise ValueError(f"Unsupported norm: {self.norm}")
            x_adv = x_adv.clamp(0.0, 1.0)
        else:
            x_adv = x.detach().clone()

        x_best = x_adv.clone()
        x_best_adv = x_adv.clone()
        loss_steps = torch.zeros([self.steps, x.shape[0]]) if self.adaptive_step_size else None

        with torch.no_grad():
            output = self.get_logits(x)
            y_target = output.sort(dim=1)[1][:, -self.target_class]

        x_adv.requires_grad_(True)
        grad = torch.zeros_like(x)
        for _ in range(self.eot_iter):
            with torch.enable_grad():
                logits = self.get_logits(x_adv)
                loss_indiv = self.dlr_loss_targeted(logits, y, y_target)
                loss = loss_indiv.sum()
            grad += torch.autograd.grad(loss, [x_adv])[0].detach()

        grad /= float(self.eot_iter)
        grad_best = grad.clone()

        acc = logits.detach().argmax(dim=1) == y
        loss_best = loss_indiv.detach().clone()

        if self.early_stop and (not acc.any()):
            return x_best, acc, loss_best, x_best_adv

        init_step = (2.0 * self.eps) if self.step_size is None else float(self.step_size)
        step_size = torch.full((x.shape[0], 1, 1, 1), init_step, device=self.device)
        x_adv_old = x_adv.clone()
        k = self.steps_2
        counter3 = 0

        loss_best_last_check = loss_best.clone()
        reduced_last_check = np.zeros(loss_best.shape, dtype=bool)

        for i in range(self.steps):
            with torch.no_grad():
                x_adv = x_adv.detach()
                grad2 = x_adv - x_adv_old
                x_adv_old = x_adv.clone()
                a = 0.75 if i > 0 else 1.0

                if self.norm == "Linf":
                    x_adv_1 = x_adv + step_size * torch.sign(grad)
                    x_adv_1 = torch.clamp(torch.min(torch.max(x_adv_1, x - self.eps), x + self.eps), 0.0, 1.0)
                    x_adv_1 = torch.clamp(
                        torch.min(
                            torch.max(x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a), x - self.eps),
                            x + self.eps,
                        ),
                        0.0,
                        1.0,
                    )
                elif self.norm == "L2":
                    grad_norm = (grad ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = x_adv + step_size * grad / grad_norm
                    diff = x_adv_1 - x
                    diff_norm = (diff ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = torch.clamp(x + diff / diff_norm * torch.clamp(diff_norm, max=self.eps), 0.0, 1.0)

                    x_adv_1 = x_adv + (x_adv_1 - x_adv) * a + grad2 * (1 - a)
                    diff = x_adv_1 - x
                    diff_norm = (diff ** 2).sum(dim=(1, 2, 3), keepdim=True).sqrt() + 1e-12
                    x_adv_1 = torch.clamp(x + diff / diff_norm * torch.clamp(diff_norm, max=self.eps), 0.0, 1.0)

                x_adv = x_adv_1.clone()

            # Forward pass and early-stopping check
            x_adv.requires_grad_(True)
            grad = torch.zeros_like(x)
            early_stopped = False
            for eot_idx in range(self.eot_iter):
                with torch.enable_grad():
                    logits = self.get_logits(x_adv)
                    loss_indiv = self.dlr_loss_targeted(logits, y, y_target)
                    loss = loss_indiv.sum()

                if self.early_stop and eot_idx == self.eot_iter - 1:
                    with torch.no_grad():
                        pred = logits.detach().argmax(dim=1) == y
                        cand_mask = acc & (~pred)
                        if cand_mask.any():
                            cand_idx = cand_mask.nonzero(as_tuple=False).view(-1)
                            q_fooled = self._check_quantized_misclassified(x_adv[cand_idx], y[cand_idx])
                            if q_fooled.any():
                                succ_idx = cand_idx[q_fooled]
                                x_best_adv[succ_idx] = x_adv[succ_idx].detach().clone()
                                acc[succ_idx] = False
                        if not acc.any():
                            early_stopped = True
                            break

                grad += torch.autograd.grad(loss, [x_adv])[0].detach()

            if early_stopped:
                break

            grad /= float(self.eot_iter)

            if not self.early_stop:
                pred = logits.detach().argmax(dim=1) == y
                acc = acc & pred
                miscl = ~pred
                if miscl.any():
                    x_best_adv[miscl] = x_adv[miscl].detach().clone()

            with torch.no_grad():
                y1 = loss_indiv.detach()
                improved = y1 > loss_best
                if improved.any():
                    x_best[improved] = x_adv[improved].detach().clone()
                    grad_best[improved] = grad[improved].clone()
                    loss_best[improved] = y1[improved]

                if self.adaptive_step_size:
                    loss_steps[i] = y1.cpu()
                    counter3 += 1
                    if counter3 == k:
                        fl_oscillation = self.check_oscillation(
                            loss_steps.numpy(),
                            i,
                            k,
                            loss_best.cpu().numpy(),
                            k3=self.thr_decr,
                        )
                        fl_reduce_no_impr = (~reduced_last_check) & (
                            loss_best_last_check.cpu().numpy() >= loss_best.cpu().numpy()
                        )
                        fl_oscillation = fl_oscillation | fl_reduce_no_impr
                        reduced_last_check = fl_oscillation.copy()
                        loss_best_last_check = loss_best.clone()

                        if np.any(fl_oscillation):
                            osc_mask = torch.as_tensor(fl_oscillation, dtype=torch.bool, device=self.device)
                            step_size[osc_mask] /= 2.0
                            x_adv[osc_mask] = x_best[osc_mask].clone()
                            grad[osc_mask] = grad_best[osc_mask].clone()

                        counter3 = 0
                        k = max(k - self.size_decr, self.steps_min)

        return x_best, acc, loss_best, x_best_adv

    def perturb(self, x_in, y_in, best_loss=False, cheap=True):
        assert self.norm in ["Linf", "L2"]
        x = x_in.clone() if x_in.ndim == 4 else x_in.clone().unsqueeze(0)
        y = y_in.clone() if y_in.ndim == 1 else y_in.clone().unsqueeze(0)

        adv = x.clone()
        with torch.no_grad():
            acc = self.get_logits(x).argmax(dim=1) == y

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)

        for target_class in range(2, self.n_target_classes + 2):
            self.target_class = target_class
            for _ in range(self.n_restarts):
                ind_to_fool = acc.nonzero(as_tuple=False).view(-1)
                if ind_to_fool.numel() == 0:
                    return acc, adv
                _, acc_curr, _, adv_curr = self.attack_single_run(
                    x[ind_to_fool].clone(), y[ind_to_fool].clone()
                )
                fooled = ~acc_curr
                if fooled.any():
                    acc[ind_to_fool[fooled]] = False
                    adv[ind_to_fool[fooled]] = adv_curr[fooled].clone()

        return acc, adv


# ======================== FAB (with early stopping) ========================
def zero_gradients(x):
    if isinstance(x, torch.Tensor):
        if x.grad is not None:
            x.grad.detach_()
            x.grad.zero_()
    elif isinstance(x, container_abcs.Iterable):
        for elem in x:
            zero_gradients(elem)


def projection_linf(points_to_project, w_hyperplane, b_hyperplane):
    dev = points_to_project.device
    t, w, b = points_to_project, w_hyperplane.clone(), b_hyperplane.clone()

    sign = 2 * ((w * t).sum(1) - b >= 0) - 1
    w.mul_(sign.unsqueeze(1))
    b.mul_(sign)

    a = (w < 0).float()
    d = (a - t) * (w != 0).float()

    p = a - t * (2 * a - 1)
    indp = torch.argsort(p, dim=1)

    b = b - (w * t).sum(1)
    b0 = (w * d).sum(1)

    indp2 = indp.flip((1,))
    ws = w.gather(1, indp2)
    bs2 = -ws * d.gather(1, indp2)

    s = torch.cumsum(ws.abs(), dim=1)
    sb = torch.cumsum(bs2, dim=1) + b0.unsqueeze(1)

    b2 = sb[:, -1] - s[:, -1] * p.gather(1, indp[:, 0:1]).squeeze(1)
    c_l = b - b2 > 0
    c2 = (b - b0 > 0) & (~c_l)
    lb = torch.zeros(c2.sum(), device=dev)
    ub = torch.full_like(lb, w.shape[1] - 1)
    nitermax = math.ceil(math.log2(w.shape[1]))

    indp_, sb_, s_, p_, b_ = indp[c2], sb[c2], s[c2], p[c2], b[c2]
    for _ in range(nitermax):
        counter4 = torch.floor((lb + ub) / 2)
        counter2 = counter4.long().unsqueeze(1)
        indcurr = indp_.gather(1, indp_.size(1) - 1 - counter2)
        b2 = (sb_.gather(1, counter2) - s_.gather(1, counter2) * p_.gather(1, indcurr)).squeeze(1)
        c = b_ - b2 > 0
        lb = torch.where(c, counter4, lb)
        ub = torch.where(c, ub, counter4)

    lb = lb.long()
    if c_l.any():
        lmbd_opt = torch.clamp_min((b[c_l] - sb[c_l, -1]) / (-s[c_l, -1]), min=0).unsqueeze(-1)
        d[c_l] = (2 * a[c_l] - 1) * lmbd_opt

    if c2.any():
        lmbd_opt = torch.clamp_min((b[c2] - sb[c2, lb]) / (-s[c2, lb]), min=0).unsqueeze(-1)
        d[c2] = torch.min(lmbd_opt, d[c2]) * a[c2] + torch.max(-lmbd_opt, d[c2]) * (1 - a[c2])

    return d * (w != 0).float()


def projection_l2(points_to_project, w_hyperplane, b_hyperplane):
    dev = points_to_project.device
    t, w, b = points_to_project, w_hyperplane.clone(), b_hyperplane

    c = (w * t).sum(1) - b
    ind2 = 2 * (c >= 0) - 1
    w.mul_(ind2.unsqueeze(1))
    c.mul_(ind2)

    r = torch.max(t / w, (t - 1) / w).clamp(min=-1e12, max=1e12)
    r.masked_fill_(w.abs() < 1e-8, 1e12)
    r[r == -1e12] *= -1
    rs, indr = torch.sort(r, dim=1)
    rs2 = F.pad(rs[:, 1:], (0, 1))
    rs.masked_fill_(rs == 1e12, 0)
    rs2.masked_fill_(rs2 == 1e12, 0)

    w3s = (w ** 2).gather(1, indr)
    w5 = w3s.sum(dim=1, keepdim=True)
    ws = w5 - torch.cumsum(w3s, dim=1)
    d = -(r * w)
    d.mul_((w.abs() > 1e-8).float())
    s = torch.cat((-w5 * rs[:, 0:1], torch.cumsum((-rs2 + rs) * ws, dim=1) - w5 * rs[:, 0:1]), 1)

    c4 = s[:, 0] + c < 0
    c3 = (d * w).sum(dim=1) + c > 0
    c2 = ~(c4 | c3)

    lb = torch.zeros(c2.sum(), device=dev)
    ub = torch.full_like(lb, w.shape[1] - 1)
    nitermax = math.ceil(math.log2(w.shape[1]))

    s_, c_ = s[c2], c[c2]
    for _ in range(nitermax):
        counter4 = torch.floor((lb + ub) / 2)
        counter2 = counter4.long().unsqueeze(1)
        c3 = s_.gather(1, counter2).squeeze(1) + c_ > 0
        lb = torch.where(c3, counter4, lb)
        ub = torch.where(c3, ub, counter4)

    lb = lb.long()
    if c4.any():
        alpha = c[c4] / w5[c4].squeeze(-1)
        d[c4] = -alpha.unsqueeze(-1) * w[c4]

    if c2.any():
        alpha = (s[c2, lb] + c[c2]) / ws[c2, lb] + rs[c2, lb]
        alpha[ws[c2, lb] == 0] = 0
        c5 = (alpha.unsqueeze(-1) > r[c2]).float()
        d[c2] = d[c2] * c5 - alpha.unsqueeze(-1) * w[c2] * (1 - c5)

    return d * (w.abs() > 1e-8).float()


def projection_l1(points_to_project, w_hyperplane, b_hyperplane):
    dev = points_to_project.device
    t, w, b = points_to_project, w_hyperplane.clone(), b_hyperplane

    c = (w * t).sum(1) - b
    ind2 = 2 * (c >= 0) - 1
    w.mul_(ind2.unsqueeze(1))
    c.mul_(ind2)

    r = (1 / w).abs().clamp_max(1e12)
    indr = torch.argsort(r, dim=1)
    indr_rev = torch.argsort(indr)

    c6 = (w < 0).float()
    d = (-t + c6) * (w != 0).float()
    ds = torch.min(-w * t, w * (1 - t)).gather(1, indr)
    ds2 = torch.cat((c.unsqueeze(-1), ds), 1)
    s = torch.cumsum(ds2, dim=1)

    c2 = s[:, -1] < 0
    lb = torch.zeros(c2.sum(), device=dev)
    ub = torch.full_like(lb, s.shape[1])
    nitermax = math.ceil(math.log2(w.shape[1]))

    s_ = s[c2]
    for _ in range(nitermax):
        counter4 = torch.floor((lb + ub) / 2)
        counter2 = counter4.long().unsqueeze(1)
        c3 = s_.gather(1, counter2).squeeze(1) > 0
        lb = torch.where(c3, counter4, lb)
        ub = torch.where(c3, ub, counter4)

    lb2 = lb.long()
    if c2.any():
        indr = indr[c2].gather(1, lb2.unsqueeze(1)).squeeze(1)
        u = torch.arange(0, w.shape[0], device=dev).unsqueeze(1)
        u2 = torch.arange(0, w.shape[1], device=dev, dtype=torch.float).unsqueeze(0)
        alpha = -s[c2, lb2] / w[c2, indr]
        c5 = u2 < lb.unsqueeze(-1)
        u3 = c5[u[: c5.shape[0]], indr_rev[c2]]
        d[c2] = d[c2] * u3.float()
        d[c2, indr] = alpha

    return d * (w.abs() > 1e-8).float()


class FAB(Attack):
    def __init__(
        self,
        model,
        norm="Linf",
        eps=32 / 255,
        steps=100,
        n_restarts=1,
        alpha_max=0.1,
        eta=1.05,
        beta=0.9,
        early_stop=True,
        verbose=False,
        seed=0,
        multi_targeted=False,
        n_classes=1000,
    ):
        super().__init__("FAB", model)
        self.norm = norm
        self.n_restarts = n_restarts
        default_eps = {"Linf": 0.3, "L2": 1.0, "L1": 5.0}
        self.eps = eps if eps is not None else default_eps[norm]
        self.alpha_max = alpha_max
        self.eta = eta
        self.beta = beta
        self.steps = steps
        self.early_stop = early_stop
        self.verbose = verbose
        self.seed = int(seed)
        self.target_class = None
        self.multi_targeted = multi_targeted
        self.n_target_classes = min(n_classes - 1, 9)
        self.supported_mode = ["default", "targeted"]

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        return self.perturb(images, labels)

    def _get_predicted_label(self, x):
        with torch.no_grad():
            return self.get_logits(x).argmax(dim=1)

    def get_diff_logits_grads_batch(self, imgs, la):
        im = imgs.clone().requires_grad_(True)
        with torch.enable_grad():
            y = self.get_logits(im)

        g2 = torch.zeros([y.shape[-1], *imgs.size()], device=self.device)
        grad_mask = torch.zeros_like(y)
        for counter in range(y.shape[-1]):
            zero_gradients(im)
            grad_mask[:, counter] = 1.0
            y.backward(grad_mask, retain_graph=True)
            grad_mask[:, counter] = 0.0
            g2[counter] = im.grad.data

        g2 = torch.transpose(g2, 0, 1).detach()
        y2 = y.detach()
        u = torch.arange(imgs.shape[0], device=self.device)
        df = y2 - y2[u, la].unsqueeze(1)
        dg = g2 - g2[u, la].unsqueeze(1)
        df[u, la] = 1e10
        return df, dg

    def get_diff_logits_grads_batch_targeted(self, imgs, la, la_target):
        u = torch.arange(imgs.shape[0], device=self.device)
        im = imgs.clone().requires_grad_(True)
        with torch.enable_grad():
            y = self.get_logits(im)
            diffy = -(y[u, la] - y[u, la_target])
            sumdiffy = diffy.sum()

        zero_gradients(im)
        sumdiffy.backward()
        return diffy.detach().unsqueeze(1), im.grad.data.unsqueeze(1)

    def _run_fab_core(self, x, y, targeted=False, use_rand_start=False):
        self.orig_dim = list(x.shape[1:])
        self.ndims = len(self.orig_dim)

        x = x.detach().clone().float().to(self.device)
        y_pred = self._get_predicted_label(x)
        y = y_pred.clone() if y is None else y.detach().clone().long().to(self.device)

        pred_mask = y_pred == y
        if not pred_mask.any():
            return x
        pred = pred_mask.nonzero(as_tuple=False).view(-1)

        if targeted:
            with torch.no_grad():
                output = self.get_logits(x)
            la_target = output.sort(dim=-1)[1][:, -self.target_class] if self.multi_targeted else self.target_class
            la_target2 = la_target[pred].detach().clone()

        im2 = x[pred].detach().clone()
        la2 = y[pred].detach().clone()
        bs = im2.shape[0]
        u1 = torch.arange(bs, device=self.device)

        adv = im2.clone()
        adv_c = x.clone()
        res2 = torch.full((bs,), 1e10, device=self.device)
        x1 = im2.clone()
        x0 = im2.clone().reshape(bs, -1)

        if use_rand_start:
            radius = torch.min(res2, torch.full_like(res2, self.eps)).reshape(-1, *([1] * self.ndims))
            if self.norm == "Linf":
                t = 2 * torch.rand_like(x1) - 1
                denom = t.reshape(bs, -1).abs().max(dim=1, keepdim=True)[0].reshape(-1, *([1] * self.ndims)) + 1e-12
                x1 = im2 + radius * t / denom * 0.5
            elif self.norm == "L2":
                t = torch.randn_like(x1)
                denom = (t ** 2).reshape(bs, -1).sum(dim=-1).sqrt().reshape(bs, *([1] * self.ndims)) + 1e-12
                x1 = im2 + radius * t / denom * 0.5
            elif self.norm == "L1":
                t = torch.randn_like(x1)
                denom = t.abs().reshape(bs, -1).sum(dim=-1).reshape(bs, *([1] * self.ndims)) + 1e-12
                x1 = im2 + radius * t / denom * 0.5
            x1 = x1.clamp(0.0, 1.0)

        for _ in range(self.steps):
            with torch.no_grad():
                if targeted:
                    df, dg = self.get_diff_logits_grads_batch_targeted(x1, la2, la_target2)
                else:
                    df, dg = self.get_diff_logits_grads_batch(x1, la2)

                if self.norm == "Linf":
                    dist1 = df.abs() / (1e-12 + dg.abs().view(bs, dg.shape[1], -1).sum(dim=-1))
                elif self.norm == "L2":
                    dist1 = df.abs() / (1e-12 + (dg ** 2).view(bs, dg.shape[1], -1).sum(dim=-1).sqrt())
                elif self.norm == "L1":
                    dist1 = df.abs() / (1e-12 + dg.abs().reshape(bs, dg.shape[1], -1).max(dim=2)[0])
                else:
                    raise ValueError("norm not supported")

                ind = dist1.min(dim=1)[1]
                dg2 = dg[u1, ind]
                b = -df[u1, ind] + (dg2 * x1).view(bs, -1).sum(dim=-1)
                w = dg2.reshape(bs, -1)

                pts = torch.cat((x1.reshape(bs, -1), x0), dim=0)
                ww = torch.cat((w, w), dim=0)
                bb = torch.cat((b, b), dim=0)

                if self.norm == "Linf":
                    d3 = projection_linf(pts, ww, bb)
                    a0 = d3.abs().max(dim=1, keepdim=True)[0].view(-1, *([1] * self.ndims))
                elif self.norm == "L2":
                    d3 = projection_l2(pts, ww, bb)
                    a0 = (d3 ** 2).sum(dim=1, keepdim=True).sqrt().view(-1, *([1] * self.ndims))
                elif self.norm == "L1":
                    d3 = projection_l1(pts, ww, bb)
                    a0 = d3.abs().sum(dim=1, keepdim=True).view(-1, *([1] * self.ndims))

                d1 = d3[:bs].reshape(x1.shape)
                d2 = d3[-bs:].reshape(x1.shape)
                a0 = torch.clamp(a0, min=1e-8)
                a1, a2 = a0[:bs], a0[-bs:]
                alpha = torch.clamp(a1 / (a1 + a2), min=0.0, max=self.alpha_max)
                x1 = ((x1 + self.eta * d1) * (1 - alpha) + (im2 + d2 * self.eta) * alpha).clamp(0.0, 1.0)

                is_adv = self._get_predicted_label(x1) != la2
                if is_adv.any():
                    ind_adv = is_adv.nonzero(as_tuple=False).view(-1)
                    q_fooled = self._check_quantized_misclassified(x1[ind_adv], la2[ind_adv])
                    valid_adv = ind_adv[q_fooled]
                    if valid_adv.numel() > 0:
                        diff = x1[valid_adv] - im2[valid_adv]
                        if self.norm == "Linf":
                            t = diff.reshape(valid_adv.shape[0], -1).abs().max(dim=1)[0]
                        elif self.norm == "L2":
                            t = (diff ** 2).reshape(valid_adv.shape[0], -1).sum(dim=-1).sqrt()
                        elif self.norm == "L1":
                            t = diff.abs().reshape(valid_adv.shape[0], -1).sum(dim=-1)

                        better = t < res2[valid_adv]
                        if better.any():
                            upd = valid_adv[better]
                            adv[upd] = x1[upd].clone()
                            res2[upd] = t[better]
                    x1[ind_adv] = im2[ind_adv] + (x1[ind_adv] - im2[ind_adv]) * self.beta

                    if self.early_stop and (res2 <= self.eps).all():
                        break

        ind_succ = (res2 < 1e10).nonzero(as_tuple=False).view(-1)
        if ind_succ.numel() > 0:
            adv_c[pred[ind_succ]] = adv[ind_succ].clone()
        return adv_c

    def perturb(self, x, y):
        adv = x.clone()
        with torch.no_grad():
            acc = self.get_logits(x).argmax(dim=1) == y
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.seed)

            def inner_perturb(targeted):
                for counter in range(self.n_restarts):
                    ind_to_fool = acc.nonzero(as_tuple=False).view(-1)
                    if ind_to_fool.numel() == 0:
                        break
                    x_to_fool = x[ind_to_fool].clone()
                    y_to_fool = y[ind_to_fool].clone()

                    adv_curr = self._run_fab_core(
                        x_to_fool, y_to_fool, targeted=targeted, use_rand_start=(counter > 0)
                    )

                    q_fooled = self._check_quantized_misclassified(adv_curr, y_to_fool)
                    if self.norm == "Linf":
                        res = (x_to_fool - adv_curr).abs().view(x_to_fool.shape[0], -1).max(dim=1)[0]
                    elif self.norm == "L2":
                        res = ((x_to_fool - adv_curr) ** 2).view(x_to_fool.shape[0], -1).sum(dim=-1).sqrt()
                    else:
                        res = (x_to_fool - adv_curr).abs().view(x_to_fool.shape[0], -1).sum(dim=-1)

                    fooled = q_fooled & (res <= self.eps)
                    if fooled.any():
                        acc[ind_to_fool[fooled]] = False
                        adv[ind_to_fool[fooled]] = adv_curr[fooled].clone()

            if self.multi_targeted:
                for target_class in range(2, self.n_target_classes + 2):
                    if not acc.any():
                        break
                    self.target_class = target_class
                    inner_perturb(targeted=True)
            elif self.targeted:
                self.target_class = self.get_target_label(x, y)
                inner_perturb(targeted=True)
            else:
                inner_perturb(targeted=False)

        return adv


# ======================== Square (zero perturbation initialization and early stopping on success) ========================
class Square(Attack):
    def __init__(
        self,
        model,
        norm="Linf",
        eps=32 / 255,
        n_queries=5000,
        n_restarts=1,
        p_init=0.8,
        loss="margin",
        resc_schedule=True,
        random_start=False,
        seed=0,
        verbose=False,
    ):
        super().__init__("Square", model)
        self.norm = norm
        self.n_queries = n_queries
        self.eps = eps
        self.p_init = p_init
        self.n_restarts = n_restarts
        self.random_start = random_start
        self.seed = int(seed)
        self.verbose = verbose
        self.loss = loss
        self.rescale_schedule = resc_schedule
        self.supported_mode = ["default", "targeted"]

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        return self.perturb(images, labels)

    def margin_and_loss(self, x, y):
        logits = self.get_logits(x)
        xent = F.cross_entropy(logits, y, reduction="none")
        u = torch.arange(x.shape[0], device=x.device)
        y_corr = logits[u, y].clone()
        logits_masked = logits.clone()
        logits_masked[u, y] = -float("inf")
        y_others = logits_masked.max(dim=-1)[0]

        if not self.targeted:
            return (y_corr - y_others, -xent) if self.loss == "ce" else (y_corr - y_others, y_corr - y_others)
        return (y_others - y_corr, xent) if self.loss == "ce" else (y_others - y_corr, y_others - y_corr)

    def random_choice(self, shape):
        return torch.sign(2 * torch.rand(shape, device=self.device) - 1)

    def normalize_delta(self, x):
        if self.norm == "Linf":
            t = x.abs().view(x.shape[0], -1).max(dim=1)[0]
        else:
            t = (x ** 2).view(x.shape[0], -1).sum(dim=-1).sqrt()
        return x / (t.view(-1, *([1] * self.ndims)) + 1e-12)

    def lp_norm(self, x):
        t = (x ** 2).view(x.shape[0], -1).sum(dim=-1).sqrt()
        return t.view(-1, *([1] * self.ndims))

    def eta_rectangles(self, x, y):
        delta = torch.zeros((x, y), device=self.device)
        x_c, y_c = x // 2 + 1, y // 2 + 1
        c0, c1 = x_c - 1, y_c - 1
        for counter in range(max(x_c, y_c)):
            delta[
                max(c0, 0) : min(c0 + 2 * counter + 1, x),
                max(c1, 0) : min(c1 + 2 * counter + 1, y),
            ] += 1.0 / ((counter + 1) ** 2)
            c0 -= 1
            c1 -= 1
        delta /= (delta ** 2).sum().sqrt()
        return delta

    def eta(self, s):
        delta = torch.zeros((s, s), device=self.device)
        delta[: s // 2] = self.eta_rectangles(s // 2, s)
        delta[s // 2 :] = -self.eta_rectangles(s - s // 2, s)
        delta /= (delta ** 2).sum().sqrt()
        if torch.rand(1).item() > 0.5:
            delta = delta.transpose(0, 1)
        return delta

    def p_selection(self, it):
        if self.rescale_schedule:
            it = int(it / self.n_queries * 10000)
        if 10 < it <= 50:
            return self.p_init / 2
        elif 50 < it <= 200:
            return self.p_init / 4
        elif 200 < it <= 500:
            return self.p_init / 8
        elif 500 < it <= 1000:
            return self.p_init / 16
        elif 1000 < it <= 2000:
            return self.p_init / 32
        elif 2000 < it <= 4000:
            return self.p_init / 64
        elif 4000 < it <= 6000:
            return self.p_init / 128
        elif 6000 < it <= 8000:
            return self.p_init / 256
        elif it > 8000:
            return self.p_init / 512
        return self.p_init

    def attack_single_run(self, x, y):
        with torch.no_grad():
            c, h, w = x.shape[1:]
            n_features = c * h * w
            n_ex_total = x.shape[0]

            if self.norm == "Linf":
                if self.random_start:
                    x_best = torch.clamp(x + self.eps * self.random_choice([n_ex_total, c, 1, w]), 0.0, 1.0)
                else:
                    x_best = x.clone()
                margin_min, loss_min = self.margin_and_loss(x_best, y)
                n_queries = torch.ones(n_ex_total, device=self.device)

                for i_iter in range(self.n_queries):
                    idx_to_fool = (margin_min > 0.0).nonzero(as_tuple=False).view(-1)
                    if idx_to_fool.numel() == 0:
                        break

                    x_curr = x[idx_to_fool]
                    x_best_curr = x_best[idx_to_fool]
                    y_curr = y[idx_to_fool]
                    margin_min_curr = margin_min[idx_to_fool]
                    loss_min_curr = loss_min[idx_to_fool]

                    p = self.p_selection(i_iter)
                    s = max(int(round(math.sqrt(p * n_features / c))), 1)
                    vh = int(torch.randint(0, max(h - s, 1), (1,)).item())
                    vw = int(torch.randint(0, max(w - s, 1), (1,)).item())

                    x_new = x_best_curr.clone()
                    x_new[:, :, vh : vh + s, vw : vw + s] += 2.0 * self.eps * self.random_choice([1, c, 1, 1])
                    x_new = torch.clamp(torch.min(torch.max(x_new, x_curr - self.eps), x_curr + self.eps), 0.0, 1.0)

                    margin, loss = self.margin_and_loss(x_new, y_curr)
                    idx_improved = loss < loss_min_curr
                    loss_min[idx_to_fool] = torch.where(idx_improved, loss, loss_min_curr)

                    idx_improved = idx_improved | (margin <= 0.0)
                    margin_min[idx_to_fool] = torch.where(idx_improved, margin, margin_min_curr)
                    x_best[idx_to_fool] = torch.where(idx_improved.view(-1, 1, 1, 1), x_new, x_best_curr)
                    n_queries[idx_to_fool] += 1.0

                    if (margin_min <= 0.0).all():
                        break

            elif self.norm == "L2":
                if self.random_start:
                    delta_init = torch.zeros_like(x)
                    s = h // 5
                    sp_init = (h - s * 5) // 2
                    for r in range(h // s):
                        vh = sp_init + r * s
                        for col in range(w // s):
                            vw = sp_init + col * s
                            delta_init[:, :, vh : vh + s, vw : vw + s] += self.eta(s).view(1, 1, s, s) * self.random_choice(
                                [n_ex_total, c, 1, 1]
                            )
                    x_best = torch.clamp(x + self.normalize_delta(delta_init) * self.eps, 0.0, 1.0)
                else:
                    x_best = x.clone()

                margin_min, loss_min = self.margin_and_loss(x_best, y)
                n_queries = torch.ones(n_ex_total, device=self.device)

                for i_iter in range(self.n_queries):
                    idx_to_fool = (margin_min > 0.0).nonzero(as_tuple=False).view(-1)
                    if idx_to_fool.numel() == 0:
                        break

                    x_curr = x[idx_to_fool]
                    x_best_curr = x_best[idx_to_fool]
                    y_curr = y[idx_to_fool]
                    margin_min_curr = margin_min[idx_to_fool]
                    loss_min_curr = loss_min[idx_to_fool]

                    delta_curr = x_best_curr - x_curr
                    p = self.p_selection(i_iter)
                    s = max(int(round(math.sqrt(p * n_features / c))), 3)
                    if s % 2 == 0:
                        s += 1
                    s = min(s, h - 1, w - 1)

                    vh = int(torch.randint(0, max(h - s, 1), (1,)).item())
                    vw = int(torch.randint(0, max(w - s, 1), (1,)).item())
                    vh2 = int(torch.randint(0, max(h - s, 1), (1,)).item())
                    vw2 = int(torch.randint(0, max(w - s, 1), (1,)).item())

                    mask_image = torch.zeros_like(x_curr)
                    mask_image[:, :, vh : vh + s, vw : vw + s] = 1.0
                    mask_image[:, :, vh2 : vh2 + s, vw2 : vw2 + s] = 1.0

                    norms_window_1 = (delta_curr[:, :, vh : vh + s, vw : vw + s] ** 2).sum(dim=(-2, -1), keepdim=True).sqrt()
                    norms_image = self.lp_norm(delta_curr)
                    norms_windows = self.lp_norm(delta_curr * mask_image)

                    new_deltas = self.eta(s).view(1, 1, s, s) * self.random_choice([x_curr.shape[0], c, 1, 1])
                    old_deltas = delta_curr[:, :, vh : vh + s, vw : vw + s] / (1e-12 + norms_window_1)
                    new_deltas = new_deltas + old_deltas
                    new_deltas = (
                        new_deltas
                        / (1e-12 + (new_deltas ** 2).sum(dim=(-2, -1), keepdim=True).sqrt())
                        * (
                            torch.clamp(self.eps ** 2 - norms_image ** 2, min=0.0) / c + norms_windows ** 2
                        ).sqrt()
                    )
                    delta_curr[:, :, vh2 : vh2 + s, vw2 : vw2 + s] = 0.0
                    delta_curr[:, :, vh : vh + s, vw : vw + s] = new_deltas

                    x_new = torch.clamp(x_curr + self.normalize_delta(delta_curr) * self.eps, 0.0, 1.0)

                    margin, loss = self.margin_and_loss(x_new, y_curr)
                    idx_improved = loss < loss_min_curr
                    loss_min[idx_to_fool] = torch.where(idx_improved, loss, loss_min_curr)

                    idx_improved = idx_improved | (margin <= 0.0)
                    margin_min[idx_to_fool] = torch.where(idx_improved, margin, margin_min_curr)
                    x_best[idx_to_fool] = torch.where(idx_improved.view(-1, 1, 1, 1), x_new, x_best_curr)
                    n_queries[idx_to_fool] += 1.0

                    if (margin_min <= 0.0).all():
                        break

        return n_queries, x_best

    def perturb(self, x, y=None):
        assert self.norm in ["Linf", "L2"]
        assert self.loss in ["ce", "margin"]
        self.orig_dim = list(x.shape[1:])
        self.ndims = len(self.orig_dim)

        adv = x.clone()
        with torch.no_grad():
            if y is None:
                y = self.get_logits(x).argmax(dim=1) if not self.targeted else self.get_target_label(x, None)
            else:
                y = y.detach().clone().long().to(self.device) if not self.targeted else self.get_target_label(x, y)

            pred = self.get_logits(x).argmax(dim=1)
            acc = (pred == y) if not self.targeted else (pred != y)

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)

        for _ in range(self.n_restarts):
            ind_to_fool = acc.nonzero(as_tuple=False).view(-1)
            if ind_to_fool.numel() == 0:
                break
            x_to_fool = x[ind_to_fool].clone()
            y_to_fool = y[ind_to_fool].clone()

            _, adv_curr = self.attack_single_run(x_to_fool, y_to_fool)

            with torch.no_grad():
                pred_curr = self.get_logits(adv_curr).argmax(dim=1)
                acc_curr = (pred_curr == y_to_fool) if not self.targeted else (pred_curr != y_to_fool)

            fooled = ~acc_curr
            if fooled.any():
                acc[ind_to_fool[fooled]] = False
                adv[ind_to_fool[fooled]] = adv_curr[fooled].clone()

        return adv


# ======================== AutoAttack ========================
class AutoAttack(Attack):
    def __init__(
        self,
        model,
        norm="Linf",
        eps=32 / 255,
        step_size=1 / 255,
        adaptive_step_size=False,
        random_start=False,
        early_stop=True,
        version="standard",
        n_classes=1000,
        seed=0,
        verbose=False,
        apgd_steps=100,
        apgdt_steps=100,
        fab_steps=100,
        square_queries=5000,
    ):
        super().__init__("AutoAttack", model)
        self.norm = norm
        self.eps = eps
        self.step_size = step_size
        self.adaptive_step_size = adaptive_step_size
        self.random_start = random_start
        self.early_stop = early_stop
        self.version = version
        self.n_classes = n_classes
        self.seed = seed
        self.verbose = verbose
        self.supported_mode = ["default"]

        if version == "standard":
            self._autoattack = MultiAttack([
                APGD(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgd_steps, seed=self.get_seed(), verbose=verbose, loss="ce", n_restarts=1,
                ),
                APGDT(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgdt_steps, seed=self.get_seed(), verbose=verbose, n_classes=n_classes, n_restarts=1,
                ),
                FAB(
                    model, eps=eps, norm=norm, steps=fab_steps, early_stop=early_stop,
                    seed=self.get_seed(), verbose=verbose, multi_targeted=True, n_classes=n_classes, n_restarts=1,
                ),
                Square(
                    model, eps=eps, norm=norm, n_queries=square_queries, random_start=random_start,
                    seed=self.get_seed(), verbose=verbose, n_restarts=1,
                ),
            ])
        elif version == "plus":
            self._autoattack = MultiAttack([
                APGD(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgd_steps, seed=self.get_seed(), verbose=verbose, loss="ce", n_restarts=5,
                ),
                APGD(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgd_steps, seed=self.get_seed(), verbose=verbose, loss="dlr", n_restarts=5,
                ),
                FAB(
                    model, eps=eps, norm=norm, steps=fab_steps, early_stop=early_stop,
                    seed=self.get_seed(), verbose=verbose, n_classes=n_classes, n_restarts=5,
                ),
                Square(
                    model, eps=eps, norm=norm, n_queries=square_queries, random_start=random_start,
                    seed=self.get_seed(), verbose=verbose, n_restarts=1,
                ),
                APGDT(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgdt_steps, seed=self.get_seed(), verbose=verbose, n_classes=n_classes, n_restarts=1,
                ),
                FAB(
                    model, eps=eps, norm=norm, steps=fab_steps, early_stop=early_stop,
                    seed=self.get_seed(), verbose=verbose, multi_targeted=True, n_classes=n_classes, n_restarts=1,
                ),
            ])
        elif version == "rand":
            self._autoattack = MultiAttack([
                APGD(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgd_steps, seed=self.get_seed(), verbose=verbose, loss="ce", eot_iter=20, n_restarts=1,
                ),
                APGD(
                    model, eps=eps, step_size=step_size, adaptive_step_size=adaptive_step_size,
                    random_start=random_start, early_stop=early_stop,
                    norm=norm, steps=apgd_steps, seed=self.get_seed(), verbose=verbose, loss="dlr", eot_iter=20, n_restarts=1,
                ),
            ])
        else:
            raise ValueError("Not valid version. ['standard', 'plus', 'rand']")

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        return self._autoattack(images, labels)

    def get_seed(self):
        return int(time.time()) if self.seed is None else int(self.seed)


# ======================== Main execution ========================
def sort_func(file_name):
    return int("".join(filter(str.isdigit, file_name)))


if __name__ == "__main__":
    assert os.path.exists(weights_path), f"file: '{weights_path}' does not exist."
    os.makedirs(save_path_for_adversarial_samples, exist_ok=True)

    # 1. Load the model once, freeze weight gradients and wrap the normalization layer
    base_model = vit_b_32(num_classes=N_CLASSES)
    state_dict = torch.load(weights_path, map_location="cpu")
    base_model.load_state_dict(state_dict)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    model = NormalizedModel(base_model).to(device).eval()

    # 2. Initialize untargeted AutoAttack using the hyperparameters configured above
    attack = AutoAttack(
        model,
        norm=NORM,
        eps=EPS,
        step_size=STEP_SIZE,
        adaptive_step_size=USE_ADAPTIVE_STEP_SIZE,
        random_start=RANDOM_START,
        early_stop=EARLY_STOP,
        version=VERSION,
        n_classes=N_CLASSES,
        seed=SEED,
        verbose=VERBOSE,
        apgd_steps=MAX_STEPS,
        apgdt_steps=MAX_STEPS,
        fab_steps=MAX_STEPS,
        square_queries=SQUARE_QUERIES,
    )

    file_list = sorted(os.listdir(folder_path), key=sort_func)
    total_images = len(file_list)
    success_count = 0

    attack_start_time = time.time()

    # 3. Process attacks in batches
    for start_idx in range(0, total_images, BATCH_SIZE):
        batch_files = file_list[start_idx : start_idx + BATCH_SIZE]
        batch_tensors = []

        for file_name in batch_files:
            image_path = os.path.join(folder_path, file_name)
            with Image.open(image_path) as img:
                batch_tensors.append(to_tensor_transform(img.convert("RGB")))

        img_batch = torch.stack(batch_tensors, dim=0).to(device)

        with torch.no_grad():
            pred_labels = model(img_batch).argmax(dim=1)

        adv_batch = attack(img_batch, pred_labels)

        # Quantize to uint8 [0, 255] and evaluate success on the quantized pixels (default maximum change: 32 levels)
        adv_uint8 = torch.clamp(torch.round(adv_batch * 255.0), 0, 255).to(torch.uint8)
        adv_quant_float = adv_uint8.float() / 255.0

        with torch.no_grad():
            adv_preds = model(adv_quant_float).argmax(dim=1)

        adv_np_batch = adv_uint8.permute(0, 2, 3, 1).cpu().numpy()

        for i, file_name in enumerate(batch_files):
            orig_p = pred_labels[i].item()
            adv_p = adv_preds[i].item()
            if adv_p != orig_p:
                success_count += 1
            print(f"[{start_idx + i + 1}/{total_images}] {file_name} | Original prediction: {orig_p} -> Adversarial prediction: {adv_p}")

            save_path = os.path.join(save_path_for_adversarial_samples, str(file_name))
            Image.fromarray(adv_np_batch[i]).save(save_path)

    total_time = time.time() - attack_start_time
    print(f"Processed {total_images} images | Attack success after uint8 quantization: {success_count}/{total_images} ({success_count / max(total_images, 1):.2%})")
    print(f"Total time: {total_time:.2f} s | Average per image: {total_time / max(total_images, 1):.3f} s")
