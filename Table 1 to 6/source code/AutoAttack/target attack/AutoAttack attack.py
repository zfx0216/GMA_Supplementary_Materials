import os
import math
import time
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import models


# ======================== Global configuration ========================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Path configuration (keep model constructors and weight paths consistent when changing architectures)
folder_path = r"..."  # Absolute path to the folder containing original images
save_path_for_adversarial_samples = r"..."  # Absolute path to the adversarial output folder
weight_path = r"..."  # Absolute path to the matching model weights (.pth)

# Attack hyperparameters
NORM = "Linf"                    # Options: "Linf", "L2", "L1"
EPS = 32 / 255                   # Maximum perturbation in [0, 1] pixel space (32 levels in uint8 RGB units)
STEP_SIZE = 1 / 255              # Perturbation step size per iteration (1/255)
USE_ADAPTIVE_STEP_SIZE = False   # False: fixed step size 1/255; True: halve the step size at APGD checkpoints
RANDOM_START = False             # False: start from the original image without random noise
EARLY_STOP = True                # True: lock each target hit and stop its iterations after confirming the target under uint8 quantization
LOSS = "ce-targeted"             # Options: "ce-targeted" (default for rank-500 targets) or "dlr-targeted"
MAX_STEPS = 200                  # Maximum number of attack iterations
N_RESTARTS = 1                   # Number of restarts (default: one with zero perturbation initialization)
TARGET_RANK = 500                # Target class rank (500 means the 500th highest-scoring class, at index 499)
SEED = 0                         # Random seed (None uses the current timestamp)
BATCH_SIZE = 8                   # Batch size (each image is independently locked at its first target hit)
VERBOSE = False                  # Print detailed iteration logs

# Apply Resize and ToTensor([0, 1]) only; NormalizedModel performs normalization in its forward pass
to_tensor_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================== Model wrapper with input normalization ========================
class NormalizedModel(nn.Module):
    """Apply ImageNet normalization in the model forward pass so targeted APGD operates in [0, 1] pixel space."""

    def __init__(self, model, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.model = model
        self.register_buffer("_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self._mean) / self._std)


# ======================== Norm and projection utilities ========================
def L1_norm(x, keepdim=False):
    z = x.abs().view(x.shape[0], -1).sum(-1)
    if keepdim:
        z = z.view(-1, *([1] * (len(x.shape) - 1)))
    return z


def L2_norm(x, keepdim=False):
    z = (x ** 2).view(x.shape[0], -1).sum(-1).sqrt()
    if keepdim:
        z = z.view(-1, *([1] * (len(x.shape) - 1)))
    return z


def L0_norm(x):
    return (x != 0.0).view(x.shape[0], -1).sum(-1)


def check_zero_gradients(grad, logger=None):
    z = grad.view(grad.shape[0], -1).abs().sum(-1)
    if (z == 0).any():
        msg = (
            f"there are {(z == 0).sum().item()} points with zero gradient! "
            "This might lead to unreliable evaluation with gradient-based attacks."
        )
        if logger is None:
            warnings.warn(Warning(msg))
        else:
            logger.log(f"Warning: {msg}")


def L1_projection(x2, y2, eps1):
    """Project delta so ||y2 + delta||_1 <= eps1 and 0 <= x2 + y2 + delta <= 1."""
    x = x2.clone().float().view(x2.shape[0], -1)
    y = y2.clone().float().view(y2.shape[0], -1)
    sigma = y.sign()
    u = torch.min(1.0 - x - y, x + y)
    u = torch.min(torch.zeros_like(y), u)
    l = -y.abs()
    d = u.clone()

    bs, indbs = torch.sort(-torch.cat((u, l), dim=1), dim=1)
    bs2 = torch.cat((bs[:, 1:], torch.zeros(bs.shape[0], 1, device=bs.device)), dim=1)

    inu = 2.0 * (indbs < u.shape[1]).float() - 1.0
    size1 = inu.cumsum(dim=1)
    s1 = -u.sum(dim=1)

    c = eps1 - y.abs().sum(dim=1)
    c2 = (s1 + c < 0).nonzero(as_tuple=False).view(-1)

    s = s1.unsqueeze(-1) + torch.cumsum((bs2 - bs) * size1, dim=1)

    if c2.numel() != 0:
        lb = torch.zeros(c2.shape[0], dtype=torch.float32, device=x.device)
        ub = torch.full_like(lb, float(bs.shape[1] - 1))
        nitermax = math.ceil(math.log2(bs.shape[1]))

        for _ in range(nitermax):
            counter4 = torch.floor((lb + ub) / 2.0)
            counter2 = counter4.long()
            c8 = s[c2, counter2] + c[c2] < 0
            lb = torch.where(c8, counter4, lb)
            ub = torch.where(c8, ub, counter4)

        lb2 = lb.long()
        lb2_next = torch.clamp(lb2 + 1, max=size1.shape[1] - 1)
        alpha = (-s[c2, lb2] - c[c2]) / (size1[c2, lb2_next] + 1e-12) + bs2[c2, lb2]
        d[c2] = -torch.min(torch.max(-u[c2], alpha.unsqueeze(-1)), -l[c2])

    return (sigma * d).view(x2.shape)


# ======================== APGD and targeted APGD (zero perturbation initialization and early stopping on target hits) ========================
class APGDAttack:
    def __init__(
        self,
        predict,
        n_iter=100,
        norm="Linf",
        n_restarts=1,
        eps=32 / 255,
        step_size=1 / 255,
        adaptive_step_size=False,
        random_start=False,
        early_stop=True,
        seed=0,
        loss="ce",
        eot_iter=1,
        rho=0.75,
        topk=None,
        verbose=False,
        device=None,
        use_largereps=False,
        logger=None,
    ):
        self.model = predict
        self.n_iter = n_iter
        self.eps = eps
        self.step_size = step_size
        self.adaptive_step_size = adaptive_step_size
        self.random_start = random_start
        self.early_stop = early_stop
        self.norm = norm
        self.n_restarts = n_restarts
        self.seed = seed
        self.loss = loss
        self.eot_iter = eot_iter
        self.thr_decr = rho
        self.topk = topk
        self.verbose = verbose
        self.device = device
        self.use_largereps = use_largereps
        self.n_iter_orig = n_iter
        self.eps_orig = float(eps) if eps is not None else None
        self.y_target = None
        self.logger = logger

        assert self.norm in ["Linf", "L2", "L1"]
        assert self.eps is not None

    def _update_checkpoints(self):
        self.n_iter_2 = max(int(0.22 * self.n_iter), 1)
        self.n_iter_min = max(int(0.06 * self.n_iter), 1)
        self.size_decr = max(int(0.03 * self.n_iter), 1)

    def init_hyperparam(self, x):
        if self.device is None:
            self.device = x.device
        self.orig_dim = list(x.shape[1:])
        self.ndims = len(self.orig_dim)
        self._runtime_seed = int(time.time()) if self.seed is None else int(self.seed)
        self._update_checkpoints()

    def check_oscillation(self, x, j, k, k3=0.75):
        t = torch.zeros(x.shape[1], device=self.device)
        for counter5 in range(k):
            t += (x[j - counter5] > x[j - counter5 - 1]).float()
        return (t <= k * k3).float()

    def normalize(self, x):
        if self.norm == "Linf":
            t = x.abs().view(x.shape[0], -1).max(dim=1)[0]
        elif self.norm == "L2":
            t = (x ** 2).view(x.shape[0], -1).sum(dim=-1).sqrt()
        elif self.norm == "L1":
            t = x.abs().reshape(x.shape[0], -1).sum(dim=-1)
        else:
            raise ValueError(f"Unsupported norm: {self.norm}")
        return x / (t.view(-1, *([1] * self.ndims)) + 1e-12)

    def dlr_loss(self, x, y):
        x_sorted, ind_sorted = x.sort(dim=1)
        ind = (ind_sorted[:, -1] == y).float()
        u = torch.arange(x.shape[0], device=x.device)
        return -(
            x[u, y] - x_sorted[:, -2] * ind - x_sorted[:, -1] * (1.0 - ind)
        ) / (x_sorted[:, -1] - x_sorted[:, -3] + 1e-12)

    def _is_targeted_loss(self):
        return self.loss in ["ce-targeted", "dlr-targeted", "ce-targeted-cfts"]

    @torch.no_grad()
    def _check_quantized_success(self, x_cand, label_ref, is_targeted):
        """Check attack success after uint8 quantization to avoid saving borderline failures."""
        x_q = torch.clamp(torch.round(x_cand * 255.0), 0.0, 255.0) / 255.0
        pred_q = self.model(x_q).argmax(dim=1)
        return (pred_q == label_ref) if is_targeted else (pred_q != label_ref)

    def attack_single_run(self, x, y, x_init=None):
        if x.ndim == self.ndims:
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)

        self._update_checkpoints()
        is_targeted = self._is_targeted_loss()
        target_ref = (self.y_target if self.y_target is not None else y) if is_targeted else y

        # Zero perturbation initialization: random_start=False starts from the clean image
        if x_init is not None:
            x_adv = x_init.clone()
        elif self.random_start:
            if self.norm == "Linf":
                t = 2.0 * torch.rand(x.shape, device=self.device) - 1.0
                x_adv = x + self.eps * self.normalize(t)
            elif self.norm == "L2":
                t = torch.randn(x.shape, device=self.device)
                x_adv = x + self.eps * self.normalize(t)
            elif self.norm == "L1":
                t = torch.randn(x.shape, device=self.device)
                delta = L1_projection(x, t, self.eps)
                x_adv = x + t + delta
            x_adv = x_adv.clamp(0.0, 1.0).detach()
        else:
            x_adv = x.detach().clone()

        x_best = x_adv.clone()
        x_best_adv = x_adv.clone()
        loss_steps = torch.zeros([self.n_iter, x.shape[0]], device=self.device) if self.adaptive_step_size else None

        if self.loss == "ce":
            criterion_indiv = nn.CrossEntropyLoss(reduction="none")
        elif self.loss == "ce-targeted-cfts":
            criterion_indiv = lambda logits, target: -F.cross_entropy(logits, target, reduction="none")
        elif self.loss == "dlr":
            criterion_indiv = self.dlr_loss
        elif self.loss == "dlr-targeted":
            criterion_indiv = self.dlr_loss_targeted
        elif self.loss == "ce-targeted":
            criterion_indiv = self.ce_loss_targeted
        else:
            raise ValueError(f"Unknown loss: {self.loss}")

        # Initial gradient at iteration zero
        x_adv.requires_grad_(True)
        grad = torch.zeros_like(x)
        for _ in range(self.eot_iter):
            with torch.enable_grad():
                logits = self.model(x_adv)
                loss_indiv = criterion_indiv(logits, y)
                loss = loss_indiv.sum()
            grad += torch.autograd.grad(loss, [x_adv])[0].detach()

        grad /= float(self.eot_iter)
        grad_best = grad.clone()

        if self.loss in ["dlr", "dlr-targeted"]:
            check_zero_gradients(grad, logger=self.logger)

        loss_best = loss_indiv.detach().clone()

        # acc=True indicates that the sample has not yet been successfully attacked
        pred_cls = logits.detach().argmax(dim=1)
        if is_targeted:
            init_succ = pred_cls == target_ref
            acc = ~init_succ
            best_succ_loss = torch.full((x.shape[0],), -float("inf"), device=self.device)
            if init_succ.any():
                best_succ_loss[init_succ] = loss_best[init_succ]
                x_best_adv[init_succ] = x_adv[init_succ].detach().clone()
        else:
            acc = pred_cls == y
            if (~acc).any():
                x_best_adv[~acc] = x_adv[~acc].detach().clone()

        if self.early_stop and (not acc.any()):
            return x_best, acc, loss_best, x_best_adv

        default_alpha = 2.0 if self.norm in ["Linf", "L2"] else 1.0
        init_step = (default_alpha * self.eps) if self.step_size is None else float(self.step_size)
        step_size = torch.full((x.shape[0], *([1] * self.ndims)), init_step, device=self.device)
        x_adv_old = x_adv.clone()
        k = self.n_iter_2
        n_fts = math.prod(self.orig_dim)

        if self.norm == "L1":
            k = max(int(0.04 * self.n_iter), 1)
            if x_init is None:
                topk = torch.full((x.shape[0],), 0.2, device=self.device)
                sp_old = torch.full((x.shape[0],), float(n_fts), device=self.device)
            else:
                sp_old = L0_norm(x_adv - x).float()
                topk = sp_old / n_fts / 1.5
            adasp_redstep = 1.5
            adasp_minstep = 10.0

        counter3 = 0
        loss_best_last_check = loss_best.clone()
        reduced_last_check = torch.ones_like(loss_best)
        u = torch.arange(x.shape[0], device=self.device)

        for i in range(self.n_iter):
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
                            torch.max(x_adv + (x_adv_1 - x_adv) * a + grad2 * (1.0 - a), x - self.eps),
                            x + self.eps,
                        ),
                        0.0,
                        1.0,
                    )
                elif self.norm == "L2":
                    x_adv_1 = x_adv + step_size * self.normalize(grad)
                    diff = x_adv_1 - x
                    x_adv_1 = torch.clamp(
                        x + self.normalize(diff) * torch.clamp(L2_norm(diff, keepdim=True), max=self.eps),
                        0.0,
                        1.0,
                    )
                    x_adv_1 = x_adv + (x_adv_1 - x_adv) * a + grad2 * (1.0 - a)
                    diff = x_adv_1 - x
                    x_adv_1 = torch.clamp(
                        x + self.normalize(diff) * torch.clamp(L2_norm(diff, keepdim=True), max=self.eps),
                        0.0,
                        1.0,
                    )
                elif self.norm == "L1":
                    grad_topk = grad.abs().view(x.shape[0], -1).sort(dim=-1)[0]
                    topk_curr = torch.clamp((1.0 - topk) * n_fts, min=0, max=n_fts - 1).long()
                    grad_topk = grad_topk[u, topk_curr].view(-1, *([1] * self.ndims))
                    sparsegrad = grad * (grad.abs() >= grad_topk).float()
                    x_adv_1 = x_adv + step_size * sparsegrad.sign() / (
                        L1_norm(sparsegrad.sign(), keepdim=True) + 1e-10
                    )
                    delta_u = x_adv_1 - x
                    delta_p = L1_projection(x, delta_u, self.eps)
                    x_adv_1 = torch.clamp(x + delta_u + delta_p, 0.0, 1.0)

                x_adv = x_adv_1.clone()

            # Forward pass and first-target-hit locking (skip backpropagation once all samples reach their targets)
            x_adv.requires_grad_(True)
            grad = torch.zeros_like(x)
            early_stopped = False
            for eot_idx in range(self.eot_iter):
                with torch.enable_grad():
                    logits = self.model(x_adv)
                    loss_indiv = criterion_indiv(logits, y)
                    loss = loss_indiv.sum()

                if self.early_stop and eot_idx == self.eot_iter - 1:
                    with torch.no_grad():
                        pred_cls = logits.detach().argmax(dim=1)
                        curr_succ = (pred_cls == target_ref) if is_targeted else (pred_cls != y)
                        cand_mask = acc & curr_succ
                        if cand_mask.any():
                            cand_idx = cand_mask.nonzero(as_tuple=False).view(-1)
                            q_succ = self._check_quantized_success(
                                x_adv[cand_idx], target_ref[cand_idx], is_targeted
                            )
                            if q_succ.any():
                                succ_idx = cand_idx[q_succ]
                                x_best_adv[succ_idx] = x_adv[succ_idx].detach().clone()
                                acc[succ_idx] = False
                        if not acc.any():
                            early_stopped = True
                            break

                grad += torch.autograd.grad(loss, [x_adv])[0].detach()

            if early_stopped:
                if self.verbose:
                    print(f"[iter {i + 1}/{self.n_iter}] All samples reached their targets; stopping early")
                break

            grad /= float(self.eot_iter)

            with torch.no_grad():
                y1 = loss_indiv.detach()
                if not self.early_stop:
                    pred_cls = logits.detach().argmax(dim=1)
                    if is_targeted:
                        curr_succ = pred_cls == target_ref
                        acc = acc & (~curr_succ)
                        better_succ = curr_succ & (y1 > best_succ_loss)
                        if better_succ.any():
                            best_succ_loss[better_succ] = y1[better_succ]
                            x_best_adv[better_succ] = x_adv[better_succ].detach().clone()
                    else:
                        curr_correct = pred_cls == y
                        acc = acc & curr_correct
                        miscl = ~curr_correct
                        if miscl.any():
                            x_best_adv[miscl] = x_adv[miscl].detach().clone()

                if self.verbose:
                    print(
                        f"[iter {i + 1}/{self.n_iter}] best_loss={loss_best.sum().item():.4f} | "
                        f"unfooled={acc.sum().item()}/{x.shape[0]}"
                    )

                improved = y1 > loss_best
                if improved.any():
                    x_best[improved] = x_adv[improved].detach().clone()
                    grad_best[improved] = grad[improved].clone()
                    loss_best[improved] = y1[improved]

                if self.adaptive_step_size:
                    loss_steps[i] = y1
                    counter3 += 1
                    if counter3 == k:
                        if self.norm in ["Linf", "L2"]:
                            fl_oscillation = self.check_oscillation(loss_steps, i, k, k3=self.thr_decr)
                            fl_reduce_no_impr = (1.0 - reduced_last_check) * (loss_best_last_check >= loss_best).float()
                            fl_oscillation = torch.max(fl_oscillation, fl_reduce_no_impr)
                            reduced_last_check = fl_oscillation.clone()
                            loss_best_last_check = loss_best.clone()

                            osc_mask = fl_oscillation > 0
                            if osc_mask.any():
                                step_size[osc_mask] /= 2.0
                                x_adv[osc_mask] = x_best[osc_mask].clone()
                                grad[osc_mask] = grad_best[osc_mask].clone()

                            k = max(k - self.size_decr, self.n_iter_min)

                        elif self.norm == "L1":
                            sp_curr = L0_norm(x_best - x).float()
                            fl_redtopk = (sp_curr / (sp_old + 1e-12)) < 0.95
                            topk = sp_curr / n_fts / 1.5
                            step_size[fl_redtopk] = init_step
                            step_size[~fl_redtopk] /= adasp_redstep
                            step_size.clamp_(init_step / adasp_minstep, init_step)
                            sp_old = sp_curr.clone()

                            if fl_redtopk.any():
                                x_adv[fl_redtopk] = x_best[fl_redtopk].clone()
                                grad[fl_redtopk] = grad_best[fl_redtopk].clone()

                        counter3 = 0

        # For samples that do not reach the target within the iteration limit, return x_best with the best target loss
        if acc.any():
            x_best_adv[acc] = x_best[acc].clone()

        return x_best, acc, loss_best, x_best_adv


class APGDAttack_targeted(APGDAttack):
    def __init__(
        self,
        predict,
        n_iter=100,
        norm="Linf",
        n_restarts=1,
        eps=32 / 255,
        step_size=1 / 255,
        adaptive_step_size=False,
        random_start=False,
        early_stop=True,
        seed=0,
        loss="ce-targeted",
        eot_iter=1,
        rho=0.75,
        topk=None,
        verbose=False,
        device=None,
        use_largereps=False,
        logger=None,
    ):
        super().__init__(
            predict,
            n_iter=n_iter,
            norm=norm,
            n_restarts=n_restarts,
            eps=eps,
            step_size=step_size,
            adaptive_step_size=adaptive_step_size,
            random_start=random_start,
            early_stop=early_stop,
            seed=seed,
            loss=loss,
            eot_iter=eot_iter,
            rho=rho,
            topk=topk,
            verbose=verbose,
            device=device,
            use_largereps=use_largereps,
            logger=logger,
        )
        self.y_target = None

    def dlr_loss_targeted(self, x, y):
        x_sorted, _ = x.sort(dim=1)
        u = torch.arange(x.shape[0], device=x.device)
        return -(x[u, y] - x[u, self.y_target]) / (
            x_sorted[:, -1] - 0.5 * (x_sorted[:, -3] + x_sorted[:, -4]) + 1e-12
        )

    def ce_loss_targeted(self, x, y):
        return -F.cross_entropy(x, self.y_target, reduction="none")

    def perturb(self, x, target_label):
        """Run targeted APGD on image batch x using the specified target_label."""
        assert self.loss in ["ce-targeted", "dlr-targeted"], (
            f"Targeted attacks support only 'ce-targeted' or 'dlr-targeted'; received '{self.loss}'"
        )

        if target_label.ndim == 0:
            x = x.unsqueeze(0)
            target_label = target_label.unsqueeze(0)

        self.init_hyperparam(x)
        x = x.detach().clone().float().to(self.device)
        target_label = target_label.detach().clone().long().to(self.device)

        with torch.no_grad():
            y_pred = self.model(x).argmax(dim=1)

        adv = x.clone()
        unfooled = y_pred != target_label
        best_fail_loss = torch.full((x.shape[0],), -float("inf"), device=self.device)

        torch.manual_seed(self._runtime_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self._runtime_seed)

        for _ in range(self.n_restarts):
            ind_to_fool = unfooled.nonzero(as_tuple=False).view(-1)
            if ind_to_fool.numel() == 0:
                break

            x_to_attack = x[ind_to_fool].clone()
            y_to_attack = y_pred[ind_to_fool].clone()
            self.y_target = target_label[ind_to_fool]

            best_curr, acc_curr, loss_curr, adv_curr = self.attack_single_run(x_to_attack, y_to_attack)

            # 1) Store and lock samples that reach the target class
            succ_curr = ~acc_curr
            if succ_curr.any():
                succ_idx = ind_to_fool[succ_curr]
                unfooled[succ_idx] = False
                adv[succ_idx] = adv_curr[succ_curr].detach().clone()

            # 2) Keep the best candidate across restarts for samples that have not reached the target
            fail_curr = acc_curr
            if fail_curr.any():
                fail_idx = ind_to_fool[fail_curr]
                better_fail = loss_curr[fail_curr] > best_fail_loss[fail_idx]
                if better_fail.any():
                    upd_global = fail_idx[better_fail]
                    upd_local = fail_curr.nonzero(as_tuple=False).view(-1)[better_fail]
                    best_fail_loss[upd_global] = loss_curr[upd_local]
                    adv[upd_global] = best_curr[upd_local].detach().clone()

        self.y_target = target_label
        return adv.clamp(0.0, 1.0).detach()


# ======================== Main execution ========================
def sort_func(file_name):
    return int("".join(filter(str.isdigit, file_name)))


if __name__ == "__main__":
    assert os.path.exists(weight_path), f"file: '{weight_path}' does not exist."
    os.makedirs(save_path_for_adversarial_samples, exist_ok=True)

    # 1. Load the model once, freeze weight gradients and wrap the normalization layer
    # To use ConvNeXt-Base, set the next line to models.convnext_base(num_classes=1000) and update weight_path above
    base_model = models.vit_b_32(num_classes=1000)
    state_dict = torch.load(weight_path, map_location="cpu")
    base_model.load_state_dict(state_dict)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    model = NormalizedModel(base_model).to(device).eval()

    # 2. Initialize targeted APGD using the hyperparameters configured above
    attack = APGDAttack_targeted(
        model,
        n_iter=MAX_STEPS,
        norm=NORM,
        n_restarts=N_RESTARTS,
        eps=EPS,
        step_size=STEP_SIZE,
        adaptive_step_size=USE_ADAPTIVE_STEP_SIZE,
        random_start=RANDOM_START,
        early_stop=EARLY_STOP,
        seed=SEED,
        loss=LOSS,
        verbose=VERBOSE,
        device=device,
    )

    file_list = sorted(os.listdir(folder_path), key=sort_func)
    total_images = len(file_list)
    targeted_success = 0
    untargeted_success = 0

    attack_start_time = time.time()

    # 3. Process targeted attacks in batches
    for start_idx in range(0, total_images, BATCH_SIZE):
        batch_files = file_list[start_idx : start_idx + BATCH_SIZE]
        batch_tensors = []

        for file_name in batch_files:
            image_path = os.path.join(folder_path, file_name)
            with Image.open(image_path) as img:
                batch_tensors.append(to_tensor_transform(img.convert("RGB")))

        x_batch = torch.stack(batch_tensors, dim=0).to(device)

        # Get the original prediction and the target at TARGET_RANK (rank 500 -> index 499)
        with torch.no_grad():
            orig_logits = model(x_batch)
            orig_preds = orig_logits.argmax(dim=1)
            target_labels = orig_logits.argsort(dim=1, descending=True)[:, TARGET_RANK - 1]

        adv_batch = attack.perturb(x_batch, target_labels)

        # Quantize to uint8 [0, 255] and evaluate success on the quantized pixels (default maximum change: 32 levels)
        adv_uint8 = torch.clamp(torch.round(adv_batch * 255.0), 0, 255).to(torch.uint8)
        adv_quant_float = adv_uint8.float() / 255.0

        with torch.no_grad():
            adv_preds = model(adv_quant_float).argmax(dim=1)

        adv_np_batch = adv_uint8.permute(0, 2, 3, 1).cpu().numpy()

        for i, file_name in enumerate(batch_files):
            orig_p = orig_preds[i].item()
            tgt_p = target_labels[i].item()
            adv_p = adv_preds[i].item()

            if adv_p == tgt_p:
                targeted_success += 1
            if adv_p != orig_p:
                untargeted_success += 1

            print(
                f"[{start_idx + i + 1}/{total_images}] {file_name} | "
                f"Original prediction: {orig_p} -> Target: {tgt_p} | Adversarial prediction: {adv_p} "
                f"({'target reached' if adv_p == tgt_p else 'target not reached'})"
            )

            save_path = os.path.join(save_path_for_adversarial_samples, str(file_name))
            Image.fromarray(adv_np_batch[i]).save(save_path)

    total_time = time.time() - attack_start_time
    print(
        f"Processed {total_images} images | "
        f"Targeted success rate: {targeted_success}/{total_images} ({targeted_success / max(total_images, 1):.2%}) | "
        f"Untargeted success rate: {untargeted_success}/{total_images} ({untargeted_success / max(total_images, 1):.2%})"
    )
    print(f"Total time: {total_time:.2f} s | Average per image: {total_time / max(total_images, 1):.3f} s")
