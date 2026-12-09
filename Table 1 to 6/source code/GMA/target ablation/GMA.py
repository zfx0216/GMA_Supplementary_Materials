import json
import math
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision.models import alexnet


def sort_and_rank_matrix(matrix):
    channels, rows, cols = matrix.shape
    flattened_matrix = [
        (matrix[c, i, j], (c, i, j))
        for c in range(channels)
        for i in range(rows)
        for j in range(cols)
    ]
    flattened_matrix.sort(key=lambda x: x[0])
    result_matrix = np.zeros((channels, rows, cols), dtype=int)
    for rank, (_, (c, i, j)) in enumerate(flattened_matrix, start=1):
        result_matrix[c, i, j] = rank
    return result_matrix


def read_matrix(file_path):
    with open(file_path, "r") as file:
        lines = file.readlines()
        matrix = [list(map(float, line.split())) for line in lines]
    return np.array(matrix)


def sort_func(file_name):
    digits = "".join(filter(str.isdigit, file_name))
    return int(digits) if digits else 0


data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def predict_image_path(image_path, index_path, weight_path, index, model_cnn):
    img = Image.open(image_path).convert("RGB")
    img_tensor = data_transform(img).unsqueeze(0).to(device)

    with open(index_path, "r", encoding="utf-8") as f:
        _class_indict = json.load(f)

    model = model_cnn(num_classes=1000).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    with torch.no_grad():
        output = model(img_tensor).squeeze(0).cpu()
        classification_probability = torch.softmax(output, dim=0)

    predicted_class_index = int(torch.argmax(classification_probability).item())
    return predicted_class_index, output[index]


def pixel_weight_matrix_image_path(image_path, weight_path, index, model_cnn):
    img = Image.open(image_path).convert("RGB")
    plt.imshow(img)
    img_tensor = data_transform(img).unsqueeze(0).to(device)

    model = model_cnn(num_classes=1000).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    img_tensor.requires_grad_()
    output = model(img_tensor)
    pred_score = output[0, index]
    model.zero_grad()
    pred_score.backward()

    gradients = img_tensor.grad
    channel_r = gradients[0, 0, :, :].cpu().detach().numpy()
    channel_g = gradients[0, 1, :, :].cpu().detach().numpy()
    channel_b = gradients[0, 2, :, :].cpu().detach().numpy()
    return channel_r, channel_g, channel_b


def High_pass_filter(single_channel_matrix):
    single_channel_matrix_copy = single_channel_matrix.copy()
    f_transform = np.fft.fft2(single_channel_matrix_copy)
    f_shift = np.fft.fftshift(f_transform)
    rows, cols = single_channel_matrix_copy.shape
    crow, ccol = rows // 2, cols // 2
    radius = int(np.sqrt(224 * 224 * 0.01 / pi))
    mask = np.ones((rows, cols), dtype=np.uint8)
    y, x = np.ogrid[:rows, :cols]
    center_mask = (x - ccol) ** 2 + (y - crow) ** 2 <= radius ** 2
    mask[center_mask] = 0
    filtered_f_shift = f_shift * mask
    filtered_f = np.fft.ifftshift(filtered_f_shift)
    filtered_image = np.abs(np.fft.ifft2(filtered_f))

    flattened_indices_desc = np.argsort(filtered_image.flatten())
    frequency_sorting_matrix = np.empty_like(filtered_image, dtype=int)
    for rank, idx in enumerate(flattened_indices_desc, start=1):
        row, col = divmod(idx, filtered_image.shape[1])
        frequency_sorting_matrix[row, col] = rank

    return frequency_sorting_matrix


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_current = alexnet
pi = math.pi
total_elements = 3 * 224 * 224

# Slope k and target class index (None uses the input adversarial image's current top-1 class as the target)
k = 0.001
target_class_index = None

# Path configuration
index_file_absolute_path = r"..."  # Absolute path to the ImageNet class-index JSON file
weight_file_absolute_path = r"..."  # Absolute path to the matching model weights (.pth)
actual_images_folders_absolute_path = r"..."  # Absolute path to the original image folder
image_that_separates_the_object_from_the_background_path = r"..."  # Absolute path to the folder of red-coded foreground masks
adversarial_sample_image_folders_absolute_path = r"..."  # Absolute path to the successful adversarial image folder
optimized_adversarial_samples_folder_path = r"..."  # Absolute path to the refined output folder

os.makedirs(optimized_adversarial_samples_folder_path, exist_ok=True)

file_list = sorted(os.listdir(actual_images_folders_absolute_path), key=sort_func)

for file_name in file_list:
    print(file_name)
    actual_image_absolute_path = os.path.join(actual_images_folders_absolute_path, file_name)
    adversarial_sample_image_absolute_path = os.path.join(adversarial_sample_image_folders_absolute_path, file_name)
    separates_the_object_from_the_background_path = os.path.join(
        image_that_separates_the_object_from_the_background_path, file_name
    )

    actual_image_top1_index, _ = predict_image_path(
        actual_image_absolute_path, index_file_absolute_path, weight_file_absolute_path, 0, model_current
    )
    print(f"Top-1 category index number of the actual image: {actual_image_top1_index}")

    adversarial_sample_image_top1_index, _ = predict_image_path(
        adversarial_sample_image_absolute_path, index_file_absolute_path, weight_file_absolute_path, 0, model_current
    )
    print(f"Top-1 category index number of the adversarial sample: {adversarial_sample_image_top1_index}")

    current_target_label = (
        adversarial_sample_image_top1_index if target_class_index is None else int(target_class_index)
    )

    # 1. Original image and normalization
    actual_image = np.array(Image.open(actual_image_absolute_path).convert("RGB").resize((224, 224)))
    actual_image_channel_R = actual_image[:, :, 0].astype(np.float64)
    actual_image_channel_G = actual_image[:, :, 1].astype(np.float64)
    actual_image_channel_B = actual_image[:, :, 2].astype(np.float64)

    actual_image_transform_matrix_R = ((actual_image_channel_R / 255.0) - 0.485) / 0.229
    actual_image_transform_matrix_G = ((actual_image_channel_G / 255.0) - 0.456) / 0.224
    actual_image_transform_matrix_B = ((actual_image_channel_B / 255.0) - 0.406) / 0.225

    # 2. Foreground-background separation mask
    separate_image = np.array(
        Image.open(separates_the_object_from_the_background_path).convert("RGB").resize((224, 224))
    )
    separate_r = separate_image[:, :, 0].astype(np.float64)
    separate_g = separate_image[:, :, 1].astype(np.float64)
    separate_b = separate_image[:, :, 2].astype(np.float64)

    selected_mask_2d = (separate_r > 150) & (separate_g < 50) & (separate_b < 50)
    object_background_selection_matrix = np.broadcast_to(selected_mask_2d, (3, 224, 224)).astype(np.float64)

    # 3. Adversarial image and normalization
    adversarial_sample_image = np.array(
        Image.open(adversarial_sample_image_absolute_path).convert("RGB").resize((224, 224))
    )
    adversarial_sample_image_channel_R = adversarial_sample_image[:, :, 0].astype(np.float64)
    adversarial_sample_image_channel_G = adversarial_sample_image[:, :, 1].astype(np.float64)
    adversarial_sample_image_channel_B = adversarial_sample_image[:, :, 2].astype(np.float64)

    adversarial_sample_image_transform_matrix_R = ((adversarial_sample_image_channel_R / 255.0) - 0.485) / 0.229
    adversarial_sample_image_transform_matrix_G = ((adversarial_sample_image_channel_G / 255.0) - 0.456) / 0.224
    adversarial_sample_image_transform_matrix_B = ((adversarial_sample_image_channel_B / 255.0) - 0.406) / 0.225

    # 4. Target-class gradient weights (rank absolute values and normalize to (0, 1])
    grad_matrix = np.zeros((3, 224, 224), dtype=np.float64)
    (
        grad_matrix[0],
        grad_matrix[1],
        grad_matrix[2],
    ) = pixel_weight_matrix_image_path(
        adversarial_sample_image_absolute_path,
        weight_file_absolute_path,
        current_target_label,
        model_current,
    )
    gradient_rank_matrix = sort_and_rank_matrix(np.abs(grad_matrix)) / total_elements

    # 5. Perturbation matrix
    perturbation_information_matrix = np.zeros((3, 224, 224), dtype=np.float64)
    perturbation_information_matrix[0] = adversarial_sample_image_transform_matrix_R - actual_image_transform_matrix_R
    perturbation_information_matrix[1] = adversarial_sample_image_transform_matrix_G - actual_image_transform_matrix_G
    perturbation_information_matrix[2] = adversarial_sample_image_transform_matrix_B - actual_image_transform_matrix_B

    # 6. High-pass response ranks (normalize to (0, 1])
    pixel_frequency_order = np.zeros((3, 224, 224), dtype=np.float64)
    pixel_frequency_order[0] = High_pass_filter(adversarial_sample_image_channel_R) / 224 / 224
    pixel_frequency_order[1] = High_pass_filter(adversarial_sample_image_channel_G) / 224 / 224
    pixel_frequency_order[2] = High_pass_filter(adversarial_sample_image_channel_B) / 224 / 224

    # 7. Classification contribution scores (rank and divide by total_elements to normalize to (0, 1])
    pixel_classification_contribution_value_matrix = np.zeros((3, 224, 224), dtype=np.float64)
    pixel_classification_contribution_value_matrix[0] = (
        perturbation_information_matrix[0] * gradient_rank_matrix[0]
    )
    pixel_classification_contribution_value_matrix[1] = (
        perturbation_information_matrix[1] * gradient_rank_matrix[1]
    )
    pixel_classification_contribution_value_matrix[2] = (
        perturbation_information_matrix[2] * gradient_rank_matrix[2]
    )

    contribution_rank_matrix = (
        sort_and_rank_matrix(np.abs(pixel_classification_contribution_value_matrix)) / total_elements
    )

    # 8. Project onto the line y = k * x
    x_val = contribution_rank_matrix
    y_val = pixel_frequency_order
    hypotenuse_sq = x_val ** 2 + y_val ** 2
    perp_dist = np.abs(k * x_val - y_val) / np.sqrt(k ** 2 + 1.0)
    total_telationship = (hypotenuse_sq - perp_dist ** 2).astype(np.float32)

    # 9. Apply the foreground-background score offset
    total_telationship[object_background_selection_matrix == 1] += 500000.0

    # 10. Sort indices by ascending absolute score
    flat_total_telationship = total_telationship.flatten()
    flat_abs_total_telationship = np.abs(flat_total_telationship)
    smallest_indices = np.argpartition(flat_abs_total_telationship, total_elements - 1)[:total_elements]
    smallest_indices_sorted = smallest_indices[np.argsort(flat_abs_total_telationship[smallest_indices])]
    index_matrix = np.array([np.unravel_index(idx, total_telationship.shape) for idx in smallest_indices_sorted])

    change_matrix = np.stack(
        [
            adversarial_sample_image_channel_R.copy(),
            adversarial_sample_image_channel_G.copy(),
            adversarial_sample_image_channel_B.copy(),
        ],
        axis=0,
    )
    actual_matrix = np.stack(
        [actual_image_channel_R.copy(), actual_image_channel_G.copy(), actual_image_channel_B.copy()],
        axis=0,
    )

    iterative_num = 1
    flag = 1
    left = 0
    right = total_elements
    mid = (left + right) // 2
    last_matrix = np.zeros((3, 224, 224), dtype=np.float64)

    while right - left != 1:
        print(f"[Targeted] Iteration: {iterative_num}, left={left}, right={right}, mid={mid}")
        if flag == 1:
            last_matrix = change_matrix.copy()

        return_the_number_of_pixels = int(mid)
        change_matrix = np.stack(
            [
                adversarial_sample_image_channel_R.copy(),
                adversarial_sample_image_channel_G.copy(),
                adversarial_sample_image_channel_B.copy(),
            ],
            axis=0,
        )

        for i in range(return_the_number_of_pixels):
            c_idx, r_idx, col_idx = index_matrix[i]
            change_matrix[c_idx, r_idx, col_idx] = actual_matrix[c_idx, r_idx, col_idx]

        image_rgb = np.stack([change_matrix[0], change_matrix[1], change_matrix[2]], axis=-1).astype(np.uint8)
        Image.fromarray(image_rgb).save("new_image.png")

        iterative_image_current_top1_label, _ = predict_image_path(
            "new_image.png", index_file_absolute_path, weight_file_absolute_path, 0, model_current
        )
        # Targeted criterion: the prediction must still equal the target class
        if iterative_image_current_top1_label == current_target_label:
            flag = 1
            left = mid
        else:
            flag = 0
            right = mid

        mid = (left + right) // 2
        iterative_num += 1

    final_rgb = np.stack([last_matrix[0], last_matrix[1], last_matrix[2]], axis=-1).astype(np.uint8)
    new_image_path = os.path.join(optimized_adversarial_samples_folder_path, str(file_name))
    Image.fromarray(final_rgb).save(new_image_path)
