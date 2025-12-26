import torch
from utils.morphology import dilation, erosion


from torchvision import transforms
from torch.nn import functional as F

import numpy as np
from PIL import Image
import cv2

def logical_or_reduce(*tensors):
    return torch.stack(tensors, dim=0).any(dim=0)


def logical_and_reduce(*tensors):
    return torch.stack(tensors, dim=0).all(dim=0)


def create_masks(
    border_pixels, mask, inner_dilation=0, outer_dilation=0, whole_image_border=False
):
    image_size = mask.shape[2]
    grid = (
        torch.cartesian_prod(torch.arange(image_size), torch.arange(image_size))
        .view(image_size, image_size, 2)
        .cuda()
    )
    image_border_mask = logical_or_reduce(
        grid[:, :, 0] < border_pixels,
        grid[:, :, 1] < border_pixels,
        grid[:, :, 0] >= image_size - border_pixels,
        grid[:, :, 1] >= image_size - border_pixels,
    )[None, None].expand_as(mask)

    temp = mask
    if inner_dilation != 0:
        # temp = dilation(temp, torch.ones(2 * inner_dilation + 1, 2 * inner_dilation + 1, device=mask.device),
        #                 engine='convolution')
        temp = erosion(
            temp,
            torch.ones(
                2 * inner_dilation + 1, 2 * inner_dilation + 1, device=mask.device
            ),
            engine="convolution",
        )

    border_mask = torch.min(image_border_mask, temp)
    full_mask = dilation(
        temp,
        torch.ones(2 * outer_dilation + 1, 2 * outer_dilation + 1, device=mask.device),
        engine="convolution",
    )
    if whole_image_border:
        border_mask_2 = 1 - temp
    else:
        border_mask_2 = full_mask - temp
    border_mask = torch.maximum(border_mask, border_mask_2)

    border_mask = border_mask.clip(0, 1)
    content_mask = (mask - border_mask).clip(0, 1)
    return content_mask, border_mask, full_mask


def calc_masks(
    inversion,
    segmentation_model,
    border_pixels,
    inner_mask_dilation,
    outer_mask_dilation,
    whole_image_border,
    is_bg=True,
):
    if is_bg:  # is background
        classes = [0, 18, 16]
    else:  # is face
        classes = [0, 7, 8, 14, 15, 17, 18, 16]
    inversion_resized = torch.cat(
        [F.interpolate(inversion, (512, 512), mode="nearest")]
    )
    inversion_normalized = transforms.functional.normalize(
        inversion_resized.clip(-1, 1).add(1).div(2),
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    )
    segmentation = segmentation_model(inversion_normalized)[0].argmax(
        dim=1, keepdim=True
    )
    is_foreground = logical_and_reduce(*[segmentation != cls for cls in classes])
    foreground_mask = is_foreground.float()
    content_mask, border_mask, full_mask = create_masks(
        border_pixels // 2,
        foreground_mask,
        inner_mask_dilation // 2,
        outer_mask_dilation // 2,
        whole_image_border,
    )
    content_mask = F.interpolate(
        content_mask, (1024, 1024), mode="bilinear", align_corners=True
    )
    border_mask = F.interpolate(
        border_mask, (1024, 1024), mode="bilinear", align_corners=True
    )
    full_mask = F.interpolate(
        full_mask, (1024, 1024), mode="bilinear", align_corners=True
    )
    return content_mask, border_mask, full_mask




def paste_image_mask(inverse_transform, image, dst_image, mask, radius=0, sigma=0.0):
    image_masked = image.copy().convert("RGBA")
    pasted_image = dst_image.copy().convert("RGBA")
    if radius != 0:
        mask_np = np.array(mask)
        kernel_size = (radius * 2 + 1, radius * 2 + 1)
        kernel = np.ones(kernel_size)
        eroded = cv2.erode(
            mask_np, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        blurred_mask = cv2.GaussianBlur(eroded, kernel_size, sigmaX=sigma)
        blurred_mask = Image.fromarray(blurred_mask)
        image_masked.putalpha(blurred_mask)
    else:
        # import pdb; pdb.set_trace()
        image_masked.putalpha(mask)

    projected = image_masked.transform(
        dst_image.size, Image.PERSPECTIVE, inverse_transform, Image.BILINEAR
    )
    pasted_image.alpha_composite(projected)
    return pasted_image


def paste_image(inverse_transform, img, orig_image):
    pasted_image = orig_image.copy().convert("RGBA")
    projected = img.convert("RGBA").transform(
        orig_image.size, Image.PERSPECTIVE, inverse_transform, Image.BILINEAR
    )
    pasted_image.paste(projected, (0, 0), mask=projected)
    return pasted_image
