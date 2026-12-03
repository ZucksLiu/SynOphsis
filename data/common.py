"""Label maps and volume helpers shared by the thin OCT, thick OCT/OCTA and 2D datasets."""
import importlib.util
import os
import random
import warnings

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from torchvision import transforms

_HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None

# Metadata label indices. A sample's label is
# [modality, laterality, FOV, location, manufacturer, device, data type, is_cropped, start, end].
FOV_MAP = {'3x3': 0, '6x6': 1, '9x9': 2, '12x12': 3, 'unk': 4}
LOC_MAP = {'Macula': 0, 'Optic Disc': 1, 'Wide': 2, 'unk': 3}
MFR_MAP = {'Topcon': 0, 'Zeiss': 1, 'heidelberg': 2, 'unk': 3, 'Heidelberg': 2}
DEVICE_MAP = {'Maestro2': 0, 'Triton': 1, 'Cirrus': 2, 'Spectralis': 3, 'unk': 4}
LAT_MAP = {'R': 0, 'L': 1, 'unk': 2}

# Modality classes (num_classes = 14); index 14 is the "no paired view" id used when a
# volume's paired 2D image is dropped.
MODALITY_TO_INT = {
    'oct': 0, 'octa': 1, 'ir': 2, 'cfp': 3, 'ffa': 4,
    'icga': 5, 'as_oct': 6, 'external': 7, 'slit_lamp': 8,
    'mri': 9, 'us': 10, 'br': 11, 'faf': 12, 'octa_enface': 13
}


def read_csv_fast(path, **kwargs):
    """Read a CSV/TSV with the pyarrow engine when available."""
    if _HAS_PYARROW:
        try:
            return pd.read_csv(path, engine="pyarrow", **kwargs)
        except Exception as e:
            warnings.warn(f"pyarrow failed to read {path} ({e}); using the default parser", RuntimeWarning)
    return pd.read_csv(path, **kwargs)


def load_exclude_list(csv_path):
    """Paths to skip, from the 'Path' column of a CSV (relative paths as they appear in the data tables)."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return set(df['Path'].astype(str).tolist())
    return set()


def resize_depth_linear(vol, out_D):
    """Linearly resample a [D, H, W] volume to out_D slices."""
    D, H, W = vol.shape
    if D == out_D:
        return vol
    volf = vol.astype(np.float32)
    src_pos = np.linspace(0, max(D - 1, 1), num=out_D, dtype=np.float32)
    i0 = np.floor(src_pos).astype(np.int64)
    i1 = np.clip(i0 + 1, 0, D - 1)
    w = (src_pos - i0).reshape(-1, 1, 1).astype(np.float32)
    out = (1.0 - w) * volf[i0, :, :] + w * volf[i1, :, :]
    return out.astype(vol.dtype)


def _is_bad_frame(mean, std, is_octa):
    if is_octa:
        return mean < 0.5
    return (mean < 5.0) or (std > 95.0) or (std > 75.0 and 40.0 < mean < 150.0)


def is_corrupted_volume(vol_input, is_octa=False, is_test=False):
    """True when at least 10% of the B-scans are blank or saturated."""
    if is_test:
        return False

    vol = vol_input.float()
    if vol.max() <= 1.01:
        vol = vol * 255.0

    is_4d = (vol.ndim == 4)
    D = vol.shape[1] if is_4d else vol.shape[0]

    bad_frames_count = 0
    for i in range(D):
        frame = vol[:, i, :, :] if is_4d else vol[i, :, :]
        if _is_bad_frame(torch.mean(frame).item(), torch.std(frame).item(), is_octa):
            bad_frames_count += 1

    return (bad_frames_count / float(D)) >= 0.10


def align_crop_and_mask(image, features, is_octa, seed, is_test=False):
    """
    Trim blank B-scans at both ends, then with probability 0.2 crop the volume in depth.
    Returns (image, features, latent_mask, is_cropped, start, end), or None if nothing is left.
    One latent frame covers three B-scans; latent_mask marks the latent frames that are kept.
    """
    is_4d = (image.ndim == 4)
    D_img = image.shape[1] if is_4d else image.shape[0]
    D_lat = features.shape[1]

    if is_test:
        latent_mask = torch.ones(D_lat, dtype=torch.float32)
        return image, features, latent_mask, 0, 0.0, 1.0

    check_vol = image[0].float() if is_4d else image.float()
    if check_vol.max() <= 1.01:
        check_vol = check_vol * 255.0

    def is_bad(idx):
        return _is_bad_frame(check_vol[idx].mean().item(), check_vol[idx].std().item(), is_octa)

    img_start, img_end = 0, D_img - 1
    while img_start < D_img and is_bad(img_start):
        img_start += 1
    while img_end >= img_start and is_bad(img_end):
        img_end -= 1

    if img_start > img_end:
        return None

    lat_start = (img_start + 2) // 3
    lat_end = (img_end + 1) // 3 - 1

    if lat_start > lat_end:
        return None

    rng = random.Random(seed)
    is_cropped_temp = 0
    f_start, f_end = lat_start, lat_end

    if rng.random() < 0.2:
        is_cropped_temp = 1
        valid_len = lat_end - lat_start + 1
        if rng.random() < 0.5:
            max_k = valid_len // 2
            if max_k > 0:
                k = rng.randint(1, max_k)
                center = lat_start + valid_len // 2
                f_start = max(lat_start, center - k)
                f_end = min(lat_end, center + k - 1)
        else:
            if valid_len > 1:
                f_start = rng.randint(lat_start, lat_end - 1)
                f_end = rng.randint(f_start + 1, lat_end)

    final_img_start, final_img_end = f_start * 3, (f_end + 1) * 3 - 1

    if final_img_start > 0:
        if is_4d:
            image[:, :final_img_start] = 0
        else:
            image[:final_img_start] = 0
    if final_img_end < D_img - 1:
        if is_4d:
            image[:, final_img_end + 1:] = 0
        else:
            image[final_img_end + 1:] = 0

    latent_mask = torch.zeros(D_lat, dtype=torch.float32)
    latent_mask[f_start: f_end + 1] = 1.0
    features = features * latent_mask.view(1, D_lat, 1, 1)

    is_cropped = 1 if (img_start > 0 or img_end < D_img - 1 or is_cropped_temp) else 0
    s_n, e_n = float(f_start) / D_lat, float(f_end + 1) / D_lat

    return image, features, latent_mask, is_cropped, s_n, e_n


def finalize_volume_sample(image, img_2d, mask_2d, has_2d_flag, label, extra_labels, text_condition,
                           cond_2d_img, cond_2d_img_mod, is_octa, seed, resolution, is_test):
    """Shared tail of the volume datasets: depth trimming/cropping and the latent-frame mask."""
    D_img = image.shape[1] if image.ndim == 4 else image.shape[0]
    D_lat = D_img // 3
    lat_size = resolution // 8
    placeholder = torch.zeros((8, D_lat, lat_size, lat_size), dtype=torch.float32)

    align_res = align_crop_and_mask(image, placeholder, is_octa=is_octa, seed=seed, is_test=is_test)
    if align_res is None:
        return None
    image, features, crop_mask, is_cropped, s_n, e_n = align_res

    if not isinstance(has_2d_flag, torch.Tensor):
        has_2d_flag = torch.tensor(has_2d_flag, dtype=torch.long)

    return {
        'raw_image': image,
        'features': features,
        'img_2d': img_2d,
        'mask_2d': mask_2d,
        'has_2d_flag': has_2d_flag,
        'label': torch.tensor(label, dtype=torch.long),
        'crop_mask': crop_mask,
        'extra_labels': extra_labels,
        'crop_info': torch.tensor([float(is_cropped), s_n, e_n], dtype=torch.float32),
        'text_condition': text_condition,
        'cond_2d_img': cond_2d_img,
        'cond_2d_img_mod': cond_2d_img_mod,
    }


def read_2d_dicom(dcm_full_path, resolution):
    """A 2D DICOM, centre-cropped to a square and resized; [3, R, R] in [0, 255], and a validity flag."""
    default_tensor = torch.zeros((3, resolution, resolution), dtype=torch.float32)

    if pd.isna(dcm_full_path) or str(dcm_full_path) == 'nan' or str(dcm_full_path).strip() == '':
        return default_tensor, False

    try:
        ds = pydicom.dcmread(dcm_full_path, force=True)
        pixel_data = ds.pixel_array

        if pixel_data.max() > 255:
            pixel_data = (pixel_data / (pixel_data.max() + 1e-6) * 255.0)
        pixel_data = pixel_data.astype(np.uint8)

        img_pil = Image.fromarray(pixel_data)
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')

        w, h = img_pil.size
        short_side = min(w, h)
        process = transforms.Compose([
            transforms.CenterCrop(short_side),
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor()
        ])
        return process(img_pil) * 255.0, True

    except Exception:
        return default_tensor, False
