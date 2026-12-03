"""Thin OCT volumes from Heidelberg Spectralis DICOMs, each with its paired infrared (IR) image.

CSV columns:
  filename                 OCT volume DICOM, relative to --base-path
  paired_Vol_IR_filename   IR DICOM acquired with the volume, relative to --base-path (optional)
  image_laterality         'R' or 'L' (optional)
  fov                      scan size, e.g. "6 x 6" (optional)
  icd_desc                 list of diagnosis descriptions, used for the text prompt (optional)
"""
import ast
import os
import random
import re

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from data.common import (DEVICE_MAP, FOV_MAP, LAT_MAP, LOC_MAP, MFR_MAP, finalize_volume_sample,
                         is_corrupted_volume, read_csv_fast, resize_depth_linear)

NUM_BSCANS = 60  # 61-B-scan volumes are resampled to 60 = 20 latent frames x 3


class ThinOCTDataset(Dataset):
    def __init__(self, csv_path, base_path, resolution=256, seed=0, use_text=False, exclude=None, is_test=False):
        self.df = read_csv_fast(csv_path)
        self.base_path = base_path
        self.resolution = resolution
        self.seed = seed
        self.epoch = 0
        self.use_text = use_text
        self.exclude = exclude or set()
        self.is_test = is_test
        self.internal_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.PILToTensor(),
        ])
        print(f"Thin OCT dataset: {len(self.df)} rows, {len(self.exclude)} excluded paths.")

    def __len__(self):
        return len(self.df)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _parse_fov(self, fov_str):
        if pd.isna(fov_str) or fov_str == 'nan':
            return FOV_MAP['unk']
        try:
            nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(fov_str))
            if len(nums) < 2:
                return FOV_MAP['unk']
            v1, v2 = float(nums[0]), float(nums[1])
            standards = np.array([3, 6, 9, 12])
            idx1 = (np.abs(standards - v1)).argmin()
            idx2 = (np.abs(standards - v2)).argmin()
            final_res = max(standards[idx1], standards[idx2])
            return FOV_MAP.get(f"{final_res}x{final_res}", FOV_MAP['unk'])
        except Exception:
            return FOV_MAP['unk']

    def _extract_oct_coords(self, dcm_path):
        """Corners of the scanned area on the IR image, from the first and last B-scan's ReferenceCoordinates."""
        try:
            ds_header = pydicom.dcmread(dcm_path, stop_before_pixels=True)
            if hasattr(ds_header, 'PerFrameFunctionalGroupsSequence'):
                seq = ds_header.PerFrameFunctionalGroupsSequence
                c_start = seq[0].OphthalmicFrameLocationSequence[0].ReferenceCoordinates
                c_end = seq[-1].OphthalmicFrameLocationSequence[0].ReferenceCoordinates
                return np.float32([
                    [c_start[0], c_start[1]],
                    [c_start[2], c_start[3]],
                    [c_end[2], c_end[3]],
                    [c_end[0], c_end[1]]
                ])
        except Exception:
            return None
        return None

    def _process_ir_image(self, ir_path, oct_coords):
        """Warp the IR image onto the scanned area. Returns ([3,R,R] in [0,255], [1,R,R] mask, has_2d)."""
        default_img = torch.zeros((3, self.resolution, self.resolution), dtype=torch.float32)
        default_mask = torch.zeros((1, self.resolution, self.resolution), dtype=torch.float32)

        if pd.isna(ir_path) or ir_path is None or str(ir_path) == 'nan' or oct_coords is None:
            return default_img, default_mask, 0

        try:
            ds_ir = pydicom.dcmread(ir_path)
            ir_pixel = ds_ir.pixel_array.astype(np.float32)
            ir_pixel = (ir_pixel - ir_pixel.min()) / (ir_pixel.max() - ir_pixel.min() + 1e-5) * 255.0
            ir_pixel = ir_pixel.astype(np.uint8)
            if ir_pixel.ndim == 2 or ir_pixel.shape[2] == 1:
                ir_pixel = cv2.cvtColor(ir_pixel, cv2.COLOR_GRAY2RGB)

            w, h = self.resolution, self.resolution
            dst_pts = np.float32([[w, h], [w, 0], [0, 0], [0, h]])
            M = cv2.getPerspectiveTransform(oct_coords, dst_pts)

            warped_img = cv2.warpPerspective(
                ir_pixel, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            mask_src = np.ones((ds_ir.Rows, ds_ir.Columns), dtype=np.uint8) * 255
            warped_mask_np = cv2.warpPerspective(
                mask_src, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

            img_tensor = torch.from_numpy(warped_img).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(warped_mask_np).float().unsqueeze(0) / 255.0
            return img_tensor, mask_tensor, 1

        except Exception:
            return default_img, default_mask, 0

    def _get_text_prompt(self, desc_val, rng_seed):
        """'An OCT volume of a patient with X, Y, and Z.' from up to three diagnoses, or a healthy/normal prompt."""
        if pd.isna(desc_val) or str(desc_val).strip() in ["", "nan"]:
            return ""

        try:
            if isinstance(desc_val, str):
                descs = ast.literal_eval(desc_val)
                if not isinstance(descs, list):
                    descs = [desc_val]
            else:
                descs = list(desc_val)
        except Exception:
            descs = [desc_val]

        if not descs:
            return ""

        if len(descs) == 1 and any(w in str(descs[0]).lower() for w in ['healthy', 'normal']):
            if 'healthy' in str(descs[0]).lower():
                return "A healthy OCT volume."
            return "A normal OCT volume."

        stopwords = [
            ", bilateral", " bilateral", "bilateral",
            ", left eye", " left eye", "left eye",
            ", right eye", " right eye", "right eye",
            ", unspecified eye", " unspecified eye", "unspecified eye",
            ", left", " left", "left",
            ", right", " right", "right"
        ]

        valid_descs = []
        for d in descs:
            clean_d = str(d).strip().lower()
            if clean_d == 'unknown':
                continue
            for word in stopwords:
                clean_d = clean_d.replace(word, "")
            clean_d = clean_d.strip().strip(',').strip()
            if clean_d:
                valid_descs.append(clean_d)

        if not valid_descs:
            return ""

        local_rng = random.Random(rng_seed)
        if len(valid_descs) > 3:
            if local_rng.random() < 0.5:
                valid_descs = local_rng.sample(valid_descs, 3)
        local_rng.shuffle(valid_descs)

        if len(valid_descs) == 1:
            disease_str = valid_descs[0]
        elif len(valid_descs) == 2:
            disease_str = f"{valid_descs[0]} and {valid_descs[1]}"
        else:
            disease_str = ", ".join(valid_descs[:-1]) + f", and {valid_descs[-1]}"

        return f"An OCT volume of a patient with {disease_str}."

    def _load(self, idx):
        row = self.df.iloc[idx]
        dcm_path = os.path.join(self.base_path, str(row['filename']))

        lat_idx = LAT_MAP.get(str(row.get('image_laterality', 'unk')).strip(), LAT_MAP['unk'])
        fov_idx = self._parse_fov(row.get('fov', 'unk'))
        loc_idx = LOC_MAP['Wide'] if fov_idx == FOV_MAP['12x12'] else LOC_MAP['unk']
        extra_labels = torch.tensor(
            [lat_idx, fov_idx, loc_idx, MFR_MAP['heidelberg'], DEVICE_MAP['Spectralis']], dtype=torch.long
        )

        text_condition = ""
        if self.use_text:
            current_seed = self.seed + idx + (self.epoch * 1000000)
            text_condition = self._get_text_prompt(row.get('icd_desc', ''), current_seed)

        oct_coords = self._extract_oct_coords(dcm_path)
        paired_filename = row.get('paired_Vol_IR_filename', None)
        full_2d_path = os.path.join(self.base_path, str(paired_filename)) if pd.notna(paired_filename) else None
        img_2d, mask_2d, has_2d_flag = self._process_ir_image(full_2d_path, oct_coords)

        try:
            pixel_data = pydicom.dcmread(dcm_path).pixel_array.astype(np.float32)
            if pixel_data.shape[0] < NUM_BSCANS:
                return None
            frames = resize_depth_linear(pixel_data, NUM_BSCANS)

            processed_frames = []
            for f in frames:
                f_min, f_max = f.min(), f.max()
                f_uint8 = ((f - f_min) / (f_max - f_min + 1e-5) * 255).astype(np.uint8)
                processed_frames.append(self.internal_transform(f_uint8).float() / 255.0)

            volume = torch.stack(processed_frames).permute(1, 0, 2, 3)   # [1, 60, H, W] in [0, 1]
        except Exception as e:
            print(f"Error processing DICOM {dcm_path}: {e}")
            return None

        return volume, img_2d, mask_2d, has_2d_flag, extra_labels, text_condition

    def __getitem__(self, idx):
        if str(self.df.iloc[idx]['filename']) in self.exclude:
            return self.__getitem__((idx + 1) % len(self))

        loaded = self._load(idx)
        if loaded is None:
            return self.__getitem__((idx + 1) % len(self))
        volume, img_2d, mask_2d, has_2d_flag, extra_labels, text_condition = loaded

        if is_corrupted_volume(volume, is_test=self.is_test):
            return self.__getitem__((idx + 1) % len(self))

        sample = finalize_volume_sample(
            volume, img_2d, mask_2d, has_2d_flag, label=0, extra_labels=extra_labels,
            text_condition=text_condition if self.use_text else "",
            cond_2d_img=[img_2d], cond_2d_img_mod=[torch.tensor(2, dtype=torch.long)],   # paired view: IR
            is_octa=False, seed=self.seed + idx + (self.epoch * 1000000),
            resolution=self.resolution, is_test=self.is_test,
        )
        if sample is None:
            return self.__getitem__((idx + 1) % len(self))
        return sample
