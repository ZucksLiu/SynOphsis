"""Thick OCT and OCTA volumes from AI-READI (https://aireadi.org), with a paired 2D view.

--csv-path-thick-aireadi is the retinal_octa manifest (manifest_train.tsv) of the AI-READI release, and
--base-path-thick-aireadi the release's dataset/ directory. Each structural OCT and each OCTA flow cube
becomes one sample of 240 B-scans. The paired 2D view (joint tokens) is the retinal photograph acquired with
the scan, cropped to the scanned area; for OCTA, the first en-face projection is also read as the 2D target
of the cross-dimensional alignment term. Text prompts come from participants.tsv (study_group).
"""
import os
import random

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from data.common import (DEVICE_MAP, FOV_MAP, LAT_MAP, LOC_MAP, MFR_MAP, finalize_volume_sample,
                         is_corrupted_volume, read_2d_dicom, read_csv_fast, resize_depth_linear)

NUM_BSCANS = 240  # = 80 latent frames x 3


class AIREADIDataset(Dataset):
    def __init__(self, tsv_path, base_path, resolution=256, seed=0, use_text=False, exclude=None, is_test=False):
        self.df = read_csv_fast(tsv_path, sep='\t')
        self.base_path = base_path
        self.target_depth = NUM_BSCANS
        self.resolution = resolution
        self.seed = seed
        self.epoch = 0
        self.use_text = use_text
        self.exclude = exclude or set()
        self.is_test = is_test

        self.participant_metadata = {}
        if self.use_text:
            participants_path = os.path.join(base_path, 'participants.tsv')
            if os.path.exists(participants_path):
                try:
                    p_df = pd.read_csv(participants_path, sep='\t', dtype={'participant_id': str})
                    self.participant_metadata = dict(zip(p_df['participant_id'], p_df['study_group']))
                except Exception as e:
                    print(f"Warning: failed to load {participants_path}: {e}")

        # Topcon Maestro2 scans have no associated photograph in the OCTA manifest; it is looked up in the
        # retinal photography manifest (macula, same participant and eye).
        self.photo_manifest = None
        manifest_path = os.path.join(base_path, 'retinal_photography', 'manifest.tsv')
        if os.path.exists(manifest_path):
            try:
                self.photo_manifest = read_csv_fast(manifest_path, sep='\t')
                self.photo_manifest = self.photo_manifest[
                    (self.photo_manifest['manufacturer'] == 'Topcon') &
                    (self.photo_manifest['manufacturers_model_name'] == 'Maestro2') &
                    (self.photo_manifest['anatomic_region'].str.contains('Macula', na=False))
                ]
            except Exception as e:
                print(f"Warning: failed to load {manifest_path}: {e}")

        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        ])

        def get_metadata_indices(row):
            lat_idx = LAT_MAP.get(row.get('laterality', 'unk'), LAT_MAP['unk'])
            mfr_idx = MFR_MAP.get(row.get('manufacturer', 'unk'), MFR_MAP['unk'])

            model_name = str(row.get('manufacturers_model_name', 'unk'))
            if 'Maestro2' in model_name: dev_idx = DEVICE_MAP['Maestro2']
            elif 'Triton' in model_name: dev_idx = DEVICE_MAP['Triton']
            elif 'Cirrus' in model_name: dev_idx = DEVICE_MAP['Cirrus']
            elif 'Spectralis' in model_name: dev_idx = DEVICE_MAP['Spectralis']
            else: dev_idx = DEVICE_MAP['unk']

            # anatomic_region looks like "Macula, 6 x 6"
            region_str = str(row.get('anatomic_region', 'unk'))
            if 'Macula' in region_str: loc_idx = LOC_MAP['Macula']
            elif 'Optic Disc' in region_str: loc_idx = LOC_MAP['Optic Disc']
            else: loc_idx = LOC_MAP['unk']

            if '3 x 3' in region_str: fov_idx = FOV_MAP['3x3']
            elif '6 x 6' in region_str: fov_idx = FOV_MAP['6x6']
            elif '9 x 9' in region_str: fov_idx = FOV_MAP['9x9']
            elif '12 x 12' in region_str: fov_idx = FOV_MAP['12x12']
            elif '20 x 20' in region_str: fov_idx = FOV_MAP['6x6']
            else: fov_idx = FOV_MAP['unk']

            return (lat_idx, fov_idx, loc_idx, mfr_idx, dev_idx)

        # (volume path, OCT/OCTA, 2D path, metadata, row index, paired-view path)
        self.samples = []
        for idx, path in self.df['associated_structural_oct_file_path'].dropna().items():
            row = self.df.loc[idx]
            if 'Maestro2' in str(row.get('manufacturers_model_name', '')):
                ir_path = self._find_maestro2_photo_path(row)
            else:
                ir_path = row.get('associated_retinal_photography_file_path', None)
            self.samples.append((path, 'OCT', ir_path, get_metadata_indices(row), idx, ir_path))
        for idx, path in self.df['flow_cube_file_path'].dropna().items():
            row = self.df.loc[idx]
            enface_path = row.get('associated_enface_1_file_path', None)
            if 'Maestro2' in str(row.get('manufacturers_model_name', '')):
                cond_ir_path = self._find_maestro2_photo_path(row)
            else:
                cond_ir_path = row.get('associated_retinal_photography_file_path', None)
            self.samples.append((path, 'OCTA', enface_path, get_metadata_indices(row), idx, cond_ir_path))

        print(f"AI-READI dataset: {len(self.samples)} volumes, {len(self.exclude)} excluded paths.")

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _find_maestro2_photo_path(self, oct_row):
        if self.photo_manifest is None:
            return None
        candidates = self.photo_manifest[
            (self.photo_manifest['participant_id'] == oct_row['participant_id']) &
            (self.photo_manifest['laterality'] == oct_row['laterality'])
        ]
        if candidates.empty:
            return None
        for img_type in ['Color Photography', 'Infrared Reflectance', 'Autofluorescence']:
            subset = candidates[candidates['imaging'] == img_type]
            if not subset.empty:
                return subset.iloc[0]['filepath']
        return None

    def _get_scan_width_mm(self, fov_idx):
        if fov_idx == FOV_MAP['3x3']: return 3.0
        if fov_idx == FOV_MAP['6x6']: return 6.0
        if fov_idx == FOV_MAP['9x9']: return 9.0
        if fov_idx == FOV_MAP['12x12']: return 12.0
        return 6.0

    def _process_2d_image_strict(self, img_path, scan_width_mm):
        """Crop the central scan_width_mm square of a photograph (by its pixel spacing) and resize it."""
        default_img = torch.zeros((3, self.resolution, self.resolution), dtype=torch.float32)
        default_mask = torch.zeros((1, self.resolution, self.resolution), dtype=torch.float32)

        if img_path is None or str(img_path) == 'nan' or not os.path.exists(img_path):
            return default_img, default_mask, 0

        try:
            ds_ir = pydicom.dcmread(img_path)
            pixel = ds_ir.pixel_array.astype(np.float32)
            pixel = (pixel - pixel.min()) / (pixel.max() - pixel.min() + 1e-5) * 255.0
            pixel = pixel.astype(np.uint8)
            if pixel.ndim == 2 or pixel.shape[2] == 1:
                pixel = cv2.cvtColor(pixel, cv2.COLOR_GRAY2RGB)

            spacing_x = None
            spacing_y = None
            if hasattr(ds_ir, 'PixelSpacing'):
                spacing_y = float(ds_ir.PixelSpacing[0])
                spacing_x = float(ds_ir.PixelSpacing[1])
            elif hasattr(ds_ir, 'ImagerPixelSpacing'):
                spacing_y = float(ds_ir.ImagerPixelSpacing[0])
                spacing_x = float(ds_ir.ImagerPixelSpacing[1])
            if spacing_x is None:
                spacing_x, spacing_y = 0.0068, 0.0068

            box_w_px = scan_width_mm / spacing_x
            box_h_px = scan_width_mm / spacing_y

            h, w = ds_ir.Rows, ds_ir.Columns
            center_x, center_y = w / 2.0, h / 2.0
            start_x, end_x = center_x - box_w_px / 2.0, center_x + box_w_px / 2.0
            start_y, end_y = center_y - box_h_px / 2.0, center_y + box_h_px / 2.0

            src_pts = np.float32([[start_x, start_y], [end_x, start_y], [end_x, end_y], [start_x, end_y]])
            w_out, h_out = self.resolution, self.resolution
            dst_pts = np.float32([[0, 0], [w_out, 0], [w_out, h_out], [0, h_out]])
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)

            warped_img = cv2.warpPerspective(
                pixel, M, (w_out, h_out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            mask_src = np.ones((h, w), dtype=np.uint8) * 255
            warped_mask = cv2.warpPerspective(
                mask_src, M, (w_out, h_out), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

            img_tensor = torch.from_numpy(warped_img).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(warped_mask).float().unsqueeze(0) / 255.0
            return img_tensor, mask_tensor, 1

        except Exception as e:
            print(f"Error processing 2D image {img_path}: {e}")
            return default_img, default_mask, 0

    def _get_text_prompt(self, raw_text, rng_seed, data_type):
        if pd.isna(raw_text) or str(raw_text).strip() == "":
            return ""

        clean_text = str(raw_text).strip().lower()
        if clean_text == 'healthy':
            local_rng = random.Random(rng_seed)
            if local_rng.random() < 0.5:
                return f"A healthy {data_type} volume."
            return f"A normal {data_type} volume."
        elif clean_text == 'pre_diabetes_lifestyle_controlled':
            return f"An {data_type} volume of a patient with pre-diabetes (lifestyle controlled)."
        elif clean_text == 'oral_medication_and_or_non_insulin_injectable_medication_controlled':
            return f"An {data_type} volume of a patient with diabetes controlled by oral or non-insulin medication."
        elif clean_text == 'insulin_dependent':
            return f"An {data_type} volume of a patient with insulin-dependent diabetes."
        return f"An {data_type} volume of a patient with {clean_text.replace('_', ' ')}."

    def _full_path(self, rel_path):
        if rel_path and str(rel_path) != 'nan':
            return os.path.join(self.base_path, str(rel_path).lstrip('/'))
        return None

    def _load(self, idx):
        rel_path, data_type, ir_rel_path, meta_indices, df_idx, cond_ir_rel_path = self.samples[idx]
        dcm_path = os.path.join(self.base_path, rel_path.lstrip('/'))

        text_condition = ""
        if self.use_text:
            p_id = str(self.df.loc[df_idx].get('participant_id', ''))
            raw_text = self.participant_metadata.get(p_id, "")
            current_seed = self.seed + idx + (self.epoch * 1000000)
            text_condition = self._get_text_prompt(raw_text, current_seed, data_type)

        full_ir_path = self._full_path(ir_rel_path)
        full_cond_ir_path = self._full_path(cond_ir_rel_path)
        scan_mm = self._get_scan_width_mm(meta_indices[1])

        if data_type == 'OCTA':
            # img_2d: the en-face projection (target of the cross-dimensional term)
            # cond_img_2d: the photograph (the paired view generated with the volume)
            img_2d, has_2d = read_2d_dicom(full_ir_path, self.resolution)
            has_2d_flag = 1 if has_2d else 0
            mask_2d = torch.ones((1, self.resolution, self.resolution), dtype=torch.float32)
            cond_img_2d, _, _ = self._process_2d_image_strict(full_cond_ir_path, scan_mm)
            is_cfp = full_cond_ir_path and ('Color' in full_cond_ir_path or 'cfp' in full_cond_ir_path)
        else:
            img_2d, mask_2d, has_2d_flag = self._process_2d_image_strict(full_ir_path, scan_mm)
            is_cfp = full_ir_path and ('Color' in full_ir_path or 'cfp' in full_ir_path)
            cond_img_2d = img_2d
        cond_img_2d_mod = torch.tensor(3 if is_cfp else 2, dtype=torch.long)   # 3 = CFP, 2 = IR

        try:
            pixel_data = pydicom.dcmread(dcm_path).pixel_array
            if pixel_data.shape[0] != self.target_depth:
                pixel_data = resize_depth_linear(pixel_data, self.target_depth)

            vol_tensor = torch.from_numpy(pixel_data).float().unsqueeze(1)
            v_min, v_max = vol_tensor.min(), vol_tensor.max()
            if v_max > v_min:
                vol_tensor = (vol_tensor - v_min) / (v_max - v_min)
            vol_tensor = self.transform(vol_tensor).permute(1, 0, 2, 3)   # [1, 240, H, W] in [0, 1]
        except Exception as e:
            print(f"Error reading {dcm_path}: {e}")
            return None

        extra_labels = torch.tensor(meta_indices, dtype=torch.long)
        return vol_tensor, data_type, img_2d, mask_2d, has_2d_flag, extra_labels, text_condition, cond_img_2d, cond_img_2d_mod

    def __getitem__(self, idx):
        loaded = self._load(idx)
        if self.samples[idx][0] in self.exclude or loaded is None:
            return self.__getitem__((idx + 1) % len(self))
        image, data_type, img_2d, mask_2d, has_2d_flag, extra_labels, text_condition, cond_img_2d, cond_img_2d_mod = loaded

        is_octa = (str(data_type).upper() == 'OCTA')
        if is_corrupted_volume(image, is_octa=is_octa, is_test=self.is_test):
            return self.__getitem__((idx + 1) % len(self))

        sample = finalize_volume_sample(
            image, img_2d, mask_2d, has_2d_flag, label=1 if is_octa else 0, extra_labels=extra_labels,
            text_condition=text_condition if self.use_text else "",
            cond_2d_img=[cond_img_2d], cond_2d_img_mod=[cond_img_2d_mod],
            is_octa=is_octa, seed=self.seed + idx + (self.epoch * 1000000),
            resolution=self.resolution, is_test=self.is_test,
        )
        if sample is None:
            return self.__getitem__((idx + 1) % len(self))
        return sample
