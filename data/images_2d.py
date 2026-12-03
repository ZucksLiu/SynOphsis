"""2D ophthalmic images (OCT B-scans, IR, CFP, FA, ICGA, FAF, OCTA en face, ...).

CSV columns:
  image_path        image file (PNG/JPEG/... or DICOM), absolute or relative to --data-root-2d
  modality          one of the raw names in RAW_TO_MODALITY (e.g. OCT, IR, cfp, FA, ICGA, BAF, octa_enface_1)
  laterality        'R' / 'L' (optional)
  fov               e.g. '6x6' (optional)
  anatomic_region   'Macula' / 'Optic Disc' / 'Wide' (optional)
  manufacturer      e.g. 'Heidelberg', 'Topcon', 'Zeiss' (optional)
  device            e.g. 'Spectralis', 'Maestro2', 'Triton', 'Cirrus' (optional)
  text              diagnosis text for the prompt, or 'healthy' (optional)
"""
import os
import random

import pandas as pd
import pydicom
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from data.common import DEVICE_MAP, FOV_MAP, LAT_MAP, LOC_MAP, MFR_MAP, MODALITY_TO_INT, read_csv_fast

RAW_TO_MODALITY = {
    'OCT': 'oct', 'oct': 'oct', 'OCTA': 'octa', 'octa_enface_1': 'octa_enface',
    'octa_enface_2': 'octa_enface', 'octa_enface_3': 'octa_enface', 'octa_enface_4': 'octa_enface',
    'IR': 'ir', 'ir': 'ir', 'IRAF': 'ir', 'RF': 'ir', 'cfp': 'cfp', 'MColor': 'cfp',
    'ffa': 'ffa', 'FA': 'ffa', 'faf': 'faf', 'BAF': 'faf', 'icga': 'icga',
    'ICGA': 'icga', 'as_oct': 'as_oct', 'Cornea': 'as_oct',
    'external_eye': 'external', 'External Eye': 'external', 'Iris': 'external',
    'slit_lamp': 'slit_lamp', 'mri': 'mri', 'us': 'us', 'BR': 'br'
}

PROMPT_NAMES = {
    'oct': 'OCT B-scan', 'OCT': 'OCT B-scan',
    'octa': 'OCTA B-scan', 'OCTA': 'OCTA B-scan',
    'octa_enface': 'OCTA en face image', 'octa_enface_1': 'OCTA en face image',
    'octa_enface_2': 'OCTA en face image', 'octa_enface_3': 'OCTA en face image', 'octa_enface_4': 'OCTA en face image',
    'ir': 'infrared reflectance image', 'IR': 'infrared reflectance image', 'IRAF': 'infrared reflectance image', 'RF': 'infrared reflectance image',
    'cfp': 'color fundus photograph', 'MColor': 'color fundus photograph', 'CFP': 'color fundus photograph',
    'ffa': 'fluorescein angiography image', 'FA': 'fluorescein angiography image',
    'icga': 'indocyanine green angiography image', 'ICGA': 'indocyanine green angiography image',
    'as_oct': 'anterior segment OCT image', 'Cornea': 'anterior segment OCT image', 'AS_OCT': 'anterior segment OCT image',
    'external': 'external eye photograph', 'external_eye': 'external eye photograph', 'External Eye': 'external eye photograph', 'Iris': 'external eye photograph',
    'slit_lamp': 'slit lamp photograph', 'Slit_Lamp': 'slit lamp photograph',
    'mri': 'MRI scan', 'MRI': 'MRI scan',
    'us': 'ultrasound image', 'US': 'ultrasound image',
    'faf': 'fundus autofluorescence image', 'BAF': 'fundus autofluorescence image', 'FAF': 'fundus autofluorescence image'
}


def get_2d_text_prompt(raw_text, raw_modality, rng_seed):
    if pd.isna(raw_text) or str(raw_text).strip().lower() in ["", "nan", "[]"]:
        return ""

    clean_text = str(raw_text).strip()
    mod_name = PROMPT_NAMES.get(str(raw_modality), f"{raw_modality} image")

    vowels = ('a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U')
    vowel_sound_acronyms = ('OCT', 'OCTA', 'MRI', 'FA', 'ICGA', 'IR', 'IRAF', 'US', 'AS_OCT', 'FAF')
    if mod_name.startswith(vowels) or any(mod_name.startswith(acro) for acro in vowel_sound_acronyms):
        article = "An"
    else:
        article = "A"

    if clean_text.lower() == 'healthy':
        local_rng = random.Random(rng_seed)
        adj = "healthy" if local_rng.random() < 0.5 else "normal"
        return f"{article} {adj} {mod_name}."

    return f"{article} {mod_name} of a patient with {clean_text}."


class Images2DDataset(Dataset):
    def __init__(self, csv_path, data_root=None, resolution=256, seed=0, use_text=False, exclude=None):
        self.df = read_csv_fast(csv_path)
        self.data_root = data_root
        self.resolution = resolution
        self.seed = seed
        self.epoch = 0
        self.use_text = use_text
        self.exclude = exclude or set()

        # OCT-like images are resized to a square; photographs are resized on the short side and centre-cropped.
        self.transform_crop = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.PILToTensor(),
        ])
        self.transform_square = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.PILToTensor(),
        ])
        print(f"2D dataset: {len(self.df)} images, {len(self.exclude)} excluded paths.")

    def __len__(self):
        return len(self.df)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _path(self, image_path):
        image_path = str(image_path)
        if self.data_root and not os.path.isabs(image_path):
            return os.path.join(self.data_root, image_path)
        return image_path

    @staticmethod
    def check_bad_image(img_tensor, clean_name):
        float_img = img_tensor.float()
        mean_val = float_img.mean()
        std_val = float_img.std()

        if mean_val < 5.0:
            return True
        if clean_name == 'cfp':
            return bool(mean_val > 252.0)
        if std_val > 95.0:
            return True
        if std_val > 75.0 and (40.0 < mean_val < 150.0):
            return True
        return False

    @staticmethod
    def fix_cfp_color(img_tensor, clean_name):
        """Swap BGR-stored colour fundus photographs to RGB."""
        if clean_name == 'cfp':
            r_mean = img_tensor[0].float().mean()
            b_mean = img_tensor[2].float().mean()
            if b_mean > r_mean * 1.2:
                img_tensor = img_tensor[[2, 1, 0], :, :]
        return img_tensor

    def _read(self, idx):
        row = self.df.iloc[idx]
        extra_labels = torch.tensor([
            LAT_MAP.get(str(row.get('laterality', 'unk')).strip(), LAT_MAP['unk']),
            FOV_MAP.get(str(row.get('fov', 'unk')).strip(), FOV_MAP['unk']),
            LOC_MAP.get(str(row.get('anatomic_region', 'unk')).strip(), LOC_MAP['unk']),
            MFR_MAP.get(str(row.get('manufacturer', 'unk')).strip(), MFR_MAP['unk']),
            DEVICE_MAP.get(str(row.get('device', 'unk')).strip(), DEVICE_MAP['unk']),
        ], dtype=torch.long)

        image_path = self._path(row['image_path'])
        try:
            if image_path.endswith('.dcm'):
                image = Image.fromarray(pydicom.dcmread(image_path).pixel_array).convert('RGB')
            else:
                image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None

        text_condition = ""
        if self.use_text:
            current_seed = self.seed + idx + (self.epoch * 1000000)
            text_condition = get_2d_text_prompt(row.get('text', ''), row.get('modality', 'unk'), current_seed)
        return image, extra_labels, text_condition

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if str(row['image_path']) in self.exclude:
            return self.__getitem__((idx + 1) % len(self))

        loaded = self._read(idx)
        if loaded is None:
            return self.__getitem__((idx + 1) % len(self))
        raw_image, extra_labels, text_condition = loaded

        clean_name = RAW_TO_MODALITY.get(str(row['modality']), 'others')
        label_int = MODALITY_TO_INT.get(clean_name, 0)

        if self.check_bad_image(transforms.functional.pil_to_tensor(raw_image).float(), clean_name):
            return self.__getitem__((idx + 1) % len(self))

        if clean_name in ['oct', 'octa', 'as_oct']:
            image = self.transform_square(raw_image)
        else:
            image = self.transform_crop(raw_image)

        if self.check_bad_image(image, clean_name):
            return self.__getitem__((idx + 1) % len(self))

        image = self.fix_cfp_color(image, clean_name)

        lat_size = self.resolution // 8
        return {
            'image': image,
            'features': torch.zeros((4, lat_size, lat_size), dtype=torch.float32),
            'label': torch.tensor(label_int, dtype=torch.long),
            'extra_labels': extra_labels,
            'text_condition': text_condition if self.use_text else "",
            'cond_2d_img': [None],
            'cond_2d_img_mod': [None],
        }
