"""The mixed 2D / thin / thick training set, its collate function and the per-step modality sampler."""
import logging
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from data.common import load_exclude_list
from data.images_2d import Images2DDataset
from data.thick_aireadi import AIREADIDataset
from data.thin_oct import ThinOCTDataset

logger = logging.getLogger(__name__)


class OphthalmicUnifiedDataset(Dataset):
    """
    Concatenation of the thick (AI-READI), thin (OCT) and 2D datasets that are given.
    Every item carries a 10-dim metadata label:
    [modality, laterality, FOV, location, manufacturer, device, data type, is_cropped, start, end].
    """
    def __init__(self,
                 csv_path_thick_aireadi=None, base_path_thick_aireadi=None,
                 csv_path_3d=None, base_path=None,
                 csv_path_2d=None, data_root_2d=None,
                 resolution=256, seed=42, exclude_csv=None, use_text=False, is_test=False):

        self.datasets = []
        self.dataset_types = []   # 'thick', '3d' (thin), '2d'
        self.resolution = resolution
        self.use_text = use_text
        self.is_test = is_test
        exclude = load_exclude_list(exclude_csv)

        if csv_path_thick_aireadi:
            self.datasets.append(AIREADIDataset(
                tsv_path=csv_path_thick_aireadi, base_path=base_path_thick_aireadi, resolution=resolution,
                seed=seed, use_text=use_text, exclude=exclude, is_test=is_test
            ))
            self.dataset_types.append('thick')

        if csv_path_3d:
            self.datasets.append(ThinOCTDataset(
                csv_path=csv_path_3d, base_path=base_path, resolution=resolution,
                seed=seed, use_text=use_text, exclude=exclude, is_test=is_test
            ))
            self.dataset_types.append('3d')

        if csv_path_2d:
            self.datasets.append(Images2DDataset(
                csv_path=csv_path_2d, data_root=data_root_2d, resolution=resolution,
                seed=seed, use_text=use_text, exclude=exclude
            ))
            self.dataset_types.append('2d')

        if not self.datasets:
            raise ValueError("No dataset given: pass at least one of the thick, thin and 2D tables.")

        self.lens = [len(ds) for ds in self.datasets]
        self.cumulative_lens = np.cumsum(self.lens).tolist()
        self.type_to_int = {'thick': 0, '3d': 1, '2d': 2}
        print(f"Unified dataset: {dict(zip(self.dataset_types, self.lens))}")

    def __len__(self):
        return self.cumulative_lens[-1]

    def set_epoch(self, epoch):
        for ds in self.datasets:
            ds.set_epoch(epoch)

    def __getitem__(self, idx):
        dataset_idx = 0
        for i, cum_len in enumerate(self.cumulative_lens):
            if idx < cum_len:
                dataset_idx = i
                break
        local_idx = idx if dataset_idx == 0 else idx - self.cumulative_lens[dataset_idx - 1]

        output = self.datasets[dataset_idx][local_idx]
        dtype = self.dataset_types[dataset_idx]
        type_cond = torch.tensor([float(self.type_to_int[dtype])], dtype=torch.float32)
        text_condition = output.get('text_condition', "")

        if dtype == '2d':
            raw_image = output['image']
            features = output['features']
            label = output['label']
            extra_labels = output['extra_labels']
            img_2d = raw_image
            has_2d_flag = torch.tensor(1, dtype=torch.long)
            mask_2d = torch.ones((1, self.resolution, self.resolution), dtype=torch.float32)
            crop_mask = torch.tensor([1.0], dtype=torch.float32)
            crop_info = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
            is_3d = False
            is_thick = False
            if features.ndim == 3:
                features = features.unsqueeze(1)
            cond_2d_img = [None]
            cond_2d_img_mod = [None]
        else:
            raw_image = output['raw_image']
            features = output['features']
            img_2d = output.get('img_2d')
            mask_2d = output.get('mask_2d')
            has_2d_flag = output.get('has_2d_flag')
            label = output['label']
            crop_mask = output.get('crop_mask')
            extra_labels = output['extra_labels']
            crop_info = output.get('crop_info')
            is_3d = True
            is_thick = (dtype == 'thick')
            cond_2d_img = output.get('cond_2d_img', [img_2d])
            cond_2d_img_mod = output.get('cond_2d_img_mod', [torch.tensor(2, dtype=torch.long)])
            if img_2d is None or (has_2d_flag is not None and has_2d_flag == 0):
                cond_2d_img = [None] * len(cond_2d_img)
                cond_2d_img_mod = [None] * len(cond_2d_img_mod)

        if not isinstance(label, torch.Tensor):
            label = torch.tensor(label, dtype=torch.long)
        label_mod = label.unsqueeze(0) if label.ndim == 0 else label
        if not isinstance(extra_labels, torch.Tensor):
            extra_labels = torch.tensor(extra_labels, dtype=torch.long)

        final_label = torch.cat((label_mod, extra_labels, type_cond, crop_info), dim=0)

        return {
            'raw_image': raw_image,
            'features': features,
            'img_2d': img_2d,
            'mask_2d': mask_2d,
            'crop_mask': crop_mask,
            'has_2d_flag': has_2d_flag,
            'label': label,
            'is_3d': is_3d,
            'is_thick': is_thick,
            'final_label': final_label,
            'text_condition': text_condition,
            'use_text': self.use_text,
            'cond_2d_img': cond_2d_img,
            'cond_2d_img_mod': cond_2d_img_mod,
        }


def unified_collate_fn(batch):
    """Group a batch into the '3d_thick', '3d_thin' and '2d' buckets; an empty bucket has None fields."""
    has_text = bool(batch[0].get('use_text', False))

    buckets = {name: defaultdict(list) for name in ("3d_thick", "3d_thin", "2d")}
    for b in batch:
        if b['is_thick']:
            target = buckets["3d_thick"]
        elif b['is_3d']:
            target = buckets["3d_thin"]
        else:
            target = buckets["2d"]
        target["raw"].append(b['raw_image'])
        target["feat"].append(b['features'])
        target["img_2d"].append(b['img_2d'])
        target["has_2d"].append(b['has_2d_flag'])
        target["mask"].append(b['crop_mask'])
        target["label"].append(b['label'])
        target["meta_label"].append(b['final_label'])
        target["mask_2d"].append(b['mask_2d'])
        target["text"].append(b.get('text_condition', "") if has_text else None)
        target["cond_2d_img"].append(b.get('cond_2d_img', []))
        target["cond_2d_img_mod"].append(b.get('cond_2d_img_mod', []))

    def stack_or_none(items):
        if any(x is None for x in items):
            return None
        return torch.stack(items)

    def finalize_bucket(data):
        if len(data["raw"]) == 0:
            return {k: None for k in ('raw', 'features', 'img_2d', 'mask_2d', 'has_2d', 'label', 'mask',
                                      'meta_label', 'text', 'cond_2d_img', 'cond_2d_img_mod', 'cond_missing_mask')}

        # pad the latent depth to the longest item
        feat_list, mask_list = data["feat"], data["mask"]
        max_d = max(f.shape[1] for f in feat_list)
        padded_feats, final_masks = [], []
        for f, m in zip(feat_list, mask_list):
            pad_size = max_d - f.shape[1]
            padded_feats.append(F.pad(f, (0, 0, 0, 0, 0, pad_size)) if pad_size > 0 else f)
            if m is None:
                final_masks.append(None)
            else:
                final_masks.append(F.pad(m, (0, pad_size), value=0.0) if pad_size > 0 else m)

        # paired 2D views: one stacked tensor per slot, zeros (and a missing flag) where an item has none
        cond_2d_img_list, cond_2d_img_mod_list = data["cond_2d_img"], data["cond_2d_img_mod"]
        stacked_cond_imgs, stacked_cond_mods, cond_missing_mask = [], [], []
        max_conds = max(len(x) for x in cond_2d_img_list) if cond_2d_img_list else 0
        for i in range(max_conds):
            imgs_i = [x[i] if (x is not None and i < len(x)) else None for x in cond_2d_img_list]
            mods_i = [m[i] if (m is not None and i < len(m)) else None for m in cond_2d_img_mod_list]
            valid_img = next((x for x in imgs_i if x is not None), None)
            if valid_img is None:
                stacked_cond_imgs.append(None)
                stacked_cond_mods.append(None)
                cond_missing_mask.append(None)
            else:
                stacked_cond_imgs.append(torch.stack([x if x is not None else torch.zeros_like(valid_img) for x in imgs_i]))
                stacked_cond_mods.append(torch.stack([m if m is not None else torch.tensor(2, dtype=torch.long) for m in mods_i]))
                cond_missing_mask.append(torch.tensor([x is None for x in imgs_i], dtype=torch.bool))
        if not stacked_cond_imgs or all(x is None for x in stacked_cond_imgs):
            stacked_cond_imgs = stacked_cond_mods = cond_missing_mask = None

        return {
            'raw': torch.stack(data["raw"]),
            'features': torch.stack(padded_feats),
            'img_2d': stack_or_none(data["img_2d"]),
            'mask_2d': stack_or_none(data["mask_2d"]),
            'has_2d': stack_or_none(data["has_2d"]),
            'label': torch.stack(data["label"]),
            'mask': stack_or_none(final_masks),
            'meta_label': torch.stack(data["meta_label"]),
            'text': data["text"] if has_text else None,
            'cond_2d_img': stacked_cond_imgs,
            'cond_2d_img_mod': stacked_cond_mods,
            'cond_missing_mask': cond_missing_mask,
        }

    return {name: finalize_bucket(buckets[name]) for name in ("3d_thick", "3d_thin", "2d")}


class VariableBatchSampler(Sampler):
    """
    Each step draws one modality (thick, thin '3d' or '2d') with probability type_probs, then a batch of that
    modality: batch_size_3d volumes or batch_size_2d images. The modality draw is seeded by the epoch only, so
    every rank trains on the same modality at the same step; resume_skip_batches replays the draws to resume
    mid-epoch.
    """
    def __init__(self, dataset, batch_size_3d, batch_size_2d, num_replicas=1, rank=0, type_probs=None,
                 resume_skip_batches=0, resume_epoch=None):
        self.dataset = dataset
        self.batch_size_3d = batch_size_3d
        self.batch_size_2d = batch_size_2d
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.resume_skip_batches = int(max(0, resume_skip_batches))
        self.resume_epoch = resume_epoch

        self.type_to_indices = defaultdict(list)
        current_idx = 0
        for ds_type, ds_len in zip(dataset.dataset_types, dataset.lens):
            self.type_to_indices[ds_type].extend(range(current_idx, current_idx + ds_len))
            current_idx += ds_len

        self.unique_types = sorted(set(dataset.dataset_types))
        if type_probs is not None:
            if set(type_probs.keys()) != set(self.unique_types):
                raise ValueError(f"type_probs keys {sorted(type_probs)} do not match the dataset types {self.unique_types}")
            self.type_weights = torch.tensor([type_probs[t] for t in self.unique_types], dtype=torch.float32)
            self.type_weights = self.type_weights / self.type_weights.sum()
        else:
            self.type_weights = torch.ones(len(self.unique_types))

        total_len = len(dataset) // self.num_replicas
        expected_bs = 0.0
        for i, t in enumerate(self.unique_types):
            prob = self.type_weights[i].item()
            expected_bs += prob * (batch_size_2d if t == '2d' else batch_size_3d)
        self.num_batches = int(total_len / expected_bs)

        if rank == 0:
            logger.info(f"VariableBatchSampler: types {self.unique_types}, weights {self.type_weights.tolist()}, "
                        f"{self.num_batches} batches per epoch")

    def __iter__(self):
        g_type = torch.Generator()
        g_type.manual_seed(self.epoch * 10000)
        g_data = torch.Generator()
        g_data.manual_seed(self.epoch * 10000 + self.rank)

        should_skip = (self.resume_epoch is not None) and (self.epoch == self.resume_epoch) and (self.resume_skip_batches > 0)
        skip_batches = self.resume_skip_batches if should_skip else 0

        for _ in range(self.num_batches):
            type_idx = torch.multinomial(self.type_weights, 1, generator=g_type).item()
            chosen_type = self.unique_types[type_idx]
            curr_bs = self.batch_size_2d if chosen_type == '2d' else self.batch_size_3d

            indices_pool_all = self.type_to_indices[chosen_type]
            indices_pool = indices_pool_all[self.rank::self.num_replicas]
            # a type with fewer samples than ranks falls back to the full pool so all ranks stay in step
            if len(indices_pool) == 0:
                indices_pool = indices_pool_all
            if len(indices_pool) == 0:
                if skip_batches > 0:
                    skip_batches -= 1
                continue

            batch_indices_local = torch.randint(0, len(indices_pool), (curr_bs,), generator=g_data).tolist()
            if skip_batches > 0:
                skip_batches -= 1
                continue
            yield [indices_pool[i] for i in batch_indices_local]

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        self.epoch = epoch

    def set_resume_skip(self, resume_skip_batches=0, resume_epoch=None):
        self.resume_skip_batches = int(max(0, resume_skip_batches))
        self.resume_epoch = resume_epoch
