"""Image sets for 2D-to-2D training and generation.

A table (CSV or TSV) with one row per image:
  set_id    required. Images with the same set_id are co-registered views of the same retinal region at the same field of
            view (registration and cropping are up to you; images are resized to 256 x 256)
  path      required. Image file, relative to --image-root (any format PIL reads; grey images are repeated to RGB)
  modality  required. A modality name of data.common.MODALITY_TO_INT (cfp, ir, faf, octa_enface, ...) or a new one
  device, manufacturer, laterality (R / L), fov (3x3 / 6x6 / 12x12 / unk), location (Macula / Optic Disc / ...)   optional
  view      optional. Images of one set with the same (modality, device, view) are alternatives: one of them is used per sample
  split     optional (train / val / test; default train)
Labels the pre-trained tables do not have map to 'unk', unless --new-label gives them a row of their own (copied from an
existing label): e.g. "device:Aurora=unk" or "modality:octa_enface_L2=octa_enface".

Sampling (one training sample = one set): a set (uniformly, or first a value of --balance-by uniformly and then a set with it),
every image type of the set, in random order. The number of conditions c is drawn from 1..n-1 with P(c) proportional to 2^-(c-1)
(fewer conditions more often, so one image generating many is learnt as well as many generating one); images of an
--always-cond label are always conditions, and the other conditions are drawn with --cond-weight per label (default 1).
Labels are the image's modality and device names; patterns may use shell wildcards (e.g. "octa_enface*=0.3").
"""
import fnmatch
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data.common import DEVICE_MAP, FOV_MAP, LAT_MAP, LOC_MAP, MFR_MAP, MODALITY_TO_INT

MAPS = {'modality': MODALITY_TO_INT, 'laterality': LAT_MAP, 'fov': FOV_MAP, 'location': LOC_MAP, 'manufacturer': MFR_MAP,
        'device': DEVICE_MAP}
DIMS = {'modality': 14, 'laterality': 3, 'fov': 5, 'location': 4, 'manufacturer': 4, 'device': 5, 'type': 3}   # pre-trained tables
COLUMNS = ('modality', 'laterality', 'fov', 'location', 'manufacturer', 'device')


class Labels:
    """Label name -> table row, including the new rows of --new-label (appended after the pre-trained ones)."""

    def __init__(self, new_labels=()):
        self.maps = {k: dict(v) for k, v in MAPS.items()}
        self.dims = dict(DIMS)
        self.new_rows = {k: [] for k in MAPS}                          # source row of each new label, in order
        for spec in new_labels:                                        # "table:name=source"
            table, rest = spec.split(':', 1)
            name, src = rest.split('=', 1)
            if name not in self.maps[table]:
                self.maps[table][name] = self.dims[table] + len(self.new_rows[table])
                self.new_rows[table].append(self.maps[table][src])
        for k in MAPS:
            self.dims[k] += len(self.new_rows[k])

    def index(self, table, value):
        if table == 'modality':
            if value not in self.maps['modality']:
                raise KeyError(f'unknown modality {value!r}: add it with --new-label modality:{value}=<existing modality>')
            return self.maps['modality'][value]
        if not isinstance(value, str) or value not in self.maps[table]:
            return self.maps[table].get('unk', self.dims[table])
        return self.maps[table][value]

    def null(self):
        return [self.dims[k] for k in ('modality', 'laterality', 'fov', 'location', 'manufacturer', 'device')] + [self.dims['type'], 0., 0., 1.]

    def meta(self, row):
        """[modality, laterality, FOV, location, manufacturer, device, data type 2D, is_cropped 0, start 0, end 1]"""
        return [self.index(k, row.get(k)) for k in COLUMNS] + [2, 0., 0., 1.]


def read_table(path, split=None):
    t = pd.read_csv(path, sep='\t' if path.endswith('.tsv') else ',')
    for c in ('set_id', 'path', 'modality'):
        if c not in t.columns:
            raise ValueError(f'{path}: column {c!r} is required')
    if 'split' not in t.columns:
        t['split'] = 'train'
    t['set_id'] = t['set_id'].astype(str)
    t['type'] = t['modality'].astype(str) + '|' + t.get('device', pd.Series('', index=t.index)).fillna('').astype(str) + '|' \
        + t.get('view', pd.Series('', index=t.index)).fillna('').astype(str)
    return t[t.split == split].reset_index(drop=True) if split else t


def load_image(path, size=256):
    im = Image.open(path)
    im = im.convert('RGB')
    if im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def _matches(labels, pattern):
    return any(fnmatch.fnmatchcase(l, pattern) for l in labels)


def condition_mask(rng, labels_of, cond_weight, always_cond):
    """labels_of: per image, the set of its label names. cond_weight: {pattern: weight}; always_cond: patterns.
    Returns observed (True = condition) per image, or None when no valid split exists."""
    n = len(labels_of)
    fixed = [i for i, ls in enumerate(labels_of) if any(_matches(ls, p) for p in always_cond)]
    free = [i for i in range(n) if i not in fixed]
    cs = np.arange(max(1, len(fixed)), n)
    if not free or len(cs) == 0:
        return None
    w = 2.0 ** -(cs - 1)
    c = int(rng.choice(cs, p=w / w.sum()))
    pw = np.array([min([w for p, w in cond_weight.items() if _matches(labels_of[i], p)] or [1.0]) for i in free])
    cond = set(fixed) | set(rng.choice(free, c - len(fixed), replace=False, p=pw / pw.sum()).tolist())
    return [i in cond for i in range(n)]


class SetSampler:
    def __init__(self, table, labels, image_root, cond_weight=None, always_cond=(), balance_by=None):
        self.t, self.labels, self.root = table, labels, image_root
        self.cond_weight, self.always_cond = dict(cond_weight or {}), set(always_cond)
        self.sets = {}
        for sid, g in table.groupby('set_id'):
            types = {tp: list(gg.index) for tp, gg in g.groupby('type')}
            if len(types) >= 2:
                self.sets[sid] = types
        if not self.sets:
            raise ValueError('no set with at least two image types')
        self.ids = sorted(self.sets)
        self.groups = None
        if balance_by:
            first = table.groupby('set_id')[balance_by].first()
            self.groups = {}
            for sid in self.ids:
                self.groups.setdefault(first[sid], []).append(sid)
            self.group_keys = sorted(self.groups, key=str)
        self.max_n = max(len(v) for v in self.sets.values())

    def draw(self, rng):
        if self.groups:
            ids = self.groups[self.group_keys[rng.integers(len(self.group_keys))]]
            sid = ids[rng.integers(len(ids))]
        else:
            sid = self.ids[rng.integers(len(self.ids))]
        types = sorted(self.sets[sid])
        rng.shuffle(types)
        rows = [self.sets[sid][tp][rng.integers(len(self.sets[sid][tp]))] for tp in types]
        labels_of = [{str(self.t.at[r, k]) for k in ('modality', 'device') if k in self.t.columns and isinstance(self.t.at[r, k], str)}
                     for r in rows]
        obs = condition_mask(rng, labels_of, self.cond_weight, self.always_cond)
        return (sid, rows, obs) if obs is not None else self.draw(rng)

    def collate(self, items):
        """[(set_id, rows, observed)] -> uint8 images [B, n, 256, 256, 3], valid, observed, meta [B, n, 10] (padded)."""
        B, n = len(items), max(len(it[1]) for it in items)
        img = np.zeros((B, n, 256, 256, 3), np.uint8)
        valid = np.zeros((B, n), bool)
        obs = np.ones((B, n), bool)
        meta = np.tile(np.asarray(self.labels.null(), np.float32), (B, n, 1))
        for b, (_, rows, ob) in enumerate(items):
            for j, (r, o) in enumerate(zip(rows, ob)):
                row = self.t.loc[r]
                img[b, j] = load_image(os.path.join(self.root, row['path']))
                valid[b, j], obs[b, j] = True, o
                meta[b, j] = self.labels.meta(row)
        return dict(img=torch.from_numpy(img), valid=torch.from_numpy(valid), observed=torch.from_numpy(obs), meta=torch.from_numpy(meta))


class Batches(torch.utils.data.IterableDataset):
    """Endless batches: GROUP x batch_size samples drawn, sorted by set size and cut into batches (less padding; every sample
    is used, so the sampling probabilities are unchanged)."""

    def __init__(self, sampler, batch_size, seed, group=4):
        self.s, self.bs, self.seed, self.group = sampler, batch_size, seed, group

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        while True:
            items = sorted((self.s.draw(rng) for _ in range(self.group * self.bs)), key=lambda it: len(it[1]))
            for k in rng.permutation(self.group):
                yield self.s.collate(items[k * self.bs:(k + 1) * self.bs])
