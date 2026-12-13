
import csv, io, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, r'C:\Users\wzh\Desktop\cs5489\CS5489')
from error_analysis.src import ARCHIVE_PATH, REPO_ROOT
from error_analysis.src.features import compute_image_descriptors, compute_dhash64, valid_colours, jpeg_evidence
from error_analysis.src.metrics import decode_rle, compute_mask_geometry

csv.field_size_limit(20_000_000)
_Z = None
_TR_PATHS = None
_PUB_PATHS = None
_TR_ROWS = None
_PUB_ROWS = None

def init_worker():
    global _Z, _TR_PATHS, _PUB_PATHS, _TR_ROWS, _PUB_ROWS
    valid_colours()
    _Z = zipfile.ZipFile(ARCHIVE_PATH)
    files = [n for n in _Z.namelist() if not n.startswith('__MACOSX/')]
    _TR_PATHS = {Path(n).stem: n for n in files if '/train/images/' in n and n.endswith('.webp')}
    _PUB_PATHS = {Path(n).stem: n for n in files if '/test/images/' in n and n.endswith('.webp')}
    with io.TextIOWrapper(_Z.open([n for n in files if Path(n).name == 'train.csv'][0]), encoding='utf-8-sig') as f:
        _TR_ROWS = {r['ID']: r for r in csv.DictReader(f)}
    with io.TextIOWrapper(_Z.open([n for n in files if Path(n).name == 'test.csv'][0]), encoding='utf-8-sig') as f:
        _PUB_ROWS = {r['ID']: r for r in csv.DictReader(f)}

def process_item(item):
    img_id, split = item
    is_pub = (split == 'public')
    row = _PUB_ROWS[img_id] if is_pub else _TR_ROWS[img_id]
    path = _PUB_PATHS[img_id] if is_pub else _TR_PATHS[img_id]
    h, w = int(row['height']), int(row['width'])
    with Image.open(io.BytesIO(_Z.read(path))) as im:
        rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
    ev = jpeg_evidence(rgb)
    gt = None if is_pub else decode_rle(row['annotation'], h, w)
    desc = compute_image_descriptors(rgb, gt_mask=gt, evidence=ev)
    dhash = compute_dhash64(rgb)
    out = {
        'ID': img_id,
        'split': split,
        'height': h,
        'width': w,
        'megapixels': (h * w) / 1e6,
        'aspect_ratio': w / h,
        'is_nonsquare': int(h != w),
        'dhash64': f'{dhash:016x}',
    }
    if gt is not None:
        gt_area = int(np.count_nonzero(gt))
        geom = compute_mask_geometry(gt, downsample_max=512)
        out['empty_mask'] = int(gt_area == 0)
        out['area_ratio'] = gt_area / (h * w)
        out['gt_cc_count'] = geom['cc_count']
        out['gt_hole_count'] = geom['hole_count']
        out['gt_boundary_complexity'] = geom['boundary_complexity']
        out['gt_isoperimetric'] = geom['isoperimetric']
        out['gt_bbox_fill_ratio'] = geom['bbox_fill_ratio']
    else:
        out['empty_mask'] = np.nan
        out['area_ratio'] = np.nan
        out['gt_cc_count'] = np.nan
        out['gt_hole_count'] = np.nan
        out['gt_boundary_complexity'] = np.nan
        out['gt_isoperimetric'] = np.nan
        out['gt_bbox_fill_ratio'] = np.nan
    out.update(desc)
    return out
