#!/usr/bin/env python3
"""
Visualize strict Z = f * H / h patch augmentation.
Usage:
    python tools/visualize_strict_z_aug.py --root_dir /path/to/kitti/root --split train --out_dir /tmp/aug_viz --num 20

Saves original and augmented images with drawn 2D bbox for each successful augmentation.
"""
import os, sys
# ensure repo root is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import random
import cv2
import numpy as np
from PIL import Image

from lib.datasets.kitti.kitti_dataset import KITTI_Dataset
from lib.datasets.kitti.kitti_utils import Object3d


def draw_bbox(img_bgr, bbox, color=(0, 255, 0), thickness=2):
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, thickness)


def save_img(path, img_bgr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img_bgr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root_dir', required=True, help='KITTI root directory (training/test structure expected)')
    p.add_argument('--split', default='train', choices=['train','val','trainval','test'])
    p.add_argument('--out_dir', required=True)
    p.add_argument('--num', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--z_check_tol', type=float, default=0.01, help='relative tolerance for Eq.3 check (e.g., 0.01 for 1%); set to 0 for exact match')
    p.add_argument('--depth_min', type=float, default=0.0)
    p.add_argument('--depth_max', type=float, default=60.0)
    args = p.parse_args()

    random.seed(args.seed)

    cfg = {'root_dir': args.root_dir}
    ds = KITTI_Dataset(args.split, cfg)

    # Set default camera height for paper-mode when per-calibration Ycam is missing
    for cls_name, aug in ds.patch_augmentors.items():
        try:
            aug.default_Ycam = 1.65
        except Exception:
            pass

    if not ds.patch_augmentors:
        print('No patch augmentors configured (data_augmentation disabled). Exiting.')
        return

    # sample indices
    all_indices = [int(x) for x in ds.idx_list]
    sel = random.sample(all_indices, min(args.num, len(all_indices)))

    for idx in sel:
        print(f'Processing {idx:06d}...')
        img_pil = ds.get_image(idx)
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        calib = ds.get_calib(idx)

        # save original
        orig_path = os.path.join(args.out_dir, f'{idx:06d}_orig.png')
        save_img(orig_path, img_bgr)

        # perform augmentation for each patch class and save result(s)
        for cls in ds.patch_classes:
            augmentor = ds.patch_augmentors.get(cls)
            if augmentor is None:
                continue

            # call augmentor with strict equation
            augmented_img_bgr, success, new_label = augmentor.augment_image_with_labels(
                image=img_bgr.copy(), scene_id=f'{idx:06d}', target_P2_or_calib=calib,
                paper_mode=True, z_check_tol=args.z_check_tol, depth_range=(args.depth_min, args.depth_max)
            )

            # if resample requested, try up to 5 other scenes (mirrors dataset behavior)
            if not success and isinstance(new_label, dict) and new_label.get('resample_target'):
                resampled = False
                for _ in range(5):
                    cand = int(random.choice([x for x in ds.idx_list if int(x) != idx]))
                    cand_img = ds.get_image(cand)
                    cand_bgr = cv2.cvtColor(np.array(cand_img), cv2.COLOR_RGB2BGR)
                    cand_calib = ds.get_calib(cand)
                    cand_objs = ds.get_label(cand)
                    cand_existing_bboxes = [o.box2d.tolist() for o in cand_objs if o.cls_type in ds.writelist]

                    augmented_img_bgr, success2, new_label2 = augmentor.augment_image_with_labels(
                        image=cand_bgr, scene_id=f'{cand:06d}', target_P2_or_calib=cand_calib,
                        existing_bboxes=cand_existing_bboxes, paper_mode=True, z_check_tol=args.z_check_tol, depth_range=(args.depth_min, args.depth_max)
                    )
                    if success2:
                        # save augmented candidate
                        out_path = os.path.join(args.out_dir, f'{idx:06d}_{cls}_resampled_from_{cand:06d}.png')
                        save_img(out_path, augmented_img_bgr)
                        # draw bbox on a copy for clarity
                        if new_label2 and 'bbox' in new_label2:
                            vis = augmented_img_bgr.copy()
                            draw_bbox(vis, new_label2['bbox'], color=(0, 255, 0))
                            vis_path = os.path.join(args.out_dir, f'{idx:06d}_{cls}_resampled_from_{cand:06d}_bbox.png')
                            save_img(vis_path, vis)
                        resampled = True
                        break
                if not resampled:
                    print(f'  [{cls}] resample attempts failed for index {idx:06d}.')
                    # Print tried_samples for debugging if present in initial augment call
                    tried = None
                    if isinstance(new_label, dict):
                        tried = new_label.get('tried_samples')
                    if tried:
                        print('    tried_samples (initial):')
                        for t in tried:
                            print(f"      Z_hat={t.get('Z_hat'):.3f}, z_calc={t.get('z_calc'):.3f}, h_hat={t.get('h_hat'):.2f}, h_expected={t.get('h_expected'):.2f}, h_ratio={t.get('h_ratio'):.3f}, rel_err={t.get('rel_err'):.3f}, X_hat={t.get('X_hat'):.3f}, v_src={t.get('v_src')}, vh_src={t.get('vh_src')}, v_hat={t.get('v_hat')}, v_proj_tgt={t.get('v_proj_tgt')}")
                    continue
                else:
                    continue

            if success and new_label and 'bbox' in new_label:
                out_path = os.path.join(args.out_dir, f'{idx:06d}_{cls}_aug.png')
                save_img(out_path, augmented_img_bgr)

                # draw bbox overlay
                vis = augmented_img_bgr.copy()
                draw_bbox(vis, new_label['bbox'], color=(0, 255, 0))
                vis_path = os.path.join(args.out_dir, f'{idx:06d}_{cls}_aug_bbox.png')
                save_img(vis_path, vis)
                print(f'  [{cls}] augmentation saved for {idx:06d}')
            else:
                print(f'  [{cls}] no augmentation for {idx:06d}')

    print('Done. Check', args.out_dir)

if __name__ == '__main__':
    main()
