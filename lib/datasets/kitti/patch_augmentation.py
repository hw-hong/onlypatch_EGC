import os
import re
import cv2
import glob
import copy
import random
import numpy as np
from typing import Optional, Tuple, List, Dict
from pathlib import Path
from numpy.linalg import inv

# Import from kitti_utils
from .kitti_utils import Object3d, Calibration, get_calib_from_file


class KittiPatchAugmentor:
    """
    KITTI patch augmentor that adds car patches to training images.
    - Road mask logic intentionally disabled (ignored).
    - Uses precise transform: Source Cam -> LiDAR -> Target Cam -> project to image.
    """

    def __init__(self, patch_dir: str, mask_dir: str, patch_label_dir: str, calib_dir: str,
                 planes_dir: str, road_constraint: str = 'on_road'):
        assert road_constraint in ('on_road', 'off_road', 'any')
        assert os.path.isdir(planes_dir), f"planes_dir does not exist: {planes_dir}"
        self.patch_dir = patch_dir
        self.mask_dir = mask_dir  # Road segmentation masks directory
        self.patch_label_dir = patch_label_dir
        self.calib_dir = calib_dir
        self.planes_dir = planes_dir
        # 'on_road': bbox must overlap road (cars).
        # 'off_road': bbox must mostly miss road, i.e. sit on sidewalk (pedestrians).
        # 'any': no road constraint (cyclists).
        self.road_constraint = road_constraint

        # parameters
        self.alpha_min = 10
        self.min_opaque_pixels = 50
        self.max_patch_tries = 20
        self.min_road_overlap_ratio = 0.5
        # Fixed KITTI camera height above ground (meters), used in paper_mode's
        # v_hat computation when Calibration has no per-scene Ycam.
        self.default_Ycam = 1.65

        # cache
        self.patch_files = self._load_and_filter_patch_files()
        self._plane_cache: Dict[str, np.ndarray] = {}

    # ------------- File / Label utils -------------

    def _load_and_filter_patch_files(self) -> List[str]:
        """Load all RGBA patch files and filter by truncation = 0 and occluded = 0."""
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        all_files = []
        for e in exts:
            all_files.extend(glob.glob(os.path.join(self.patch_dir, e)))
        all_files.sort()

        valid_files = []
        for patch_path in all_files:
            patch_basename = os.path.splitext(os.path.basename(patch_path))[0]
            patch_label_path = os.path.join(self.patch_label_dir, f"{patch_basename}.txt")
            if not os.path.exists(patch_label_path):
                continue
            try:
                with open(patch_label_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            # Use Object3d from kitti_utils to parse
                            obj = Object3d(line)
                            if (obj.trucation == 0.0 and obj.occlusion == 0
                                    and 2.0 <= obj.pos[2] < 65.00
                                    and obj.level_str in ('Easy', 'Moderate', 'Hard')):
                                valid_files.append(patch_path)
                                break
            except Exception:
                continue
        return valid_files
    
    def _load_road_mask(self, scene_id: str) -> Optional[np.ndarray]:
        """Load road segmentation mask for the given scene."""
        mask_path = os.path.join(self.mask_dir, f"{scene_id}.png")
        if not os.path.exists(mask_path):
            return None
        try:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            return mask
        except Exception:
            return None

    def _load_plane(self, scene_id: str) -> np.ndarray:
        """Load (a, b, c, d) for the scene's ground plane in cam-rect coords.

        MonoCD format: 3 header lines (`# Matrix`, `WIDTH 4`, `HEIGHT 1`), then a
        4th line with `a b c d`. Cached per scene id.
        """
        cached = self._plane_cache.get(scene_id)
        if cached is not None:
            return cached
        path = os.path.join(self.planes_dir, f"{scene_id}.txt")
        with open(path) as f:
            last = f.readlines()[-1].strip()
        plane = np.array([float(v) for v in last.split()], dtype=np.float32)
        self._plane_cache[scene_id] = plane
        return plane

    @staticmethod
    def _signed_dist_to_plane(plane: np.ndarray, p3: np.ndarray) -> float:
        """Signed distance from p3 to plane (positive = above road, since normal points up)."""
        a, b, c, d = plane
        n = np.array([a, b, c], dtype=np.float64)
        return float((n @ np.asarray(p3, dtype=np.float64) + d) / np.linalg.norm(n))

    @staticmethod
    def _y_on_plane(plane: np.ndarray, x: float, z: float, h: float) -> float:
        """Solve a*x + b*y + c*z + d = h * |n| for y, i.e. the y at signed distance h from the plane."""
        a, b, c, d = plane
        norm_n = float(np.sqrt(a * a + b * b + c * c))
        return float((h * norm_n - a * x - c * z - d) / b)

    # def _check_bbox_on_road(self, bbox: List[int], road_mask: np.ndarray,
    #                        min_overlap_ratio: float = 0.7) -> bool:
    #     """
    #     Check if the bounding box is sufficiently on the road.
        
    #     Args:
    #         bbox: [x1, y1, x2, y2]
    #         road_mask: Binary road segmentation mask (non-zero = road)
    #         min_overlap_ratio: Minimum ratio of bbox area that must be on road
            
    #     Returns:
    #         bool: True if bbox is on road, False otherwise
    #     """
    #     x1, y1, x2, y2 = bbox
    #     H, W = road_mask.shape[:2]
        
    #     # Clip bbox to image boundaries
    #     x1 = max(0, min(x1, W - 1))
    #     y1 = max(0, min(y1, H - 1))
    #     x2 = max(0, min(x2, W))
    #     y2 = max(0, min(y2, H))
        
    #     if x2 <= x1 or y2 <= y1:
    #         return False
        
    #     # Extract the region of interest from road mask
    #     roi = road_mask[y1:y2, x1:x2]
        
    #     # Count road pixels (non-zero pixels)
    #     road_pixels = np.count_nonzero(roi)
    #     total_pixels = roi.size
        
    #     if total_pixels == 0:
    #         return False
        
    #     overlap_ratio = road_pixels / total_pixels
    #     return overlap_ratio >= min_overlap_ratio

    # def _check_bbox_off_road(self, bbox: List[int], road_mask: np.ndarray,
    #                          min_off_road_ratio: float = 0.7) -> bool:
    #     """Check that the bounding box mostly avoids the road (i.e., sits on sidewalk)."""
    #     x1, y1, x2, y2 = bbox
    #     H, W = road_mask.shape[:2]

    #     x1 = max(0, min(x1, W - 1))
    #     y1 = max(0, min(y1, H - 1))
    #     x2 = max(0, min(x2, W))
    #     y2 = max(0, min(y2, H))

    #     if x2 <= x1 or y2 <= y1:
    #         return False

    #     roi = road_mask[y1:y2, x1:x2]
    #     total_pixels = roi.size
    #     if total_pixels == 0:
    #         return False

    #     non_road_pixels = total_pixels - np.count_nonzero(roi)
    #     return non_road_pixels / total_pixels >= min_off_road_ratio

    @staticmethod
    def _extract_scene_id(filename: str) -> Optional[str]:
        """Extract scene ID (######) from filename."""
        m = re.search(r"(\d{6})", os.path.basename(filename))
        return m.group(1) if m else None

    def _get_patch_label(self, patch_path: str) -> Optional[Object3d]:
        """Return the patch's single label as an Object3d instance."""
        base = os.path.splitext(os.path.basename(patch_path))[0]
        p = os.path.join(self.patch_label_dir, f"{base}.txt")
        if not os.path.exists(p):
            return None
        try:
            with open(p, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        # Use Object3d from kitti_utils
                        return Object3d(line)
        except Exception:
            pass
        return None

    @staticmethod
    def _alpha_composite(dst_bgr: np.ndarray, patch_rgba: np.ndarray, x: int, y: int) -> None:
        """Composite patch_rgba onto dst_bgr at (x,y)."""
        if patch_rgba.ndim == 2:
            patch_rgba = cv2.cvtColor(patch_rgba, cv2.COLOR_GRAY2BGRA)
        if patch_rgba.shape[2] == 3:
            patch_rgba = cv2.cvtColor(patch_rgba, cv2.COLOR_BGR2BGRA)
            # a = np.full(patch_rgba.shape[:2], 255, dtype=np.uint8)
            # patch_rgba = np.dstack([patch_rgba, a])

        H, W = dst_bgr.shape[:2]
        ph, pw = patch_rgba.shape[:2]

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(W, x + pw)
        y1 = min(H, y + ph)
        if x1 <= x0 or y1 <= y0:
            return

        px0 = x0 - x
        py0 = y0 - y
        px1 = px0 + (x1 - x0)
        py1 = py0 + (y1 - y0)

        patch_win = patch_rgba[py0:py1, px0:px1]
        pbgr = patch_win[:, :, :3].astype(np.float32)
        pa = patch_win[:, :, 3:4].astype(np.float32) / 255.0

        dst_win = dst_bgr[y0:y1, x0:x1].astype(np.float32)
        out = pa * pbgr + (1.0 - pa) * dst_win
        dst_bgr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    # ------------- Core augmentation -------------

    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate IoU between two bounding boxes.
        
        Args:
            bbox1, bbox2: [x1, y1, x2, y2]
        
        Returns:
            IoU value between 0 and 1
        """
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union
        bbox1_area = (x1_max - x1_min) * (y1_max - y1_min)
        bbox2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - inter_area
        
        if union_area <= 0:
            return 0.0
        
        return inter_area / union_area

    @staticmethod
    def calculate_iomin(bbox1: List[float], bbox2: List[float]) -> float:
        """Intersection over the area of the smaller box. Returns value in [0, 1].
        Robust to size mismatch — full containment of either box yields 1.0,
        so far/small patches dropped onto near/large GT (or vice versa) are caught."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0

        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        min_area = min(area1, area2)
        if min_area <= 0:
            return 0.0
        return inter_area / min_area

    # @staticmethod
    # def check_overlap_with_existing(new_bbox: List[float],
    #                                 existing_bboxes: List[List[float]],
    #                                 max_overlap_threshold: float = 0.3) -> bool:
    #     """Reject placement when IoMin(new, any existing) exceeds the threshold.

    #     IoMin (intersection over min area) is used instead of IoU because IoU
    #     underestimates overlap when boxes differ greatly in size — a small far
    #     patch fully contained in a large near GT yields tiny IoU but IoMin = 1.
    #     """
    #     for existing_bbox in existing_bboxes:
    #         iomin = KittiPatchAugmentor.calculate_iomin(new_bbox, existing_bbox)
    #         if iomin > max_overlap_threshold:
    #             return False
    #     return True

    def _choose_random_patch(self, forbid_scene: Optional[str]) -> Optional[str]:
        """Randomly choose a patch not from the same scene."""
        if not self.patch_files:
            return None
        valids = []
        for p in self.patch_files:
            s = self._extract_scene_id(os.path.basename(p))
            if forbid_scene is None or s is None or s != forbid_scene:
                valids.append(p)
        return random.choice(valids) if valids else None

    def augment_image_with_labels(self, image: np.ndarray, scene_id: str, target_P2_or_calib,
                                existing_bboxes: Optional[List[List[float]]] = None,
                                max_overlap_threshold: float = 0.3,
                                max_attempts: int = 40,
                                z_check_tol: Optional[float] = None,
                                pixel_location_samples: int = 10,
                                depth_range: Tuple[float, float] = (0.0, 60.0)):
        """
        Fixed version with correct 3D coordinate handling
        """
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 and image.shape[2] == 3 else image.copy()

        if existing_bboxes is None:
            existing_bboxes = []

        road_mask = None

        # Prepare calibration
        if isinstance(target_P2_or_calib, Calibration):
            tgt_calib = target_P2_or_calib
        else:
            calib_path = os.path.join(self.calib_dir, f"{scene_id}.txt")
            tgt_calib = Calibration(calib_path)

        for attempt in range(max_attempts):
            patch_path = self._choose_random_patch(forbid_scene=scene_id)
            if patch_path is None:
                continue

            patch_rgba = cv2.imread(patch_path, cv2.IMREAD_UNCHANGED)
            if patch_rgba is None:
                continue
            if patch_rgba.ndim == 2:
                patch_rgba = cv2.cvtColor(patch_rgba, cv2.COLOR_GRAY2BGRA)
            elif patch_rgba.shape[2] == 3:
                patch_rgba = cv2.cvtColor(patch_rgba, cv2.COLOR_BGR2BGRA)
                # a = np.full(patch_rgba.shape[:2], 255, dtype=np.uint8)
                # patch_rgba = np.dstack([patch_rgba, a])
            elif patch_rgba.shape[2] == 4:
                # Critical: Convert RGBA to BGRA
                # cv2.imread loads PNGs but keeps RGBA channel order
                r, g, b, a = cv2.split(patch_rgba)
                patch_rgba = cv2.merge([b, g, r, a])  # RGBA -> BGRA

            # print(f"Patch shape: {patch_rgba.shape}, dtype: {patch_rgba.dtype}")
            # Save it to check colors
            # cv2.imwrite("/tmp/debug_patch.png", patch_rgba)

            patch_obj = self._get_patch_label(patch_path)
            if patch_obj is None:
                continue

            patch_scene = self._extract_scene_id(patch_path)
            if patch_scene is None:
                continue

            try:
                src_calib_path = os.path.join(self.calib_dir, f"{patch_scene}.txt")
                src_calib = Calibration(src_calib_path)
            except:
                continue

            # Get original alpha (observation angle) from source
            # This represents how the object looks relative to the camera
            original_alpha = patch_obj.alpha

            # Store original dimensions - these should NOT change
            orig_h, orig_w, orig_l = patch_obj.h, patch_obj.w, patch_obj.l

            # Implement copy-paste exactly as described in the paper, with multiple Z_hat trials and debug info.
            tried_samples = []
            fu = tgt_calib.fu

            for _try in range(pixel_location_samples):
                Z_hat = float(random.uniform(depth_range[0], depth_range[1]))

                # Step 5: compute X_hat = X * Z_hat / Z
                X_src = float(patch_obj.pos[0])
                Z_src = float(patch_obj.pos[2])
                if Z_src == 0:
                    return image.copy(), False, {'unresolved': 'Z_src_zero_cannot_compute_X_hat'}
                X_hat = X_src * (Z_hat / Z_src)

                # Step 6: compute v_hat using Equation 4
                pos_ground_src = patch_obj.pos + np.array([0.0, -orig_h, 0.0], dtype=np.float32)
                v_src, _ = src_calib.rect_to_img(pos_ground_src.reshape(-1, 3))
                v_src = float(v_src[0, 1])

                Ycam_src = getattr(src_calib, 'Ycam', None) or getattr(self, 'default_Ycam', None)
                vh_src = getattr(src_calib, 'vh', None) or getattr(self, 'default_vh', None)

                if vh_src is None:
                    try:
                        pts = np.array([[0.0, 0.0, 1e6]], dtype=np.float32)
                        pts_img, _ = src_calib.rect_to_img(pts)
                        vh_src = float(pts_img[0, 1])
                    except Exception:
                        vh_src = None

                if vh_src is None:
                    if Ycam_src is None:
                        return image.copy(), False, {'unresolved': ['vh_and_Ycam_missing_cannot_compute_vh']}
                    vh_src = v_src - (fu * float(Ycam_src) / float(Z_src))

                Ycam_tgt = getattr(tgt_calib, 'Ycam', None) or getattr(self, 'default_Ycam', None)
                if Ycam_tgt is None:
                    return image.copy(), False, {'unresolved': ['Ycam_missing_in_target_calib_for_v_hat']}

                v_hat = vh_src + (fu * float(Ycam_tgt) / Z_hat)

                # Step 7: dimensions unchanged
                H_hat = orig_h
                W_hat = orig_w
                L_hat = orig_l

                # Step 8: Y_hat = Y (per paper)
                Y_hat = float(patch_obj.pos[1])

                # Step 9: project constructed 3D box
                patch_obj_copy = copy.copy(patch_obj)
                patch_obj_copy.h = H_hat
                patch_obj_copy.w = W_hat
                patch_obj_copy.l = L_hat
                patch_obj_copy.pos = np.array([X_hat, Y_hat, Z_hat], dtype=np.float32)
                patch_obj_copy.ry = patch_obj.ry

                corners_tgt = patch_obj_copy.generate_corners3d()
                boxes, _ = tgt_calib.corners3d_to_img_boxes(corners_tgt.reshape(1, 8, 3))
                bbox_tgt = boxes[0]
                h_hat = float(bbox_tgt[3] - bbox_tgt[1])

                expected_Z = float(fu * H_hat / h_hat) if h_hat > 0 else None
                z_calc = expected_Z if expected_Z is not None else float('nan')
                rel_err = abs(z_calc - Z_hat) / max(abs(Z_hat), 1e-6) if not np.isnan(z_calc) else float('nan')

                # compute expected h in pixels per Eq.3 and additional debug values
                h_expected = (fu * H_hat / Z_hat) if Z_hat != 0 else float('nan')
                ratio = (h_hat / h_expected) if (h_expected and not np.isnan(h_expected)) else float('nan')
                # project ground-contact point of constructed box into target image for debugging
                try:
                    pos_ground_tgt = patch_obj_copy.pos + np.array([0.0, -H_hat, 0.0], dtype=np.float32)
                    pts_img_tgt, _ = tgt_calib.rect_to_img(pos_ground_tgt.reshape(-1, 3))
                    v_proj_tgt = float(pts_img_tgt[0, 1])
                except Exception:
                    v_proj_tgt = float('nan')

                tried_samples.append({
                    'Z_hat': Z_hat,
                    'z_calc': z_calc,
                    'h_hat': h_hat,
                    'h_expected': h_expected,
                    'h_ratio': ratio,
                    'rel_err': rel_err,
                    'X_hat': X_hat,
                    'Y_hat': Y_hat,
                    'v_src': v_src,
                    'vh_src': vh_src,
                    'v_hat': v_hat,
                    'v_proj_tgt': v_proj_tgt,
                })

                if expected_Z is None:
                    continue

                tol = z_check_tol
                if tol is None:
                    return image.copy(), False, {'unresolved': ['z_check_tol_required_to_verify_eq3']}

                if rel_err > tol:
                    continue

                # Success
                wd, hd = int(round(bbox_tgt[2] - bbox_tgt[0])), int(round(bbox_tgt[3] - bbox_tgt[1]))
                if wd <= 0 or hd <= 0:
                    continue

                patch_resized = cv2.resize(patch_rgba, (wd, hd), interpolation=cv2.INTER_LINEAR)
                self._alpha_composite(image_bgr, patch_resized, int(round(bbox_tgt[0])), int(round(bbox_tgt[1])))
                out_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

                new_label = {
                    'type': patch_obj_copy.cls_type,
                    'truncated': patch_obj_copy.trucation,
                    'occluded': patch_obj_copy.occlusion,
                    'alpha': round(float(patch_obj_copy.alpha), 2),
                    'bbox': [float(v) for v in bbox_tgt],
                    'dimensions': [H_hat, W_hat, L_hat],
                    'location': [float(v) for v in patch_obj_copy.pos],
                    'rotation_y': round(float(patch_obj_copy.ry), 2),
                    'patch_scene': patch_scene,
                }

                return out_img, True, new_label

            return image.copy(), False, {'resample_target': True, 'tried_samples': tried_samples}
        return image.copy(), False, None