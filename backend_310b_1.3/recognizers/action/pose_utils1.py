import cv2
import numpy as np


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), scaleup=True):
    """Resize image with unchanged aspect ratio and padding."""
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    ratio = (r, r)
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (dw, dh)


def _safe_nanmax(values):
    values = np.asarray(values)
    if values.size == 0:
        return 0.0
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    return float(np.nanmax(finite))


def _set_pose_debug(cfg, shape, status, scores=None, keep=None, pred=None, kpt_start=None, score_source=""):
    if cfg is None:
        return
    cfg["_pose_output_shape"] = str(shape)
    cfg["_pose_status"] = status
    cfg["_pose_raw_candidates"] = int(len(scores)) if scores is not None else 0
    cfg["_pose_max_score"] = _safe_nanmax(scores) if scores is not None else 0.0
    cfg["_pose_keep_before_nms"] = int(np.count_nonzero(keep)) if keep is not None else 0
    cfg["_pose_after_nms"] = 0
    cfg["_pose_score_source"] = score_source
    cfg["_pose_col4_max"] = 0.0
    cfg["_pose_col5_max"] = 0.0
    cfg["_pose_kpt_conf_max"] = 0.0
    cfg["_pose_box_format"] = ""
    if pred is not None and pred.ndim == 2:
        if pred.shape[1] > 4:
            cfg["_pose_col4_max"] = _safe_nanmax(pred[:, 4])
        if pred.shape[1] > 5:
            cfg["_pose_col5_max"] = _safe_nanmax(pred[:, 5])
        if kpt_start is not None and pred.shape[1] >= kpt_start + 3:
            cfg["_pose_kpt_conf_max"] = _safe_nanmax(pred[:, kpt_start + 2::3])


def parse_pose_output(output, frame, cfg, scale_ratio, pad_size):
    """Parse common YOLO pose output layouts without torch.

    Supported layouts:
    - Nx56: xywh, score, 17 * (x, y, confidence)
    - Nx57: xywh, objectness, class score/id, 17 * (x, y, confidence)
    - Nx(5 + classes + 51): xywh, objectness, class scores, keypoints
    """
    pred = np.asarray(output)
    original_shape = pred.shape

    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        _set_pose_debug(cfg, original_shape, "bad_ndim")
        _print_once(cfg, "Unsupported pose output shape: %s" % (original_shape,))
        return frame.copy(), []

    # Some OM exports are CxN, for example 56x8400.
    if pred.shape[0] < pred.shape[1] and pred.shape[0] >= 56:
        pred = pred.T

    cols = pred.shape[1]
    if cols < 56:
        _set_pose_debug(cfg, original_shape, "no_keypoints")
        _print_once(cfg, "Pose keypoints not found in output shape: %s" % (original_shape,))
        return frame.copy(), []

    kpt_start = cols - 51
    if kpt_start < 5:
        _set_pose_debug(cfg, original_shape, "invalid_shape")
        _print_once(cfg, "Invalid pose output shape: %s" % (original_shape,))
        return frame.copy(), []

    boxes_raw = pred[:, :4].astype(np.float32)
    keypoints = pred[:, kpt_start:].reshape(-1, 17, 3).astype(np.float32)
    scores, class_ids, score_source = _extract_scores(pred, kpt_start)

    keep = scores >= cfg["conf_thres"]
    _set_pose_debug(
        cfg,
        original_shape,
        "scores",
        scores=scores,
        keep=keep,
        pred=pred,
        kpt_start=kpt_start,
        score_source=score_source,
    )
    if not np.any(keep):
        return frame.copy(), []

    boxes_raw = boxes_raw[keep]
    keypoints = keypoints[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    cfg["_pose_box_format"] = "xywh"
    boxes = xywh2xyxy(boxes_raw)
    boxes, keypoints = scale_pose_coords(boxes, keypoints, cfg["input_shape"], frame.shape, scale_ratio, pad_size)

    quality_indices = _filter_pose_quality(boxes, keypoints, scores, frame.shape, cfg)
    boxes = boxes[quality_indices]
    keypoints = keypoints[quality_indices]
    scores = scores[quality_indices]
    class_ids = class_ids[quality_indices]
    cfg["_pose_quality_keep"] = int(len(quality_indices))
    if len(boxes) == 0:
        return frame.copy(), []

    boxes = keypoints_to_tight_boxes(boxes, keypoints, frame.shape, cfg)
    cfg["_pose_box_format"] = "keypoint_tight_xyxy"

    keep_indices = cv2_nms(boxes, scores, cfg["conf_thres"], cfg["iou_thres"])
    cfg["_pose_after_nms"] = int(len(keep_indices))
    boxes = boxes[keep_indices]
    keypoints = keypoints[keep_indices]
    scores = scores[keep_indices]
    class_ids = class_ids[keep_indices]

    keep_indices = _select_best_people(boxes, keypoints, scores, frame.shape, cfg)
    boxes = boxes[keep_indices]
    keypoints = keypoints[keep_indices]
    scores = scores[keep_indices]
    class_ids = class_ids[keep_indices]

    frame_vis = frame.copy()
    people = []
    for box, kpts, score, class_id in zip(boxes, keypoints, scores, class_ids):
        people.append({"bbox": box, "keypoints": kpts, "score": float(score), "class_id": int(class_id)})
        draw_pose(frame_vis, box, kpts, score)

    _print_once(cfg, "Pose output parsed, shape=%s, people=%d" % (original_shape, len(people)))
    return frame_vis, people


def _extract_scores(pred, kpt_start):
    if kpt_start == 5:
        scores = pred[:, 4].astype(np.float32)
        class_ids = np.zeros_like(scores, dtype=np.float32)
        score_source = "c4"
    elif kpt_start == 6:
        obj = pred[:, 4].astype(np.float32)
        extra = pred[:, 5].astype(np.float32)
        if _looks_like_class_ids(extra):
            scores = obj
            class_ids = extra
            score_source = "c4_classid"
        else:
            scores = obj * extra if _safe_nanmax(extra) <= 1.0 else obj
            class_ids = np.zeros_like(scores, dtype=np.float32)
            score_source = "c4*c5"
    else:
        obj = pred[:, 4].astype(np.float32)
        class_scores = pred[:, 5:kpt_start].astype(np.float32)
        class_ids = np.argmax(class_scores, axis=1).astype(np.float32)
        scores = obj * np.max(class_scores, axis=1)
        score_source = "c4*classes"
    return scores, class_ids, score_source


def _looks_like_class_ids(values):
    values = np.asarray(values, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    rounded = np.round(finite)
    return _safe_nanmax(np.abs(finite - rounded)) < 1e-3


def _filter_pose_quality(boxes, keypoints, scores, image_shape, cfg):
    image_h, image_w = image_shape[:2]
    image_area = max(float(image_w * image_h), 1.0)
    min_box_area_ratio = cfg.get("min_box_area_ratio", 0.035)
    min_pose_area_ratio = cfg.get("min_pose_area_ratio", 0.012)
    min_valid_keypoints = cfg.get("min_valid_keypoints", 5)
    min_keypoints_in_box_ratio = cfg.get("min_keypoints_in_box_ratio", 0.45)
    keypoint_conf = cfg.get("draw_keypoint_conf", 0.35)
    keep = []

    for index, (box, kpts, score) in enumerate(zip(boxes, keypoints, scores)):
        box_w = max(0.0, float(box[2] - box[0]))
        box_h = max(0.0, float(box[3] - box[1]))
        box_area_ratio = (box_w * box_h) / image_area

        valid = kpts[:, 2] >= keypoint_conf
        valid_count = int(np.count_nonzero(valid))
        if valid_count:
            valid_xy = kpts[valid, :2]
            pose_w = float(np.max(valid_xy[:, 0]) - np.min(valid_xy[:, 0]))
            pose_h = float(np.max(valid_xy[:, 1]) - np.min(valid_xy[:, 1]))
            pose_area_ratio = (max(0.0, pose_w) * max(0.0, pose_h)) / image_area
            margin_x = max(20.0, box_w * 0.15)
            margin_y = max(20.0, box_h * 0.15)
            inside_x = (valid_xy[:, 0] >= box[0] - margin_x) & (valid_xy[:, 0] <= box[2] + margin_x)
            inside_y = (valid_xy[:, 1] >= box[1] - margin_y) & (valid_xy[:, 1] <= box[3] + margin_y)
            in_box_ratio = float(np.count_nonzero(inside_x & inside_y)) / float(valid_count)
        else:
            pose_area_ratio = 0.0
            in_box_ratio = 0.0

        if (
            box_area_ratio >= min_box_area_ratio
            and pose_area_ratio >= min_pose_area_ratio
            and valid_count >= min_valid_keypoints
            and in_box_ratio >= min_keypoints_in_box_ratio
        ):
            keep.append(index)

    return np.asarray(keep, dtype=np.int32)


def keypoints_to_tight_boxes(boxes, keypoints, image_shape, cfg):
    """Build tighter person boxes from visible COCO keypoints for people NMS."""
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    keypoints = np.asarray(keypoints, dtype=np.float32)
    if boxes.size == 0 or keypoints.size == 0:
        return boxes

    image_h, image_w = image_shape[:2]
    keypoint_conf = float(cfg.get("draw_keypoint_conf", 0.35))
    padding_ratio = float(cfg.get("box_padding", 0.15))
    min_valid_keypoints = int(cfg.get("min_valid_keypoints", 5))

    tight_boxes = boxes.copy()
    for index, (box, kpts) in enumerate(zip(boxes, keypoints)):
        visible = kpts[:, 2] >= keypoint_conf
        if int(np.count_nonzero(visible)) < min_valid_keypoints:
            continue

        xy = kpts[visible, :2]
        x1 = float(np.min(xy[:, 0]))
        y1 = float(np.min(xy[:, 1]))
        x2 = float(np.max(xy[:, 0]))
        y2 = float(np.max(xy[:, 1]))

        width = max(x2 - x1, 1.0)
        height = max(y2 - y1, 1.0)
        pad_x = max(8.0, width * padding_ratio)
        pad_y = max(8.0, height * padding_ratio)

        tight_boxes[index] = [
            max(0.0, x1 - pad_x),
            max(0.0, y1 - pad_y),
            min(float(image_w), x2 + pad_x),
            min(float(image_h), y2 + pad_y),
        ]

    return tight_boxes


def _select_best_people(boxes, keypoints, scores, image_shape, cfg):
    max_people = int(cfg.get("people_count_max", cfg.get("max_people", 20)))
    if len(boxes) <= max_people:
        return np.arange(len(boxes), dtype=np.int32)

    image_h, image_w = image_shape[:2]
    image_area = max(float(image_w * image_h), 1.0)
    ranks = []
    for index, (box, kpts, score) in enumerate(zip(boxes, keypoints, scores)):
        box_area_ratio = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1])) / image_area
        valid = kpts[:, 2] >= cfg.get("draw_keypoint_conf", 0.35)
        valid_count = int(np.count_nonzero(valid))
        mean_kpt_conf = float(np.mean(kpts[valid, 2])) if valid_count else 0.0
        rank = float(score) + min(0.35, box_area_ratio * 2.0) + min(0.20, valid_count / 17.0) + mean_kpt_conf * 0.10
        ranks.append((rank, index))

    ranks.sort(reverse=True)
    selected = [index for _, index in ranks[:max_people]]
    return np.asarray(selected, dtype=np.int32)


def xywh2xyxy(boxes):
    converted = np.copy(boxes)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def scale_pose_coords(boxes, keypoints, input_shape, image_shape, scale_ratio, pad_size):
    gain = scale_ratio[0] if isinstance(scale_ratio, (tuple, list)) else scale_ratio
    pad_x, pad_y = pad_size
    image_h, image_w = image_shape[:2]

    if boxes.size and np.nanmax(boxes[:, [0, 2]]) <= 2.0 and np.nanmax(boxes[:, [1, 3]]) <= 2.0:
        boxes[:, [0, 2]] *= input_shape[1]
        boxes[:, [1, 3]] *= input_shape[0]

    if keypoints.size and np.nanmax(keypoints[:, :, :2]) <= 2.0:
        keypoints[:, :, 0] *= input_shape[1]
        keypoints[:, :, 1] *= input_shape[0]

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / gain
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / gain
    keypoints[:, :, 0] = (keypoints[:, :, 0] - pad_x) / gain
    keypoints[:, :, 1] = (keypoints[:, :, 1] - pad_y) / gain

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_h)
    keypoints[:, :, 0] = np.clip(keypoints[:, :, 0], 0, image_w)
    keypoints[:, :, 1] = np.clip(keypoints[:, :, 1], 0, image_h)
    return boxes, keypoints


def cv2_nms(boxes, scores, conf_thres, iou_thres):
    xywh = []
    for box in boxes:
        xywh.append([float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])])
    indices = cv2.dnn.NMSBoxes(xywh, scores.astype(float).tolist(), conf_thres, iou_thres)
    if len(indices) == 0:
        return np.array([], dtype=np.int32)
    return np.asarray(indices).reshape(-1).astype(np.int32)


def draw_pose(frame, box, keypoints, score):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "%.2f" % score, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    visible_conf = 0.35
    highlight_indices = {5, 6, 7, 8, 9, 10}
    keypoint_colors = {
        5: (0, 255, 255),
        6: (0, 255, 255),
        7: (255, 0, 255),
        8: (255, 0, 255),
        9: (0, 0, 255),
        10: (0, 0, 255),
    }

    skeleton = [
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 6), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    for a, b in skeleton:
        if keypoints[a, 2] > visible_conf and keypoints[b, 2] > visible_conf:
            pt1 = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pt2 = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            color = (0, 255, 255) if a in highlight_indices or b in highlight_indices else (255, 128, 0)
            cv2.line(frame, pt1, pt2, color, 3)

    image_h, image_w = frame.shape[:2]
    for index, (x, y, conf) in enumerate(keypoints):
        if conf > visible_conf:
            center = (int(x), int(y))
            color = keypoint_colors.get(index, (255, 255, 255))
            radius = 7 if index in highlight_indices else 5
            cv2.circle(frame, center, radius + 2, (0, 0, 0), -1)
            cv2.circle(frame, center, radius, color, -1)
            cv2.circle(frame, center, radius, (255, 255, 255), 1)

            label = str(index)
            label_x = min(image_w - 20, max(0, center[0] + 8))
            label_y = min(image_h - 6, max(16, center[1] - 8))
            label_origin = (label_x, label_y)
            cv2.putText(frame, label, label_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(frame, label, label_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _print_once(cfg, message):
    if not cfg.get("_pose_debug_printed"):
        print(message)
        cfg["_pose_debug_printed"] = True
