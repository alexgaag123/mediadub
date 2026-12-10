"""Adapter for the three-head YOLOv8n-Face ONNX release."""

import cv2
import numpy as np
import onnxruntime as ort
from scipy.special import expit, softmax


class YoloFace:
    def __init__(self, weights, providers):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
        self.input = self.session.get_inputs()[0]
        self.height, self.width = (
            size if isinstance(size, int) else 640 for size in self.input.shape[2:]
        )

    def detect(self, image, max_num=0):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        new_width, new_height = round(width * scale), round(height * scale)
        left, top = (self.width - new_width) // 2, (self.height - new_height) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top + new_height, left:left + new_width] = cv2.resize(
            image, (new_width, new_height)
        )
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255

        boxes, scores, landmarks = [], [], []
        for head in self.session.run(None, {self.input.name: tensor}):
            _, channels, grid_height, grid_width = head.shape
            if channels != 80:
                raise ValueError("Expected the original YOLOv8n-Face ONNX export with 80 channels.")
            stride = self.width // grid_width
            values = head[0].reshape(channels, -1).T
            indices = np.flatnonzero(values[:, 64] >= 0)  # confidence >= 0.5
            if not len(indices):
                continue
            keep = values[indices]
            grid = np.column_stack((indices % grid_width, indices // grid_width))
            distances = softmax(keep[:, :64].reshape(-1, 4, 16), axis=-1) @ np.arange(16)
            centers = grid + 0.5
            boxes.append(np.concatenate((centers - distances[:, :2],
                                         centers + distances[:, 2:]), axis=1) * stride)
            scores.append(expit(keep[:, 64]))
            points = keep[:, 65:].reshape(-1, 5, 3)[:, :, :2]
            landmarks.append((2 * points + grid[:, None, :]) * stride)
        if not boxes:
            return np.empty((0, 5), np.float32), np.empty((0, 5, 2), np.float32)

        boxes, scores, landmarks = map(np.concatenate, (boxes, scores, landmarks))
        boxes = (boxes - [left, top, left, top]) / scale
        boxes = np.clip(boxes, 0, [width - 1, height - 1, width - 1, height - 1])
        landmarks = (landmarks - [left, top]) / scale
        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes > 1).all(axis=1)
        boxes, scores, landmarks, sizes = boxes[valid], scores[valid], landmarks[valid], sizes[valid]
        if not len(boxes):
            return np.empty((0, 5), np.float32), np.empty((0, 5, 2), np.float32)
        xywh = np.column_stack((boxes[:, :2], sizes))
        indices = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.49999, 0.45),
                             dtype=int).reshape(-1)
        if max_num:
            indices = indices[:max_num]
        return np.column_stack((boxes[indices], scores[indices])).astype(np.float32), landmarks[
            indices
        ].astype(np.float32)
