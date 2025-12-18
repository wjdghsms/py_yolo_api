import time
from io import BytesIO

import numpy as np
from PIL import Image
from ultralytics import YOLO, SAM

from app.config import settings
from app.models.schemas import (
    BoundingBox,
    DetectionResponse,
    DetectionResult,
    SegmentationResponse,
    SegmentationResult,
)


class YOLODetector:
    _instance = None
    _model = None
    _seg_model = None
    _sam_model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self) -> None:
        if self._model is None:
            self._model = YOLO(settings.MODEL_NAME)

    def load_seg_model(self) -> None:
        if self._seg_model is None:
            self._seg_model = YOLO(settings.SEG_MODEL_NAME)

    def load_sam_model(self) -> None:
        if self._sam_model is None:
            self._sam_model = SAM(settings.SAM2_MODEL_NAME)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_seg_loaded(self) -> bool:
        return self._seg_model is not None

    @property
    def is_sam_loaded(self) -> bool:
        return self._sam_model is not None

    def detect(
        self,
        image_bytes: bytes,
        confidence: float = settings.DEFAULT_CONFIDENCE,
        iou_threshold: float = settings.DEFAULT_IOU_THRESHOLD,
    ) -> DetectionResponse:
        if not self.is_loaded:
            self.load_model()

        start_time = time.time()

        image = Image.open(BytesIO(image_bytes))

        results = self._model(
            image,
            conf=confidence,
            iou=iou_threshold,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()

                    detections.append(
                        DetectionResult(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=round(conf, 4),
                            bbox=BoundingBox(
                                x1=round(xyxy[0], 2),
                                y1=round(xyxy[1], 2),
                                x2=round(xyxy[2], 2),
                                y2=round(xyxy[3], 2),
                            ),
                        )
                    )

        processing_time = (time.time() - start_time) * 1000

        return DetectionResponse(
            success=True,
            detections=detections,
            count=len(detections),
            processing_time_ms=round(processing_time, 2),
        )

    def segment(
        self,
        image_bytes: bytes,
        confidence: float = settings.DEFAULT_CONFIDENCE,
        iou_threshold: float = settings.DEFAULT_IOU_THRESHOLD,
    ) -> SegmentationResponse:
        if not self.is_seg_loaded:
            self.load_seg_model()

        start_time = time.time()

        image = Image.open(BytesIO(image_bytes))

        results = self._seg_model(
            image,
            conf=confidence,
            iou=iou_threshold,
            verbose=False,
        )

        segmentations = []
        for result in results:
            boxes = result.boxes
            masks = result.masks

            if boxes is not None and masks is not None:
                for i, (box, mask) in enumerate(zip(boxes, masks)):
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].tolist()

                    # 마스크에서 폴리곤 좌표 추출
                    polygon_xy = mask.xy[0].tolist()
                    polygon = [[round(x, 2), round(y, 2)] for x, y in polygon_xy]

                    segmentations.append(
                        SegmentationResult(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=round(conf, 4),
                            bbox=BoundingBox(
                                x1=round(xyxy[0], 2),
                                y1=round(xyxy[1], 2),
                                x2=round(xyxy[2], 2),
                                y2=round(xyxy[3], 2),
                            ),
                            polygon=polygon,
                        )
                    )

        processing_time = (time.time() - start_time) * 1000

        return SegmentationResponse(
            success=True,
            segmentations=segmentations,
            count=len(segmentations),
            processing_time_ms=round(processing_time, 2),
        )

    def remove_background(
        self,
        image_bytes: bytes,
        confidence: float = settings.DEFAULT_CONFIDENCE,
        target_class: str | None = None,
    ) -> bytes:
        if not self.is_seg_loaded:
            self.load_seg_model()

        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
        img_array = np.array(image)

        results = self._seg_model(
            image,
            conf=confidence,
            verbose=False,
        )

        # 모든 탐지된 객체의 마스크를 합침
        combined_mask = np.zeros((img_array.shape[0], img_array.shape[1]), dtype=np.uint8)

        for result in results:
            if result.masks is not None:
                for i, mask in enumerate(result.masks):
                    # target_class 필터링
                    if target_class:
                        class_id = int(result.boxes[i].cls[0])
                        class_name = result.names[class_id]
                        if class_name.lower() != target_class.lower():
                            continue

                    # 마스크 데이터를 원본 이미지 크기로 리사이즈
                    mask_data = mask.data[0].cpu().numpy()
                    mask_resized = np.array(
                        Image.fromarray(mask_data).resize(
                            (img_array.shape[1], img_array.shape[0]),
                            Image.BILINEAR
                        )
                    )
                    combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8))

        # 알파 채널 적용 (마스크 영역만 불투명)
        alpha_channel = (combined_mask * 255).astype(np.uint8)
        img_array[:, :, 3] = alpha_channel

        # PNG로 변환
        result_image = Image.fromarray(img_array, "RGBA")
        output = BytesIO()
        result_image.save(output, format="PNG")
        output.seek(0)

        return output.getvalue()

    def remove_background_sam(
        self,
        image_bytes: bytes,
        confidence: float = settings.DEFAULT_CONFIDENCE,
        target_class: str | None = None,
    ) -> bytes:
        """SAM2를 사용한 고정밀 배경 제거"""
        if not self.is_loaded:
            self.load_model()
        if not self.is_sam_loaded:
            self.load_sam_model()

        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
        img_array = np.array(image)

        # YOLO로 객체 탐지하여 바운딩 박스 획득
        detect_results = self._model(
            image,
            conf=confidence,
            verbose=False,
        )

        # 바운딩 박스 수집
        bboxes = []
        for result in detect_results:
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    if target_class:
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        if class_name.lower() != target_class.lower():
                            continue
                    bboxes.append(box.xyxy[0].tolist())

        if not bboxes:
            # 탐지된 객체가 없으면 빈 이미지 반환
            img_array[:, :, 3] = 0
            result_image = Image.fromarray(img_array, "RGBA")
            output = BytesIO()
            result_image.save(output, format="PNG")
            output.seek(0)
            return output.getvalue()

        # SAM2로 정밀 세그멘테이션
        sam_results = self._sam_model(
            image,
            bboxes=bboxes,
            verbose=False,
        )

        # 모든 마스크 합치기
        combined_mask = np.zeros((img_array.shape[0], img_array.shape[1]), dtype=np.uint8)

        for result in sam_results:
            if result.masks is not None:
                for mask in result.masks:
                    mask_data = mask.data[0].cpu().numpy()
                    # 마스크 크기가 다를 경우 리사이즈
                    if mask_data.shape != (img_array.shape[0], img_array.shape[1]):
                        mask_resized = np.array(
                            Image.fromarray(mask_data.astype(np.float32)).resize(
                                (img_array.shape[1], img_array.shape[0]),
                                Image.BILINEAR
                            )
                        )
                    else:
                        mask_resized = mask_data
                    combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8))

        # 알파 채널 적용
        alpha_channel = (combined_mask * 255).astype(np.uint8)
        img_array[:, :, 3] = alpha_channel

        # PNG로 변환
        result_image = Image.fromarray(img_array, "RGBA")
        output = BytesIO()
        result_image.save(output, format="PNG")
        output.seek(0)

        return output.getvalue()


detector = YOLODetector()
