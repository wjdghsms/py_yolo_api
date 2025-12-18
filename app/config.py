from pathlib import Path


class Settings:
    APP_NAME: str = "YOLO Object Detection API"
    APP_VERSION: str = "1.0.0"

    # YOLO 모델 설정
    MODEL_NAME: str = "yolo11n.pt"  # Detection 모델
    SEG_MODEL_NAME: str = "yolo11x-seg.pt"  # Segmentation 모델 (XLarge - 최고 정확도)
    SAM2_MODEL_NAME: str = "sam2.1_l.pt"  # SAM2 모델 (Large - 최고 정확도)
    MODEL_DIR: Path = Path(__file__).parent.parent / "models"

    # 탐지 기본 설정
    DEFAULT_CONFIDENCE: float = 0.25
    DEFAULT_IOU_THRESHOLD: float = 0.45

    # 업로드 제한
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS: set = {"jpg", "jpeg", "png", "webp", "bmp"}

    @property
    def model_path(self) -> Path:
        return self.MODEL_DIR / self.MODEL_NAME


settings = Settings()
