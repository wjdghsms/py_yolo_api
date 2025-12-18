from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(..., description="좌측 상단 X 좌표")
    y1: float = Field(..., description="좌측 상단 Y 좌표")
    x2: float = Field(..., description="우측 하단 X 좌표")
    y2: float = Field(..., description="우측 하단 Y 좌표")


class DetectionResult(BaseModel):
    class_id: int = Field(..., description="클래스 ID")
    class_name: str = Field(..., description="클래스 이름")
    confidence: float = Field(..., ge=0, le=1, description="신뢰도 (0~1)")
    bbox: BoundingBox = Field(..., description="바운딩 박스 좌표")


class SegmentationResult(BaseModel):
    class_id: int = Field(..., description="클래스 ID")
    class_name: str = Field(..., description="클래스 이름")
    confidence: float = Field(..., ge=0, le=1, description="신뢰도 (0~1)")
    bbox: BoundingBox = Field(..., description="바운딩 박스 좌표")
    polygon: list[list[float]] = Field(..., description="세그멘테이션 폴리곤 좌표 [[x1,y1], [x2,y2], ...]")
    cropped_image: str | None = Field(default=None, description="배경 제거된 객체 이미지 (Base64 PNG)")


class DetectionResponse(BaseModel):
    success: bool = Field(default=True, description="요청 성공 여부")
    detections: list[DetectionResult] = Field(default_factory=list, description="탐지 결과 목록")
    count: int = Field(..., description="탐지된 객체 수")
    processing_time_ms: float = Field(..., description="처리 시간 (밀리초)")


class SegmentationResponse(BaseModel):
    success: bool = Field(default=True, description="요청 성공 여부")
    segmentations: list[SegmentationResult] = Field(default_factory=list, description="세그멘테이션 결과 목록")
    count: int = Field(..., description="탐지된 객체 수")
    processing_time_ms: float = Field(..., description="처리 시간 (밀리초)")


class ErrorResponse(BaseModel):
    success: bool = Field(default=False, description="요청 성공 여부")
    error: str = Field(..., description="에러 메시지")


class HealthResponse(BaseModel):
    status: str = Field(..., description="서버 상태")
    model_loaded: bool = Field(..., description="모델 로드 상태")
