from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from app.config import settings
from app.models.schemas import DetectionResponse, ErrorResponse, SegmentationResponse
from app.services.detector import detector

router = APIRouter(prefix="/api/v1", tags=["detection"])


def validate_file(file: UploadFile) -> None:
    if not file.filename:
        raise HTTPException(status_code=400, detail="파일 이름이 없습니다.")

    extension = file.filename.split(".")[-1].lower()
    if extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 파일 형식입니다. 지원 형식: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )


@router.post(
    "/detect",
    response_model=DetectionResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="이미지 객체 탐지",
    description="업로드된 이미지에서 객체를 탐지합니다.",
)
async def detect_objects(
    file: UploadFile = File(..., description="탐지할 이미지 파일"),
    confidence: float = Query(
        default=settings.DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="신뢰도 임계값 (0.0 ~ 1.0)",
    ),
) -> DetectionResponse:
    validate_file(file)

    contents = await file.read()

    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"파일 크기가 너무 큽니다. 최대 {settings.MAX_FILE_SIZE // (1024 * 1024)}MB까지 허용됩니다.",
        )

    result = detector.detect(contents, confidence=confidence)

    return result


@router.post(
    "/segment",
    response_model=SegmentationResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="이미지 세그멘테이션",
    description="업로드된 이미지에서 객체를 세그멘테이션합니다. 폴리곤 좌표로 객체 윤곽을 반환합니다.",
)
async def segment_objects(
    file: UploadFile = File(..., description="세그멘테이션할 이미지 파일"),
    confidence: float = Query(
        default=settings.DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="신뢰도 임계값 (0.0 ~ 1.0)",
    ),
) -> SegmentationResponse:
    validate_file(file)

    contents = await file.read()

    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"파일 크기가 너무 큽니다. 최대 {settings.MAX_FILE_SIZE // (1024 * 1024)}MB까지 허용됩니다.",
        )

    result = detector.segment(contents, confidence=confidence)

    return result


@router.post(
    "/removebg",
    responses={
        200: {"content": {"image/png": {}}, "description": "배경이 제거된 PNG 이미지"},
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="배경 제거",
    description="이미지에서 탐지된 객체만 남기고 배경을 투명하게 제거합니다.",
)
async def remove_background(
    file: UploadFile = File(..., description="배경을 제거할 이미지 파일"),
    confidence: float = Query(
        default=settings.DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="신뢰도 임계값 (0.0 ~ 1.0)",
    ),
    target_class: str | None = Query(
        default=None,
        description="특정 클래스만 추출 (예: person, car). 미지정시 모든 객체 추출",
    ),
) -> Response:
    validate_file(file)

    contents = await file.read()

    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"파일 크기가 너무 큽니다. 최대 {settings.MAX_FILE_SIZE // (1024 * 1024)}MB까지 허용됩니다.",
        )

    result_bytes = detector.remove_background(
        contents,
        confidence=confidence,
        target_class=target_class,
    )

    return Response(content=result_bytes, media_type="image/png")


@router.post(
    "/removebg-sam",
    responses={
        200: {"content": {"image/png": {}}, "description": "배경이 제거된 PNG 이미지 (SAM2)"},
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="배경 제거 (SAM2)",
    description="SAM2 모델을 사용한 고정밀 배경 제거. YOLO로 객체를 탐지한 후 SAM2로 정밀 세그멘테이션합니다.",
)
async def remove_background_sam(
    file: UploadFile = File(..., description="배경을 제거할 이미지 파일"),
    confidence: float = Query(
        default=settings.DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0,
        description="신뢰도 임계값 (0.0 ~ 1.0)",
    ),
    target_class: str | None = Query(
        default=None,
        description="특정 클래스만 추출 (예: person, car). 미지정시 모든 객체 추출",
    ),
) -> Response:
    validate_file(file)

    contents = await file.read()

    if len(contents) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"파일 크기가 너무 큽니다. 최대 {settings.MAX_FILE_SIZE // (1024 * 1024)}MB까지 허용됩니다.",
        )

    result_bytes = detector.remove_background_sam(
        contents,
        confidence=confidence,
        target_class=target_class,
    )

    return Response(content=result_bytes, media_type="image/png")
