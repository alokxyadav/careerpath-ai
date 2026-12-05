"""FastAPI service. Run: uvicorn careerpath_ai.api:app --reload"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from . import config as C
from . import predict as P
from .data_validation import DataValidationError
from .recommendations import OBJECTIVES, RecommendationError, analyze_skill_gaps

log = logging.getLogger("careerpath_ai.api")
SkillLevel = Field(ge=0, le=10, description="Self-assessed level, 0 (none) to 10 (expert)")


class SkillLevels(BaseModel):
    model_config = ConfigDict(extra="forbid")
    python: float = SkillLevel
    java: float = SkillLevel
    cpp: float = SkillLevel
    dsa: float = SkillLevel
    dbms: float = SkillLevel
    operating_systems: float = SkillLevel
    computer_networks: float = SkillLevel
    machine_learning: float = SkillLevel
    deep_learning: float = SkillLevel
    communication: float = SkillLevel
    problem_solving: float = SkillLevel
    project_development: float = SkillLevel


class PredictRequest(SkillLevels):
    weekly_study_hours: float = Field(10.0, ge=0, le=80)
    projects_completed: int = Field(1, ge=0, le=50)
    practice_problems_solved: int = Field(50, ge=0, le=5000)
    learning_mode: Literal["self_paced", "instructor_led", "project_based"] = "self_paced"


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: str = Field(description=f"One of: {sorted(OBJECTIVES)}")
    skills: Dict[str, float] = Field(description="Skill name -> self-assessed level (0-10)")


def create_app(model_path: Optional[str] = None, metadata_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="CareerPath AI", version=__version__,
                  description="Educational skill-gap analysis. " + C.DISCLAIMER)
    mp = str(model_path or C.MODEL_PATH)
    md = str(metadata_path or (Path(mp).parent / "model_metadata.json"))

    def _model():
        try:
            return P.load_model(mp)
        except P.ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.exception_handler(DataValidationError)
    async def _dv(_: Request, exc: DataValidationError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(RecommendationError)
    async def _re(_: Request, exc: RecommendationError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok", "version": __version__, "model_available": Path(mp).exists()}

    @app.get("/model-info", tags=["meta"])
    def model_info():
        try:
            meta = P.load_metadata(md)
        except P.ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        return {k: meta[k] for k in ("name", "version", "task", "selected_model", "classes",
                                     "input_features", "framework", "training", "metrics",
                                     "limitations")}

    @app.post("/predict", tags=["model"])
    def predict(req: PredictRequest):
        return P.predict_record(req.model_dump(), _model())

    @app.post("/analyze-skills", tags=["recommendations"])
    def analyze(req: AnalyzeRequest):
        return analyze_skill_gaps(req.skills, req.objective)

    @app.get("/objectives", tags=["recommendations"])
    def objectives():
        from .recommendations import list_objectives
        return list_objectives()

    return app


app = create_app()
