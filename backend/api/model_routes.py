"""Active model, training runs, evaluation."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from dataset.preprocess import prepare_images
from dataset.scanner import scanner
from dataset.splitter import ensure_split
from detection.predictor import predictor
from evaluation.evaluator import evaluate_model
from models.registry import (
    active_evaluation,
    active_model_info,
    delete_run,
    get_run,
    list_runs,
    promote_run,
    run_dir,
    update_summary,
)
from training.trainer import manager
from utils.io import write_json
from utils.settings import get_settings

from .public import public

router = APIRouter(prefix="/api", tags=["models"])


def _running_run_id() -> str | None:
    st = manager.status()
    return (st.get("current") or {}).get("run_id") if st["state"] == "running" else None


@router.get("/model")
def model():
    return public({"predictor": predictor.status(), "info": active_model_info(), "evaluation": active_evaluation()})


@router.post("/model/reload")
async def reload_model():
    ok = await run_in_threadpool(predictor.reload)
    return public({"loaded": ok, "predictor": predictor.status()})


@router.get("/runs")
def runs():
    return public(list_runs(_running_run_id()))


@router.get("/runs/{run_id}")
def run(run_id: str):
    try:
        data = get_run(run_id)
    except ValueError:
        raise HTTPException(400, "Invalid run id")
    if data is None:
        raise HTTPException(404, "Run not found")
    return public(data)


@router.post("/runs/{run_id}/promote")
async def promote(run_id: str):
    try:
        info = promote_run(run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, str(exc))
    await run_in_threadpool(predictor.reload)
    return public({"info": info, "predictor": predictor.status()})


@router.delete("/runs/{run_id}")
def remove(run_id: str):
    try:
        delete_run(run_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"deleted": run_id}


def _re_evaluate(run_id: str) -> dict:
    data = get_run(run_id)
    if data is None:
        raise FileNotFoundError("Run not found")
    cfg = data["config"] or {}
    d = run_dir(run_id)
    if not (d / "model.keras").exists():
        raise FileNotFoundError("This run has no saved model")
    report = scanner.ensure_report()
    split = ensure_split(report)
    warnings = []
    trained_gen = ((cfg.get("split") or {}).get("generation"))
    if trained_gen and trained_gen != split.get("generation"):
        warnings.append(
            "The split was regenerated from scratch after this model was trained, so some current test images "
            "may have been training images for this model. Treat these numbers as optimistic."
        )
    s = get_settings()
    size = int(cfg.get("image_size", 224))
    val = [dict(r) for r in split["splits"]["validation"]]
    test = [dict(r) for r in split["splits"]["test"]]
    prepare_images(val + test, size, bool(cfg.get("face_crop", True)), float(cfg.get("face_margin", s["face_margin"])), s["face_detector"], s["min_face_confidence"])
    val = [r for r in val if "cached_path" in r]
    test = [r for r in test if "cached_path" in r]
    evaluation = evaluate_model(d / "model.keras", val, test, size)
    evaluation["warnings"] = warnings
    write_json(d / "evaluation.json", evaluation)
    m = evaluation["metrics"]
    update_summary(
        run_id,
        test_accuracy=m["accuracy"],
        test_macro_f1=m["macro"]["f1"],
        test_macro_precision=m["macro"]["precision"],
        test_macro_recall=m["macro"]["recall"],
        evaluated_on=evaluation["evaluated_on"],
        temperature=evaluation["temperature"],
        n_eval=m["n"],
    )
    info = active_model_info()
    if info and info.get("run_id") == run_id:
        promote_run(run_id)  # refresh models/evaluation.json + temperature
        predictor.reload()
    return evaluation


@router.post("/runs/{run_id}/evaluate")
async def evaluate(run_id: str):
    if manager.is_running():
        raise HTTPException(409, "Wait for the training job to finish")
    try:
        return public(await run_in_threadpool(_re_evaluate, run_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
