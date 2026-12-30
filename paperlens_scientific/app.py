"""Optional local app. Run from the repository root: uvicorn paperlens_scientific.app:app."""
from pathlib import Path
import logging
import os
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from .engine import Engine, InputError, Unavailable, MAX_BYTES, check_question, pdf_paper

def create_app(engine=None):
    engine = engine or Engine(os.environ.get("PAPERLENS_SCIENTIFIC_ASSETS", "private_scientific_assets"),
                              int(os.environ.get("PAPERLENS_SCIENTIFIC_GPU", "0")))
    app = FastAPI(title="CiteStrata — Scientific QA")
    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")
    @app.get("/api/status")
    def status():
        try:
            details = engine.preflight()
            return {"ready": True, "loaded": engine.loaded, **details}
        except (Unavailable, ValueError, OSError) as exc:
            return {"ready": False, "loaded": False, "reason": str(exc)}
    @app.post("/api/answer")
    async def answer(file: UploadFile = File(...), question: str = Form(...)):
        try:
            question = check_question(question)
            data = await file.read(MAX_BYTES+1)
            paper = await run_in_threadpool(pdf_paper, data, file.filename or "paper.pdf")
            result = await run_in_threadpool(engine.answer, paper, question)
            return result
        except InputError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Unavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logging.exception("Scientific inference failed")
            raise HTTPException(503, "Inference failed. Check the server log, GPU memory and dependencies.") from exc
        finally:
            await file.close()
    return app

app = create_app()
