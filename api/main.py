"""FastAPI entry point. Run with Uvicorn bound to loopback."""

import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .artifact_service import Artifacts, read_artifact
from .chat_service import chat
from .run_service import Jobs
from .schemas import ChatRequest, RunOptions
from .security import MAX_FILES, MAX_UPLOAD_BYTES, ORIGINS, filename, problem

PROJECT = Path(__file__).resolve().parents[1]


def create_app(runs=None, uploads=None, *, enabled=False, spawn=None, chat_run=None, project=PROJECT):
    artifacts = Artifacts(Path(runs) if runs is not None else PROJECT / "runs")
    jobs = Jobs(artifacts, Path(uploads) if uploads is not None else PROJECT / "api" / ".uploads",
                project, enabled, spawn)
    app = FastAPI(title="ForgeAI Local API")
    app.add_middleware(CORSMiddleware, allow_origins=list(ORIGINS), allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_, error):
        detail = error.detail if isinstance(error.detail, dict) else {"code": "http_error", "message": str(error.detail)}
        return JSONResponse({"error": detail}, status_code=error.status_code)

    @app.exception_handler(OSError)
    async def storage_error(_, __):
        return JSONResponse(
            {"error": {"code": "storage_error", "message": "Local factory storage is unavailable."}},
            status_code=500,
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, error):
        return JSONResponse({"error": {"code": "invalid_request", "message": str(error)}}, status_code=422)

    def check_origin(request: Request):
        origin = request.headers.get("origin")
        if origin and origin not in ORIGINS and origin != str(request.base_url).rstrip("/"):
            raise problem(403, "untrusted_origin", "This browser origin is not authorized.")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "execution_enabled": jobs.enabled, "document_extensions": [".pdf", ".txt", ".md", ".csv"]}

    @app.get("/api/runs")
    def list_runs():
        return sorted((jobs.summary(artifacts.root / value) for value in artifacts.ids()),
                      key=lambda item: item["date"] or "", reverse=True)

    @app.post("/api/runs", status_code=202)
    async def create_run(request: Request):
        check_origin(request)
        if not jobs.enabled:
            raise problem(503, "execution_disabled", "Factory execution is disabled. Existing artifacts are available.")
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
            raise problem(415, "multipart_required", "Submit multipart form data with config and documents.")
        length = request.headers.get("content-length", "")
        if request.headers.get("transfer-encoding") or not length.isascii() or not length.isdecimal() or len(length) > 12:
            raise problem(411, "length_required", "A valid Content-Length is required.")
        if int(length) > MAX_UPLOAD_BYTES + 128 * 1024:
            raise problem(413, "upload_too_large", "Upload exceeds the total size limit.")
        try:
            async with request.form(max_files=MAX_FILES, max_fields=1, max_part_size=32 * 1024) as form:
                config = form.get("config")
                if not isinstance(config, str):
                    raise problem(422, "invalid_config", "Include a JSON config field.")
                try:
                    options = RunOptions.model_validate_json(config)
                except ValidationError as error:
                    message = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors())
                    raise problem(422, "invalid_config", message)
                uploads = form.getlist("documents")
                if not uploads or any(key not in {"config", "documents"} for key in form):
                    raise problem(422, "documents_required", "Upload one or more documents.")
                names = set()
                files = []
                for upload in uploads:
                    if not isinstance(upload, UploadFile):
                        raise problem(422, "invalid_document", "Each document must be a file.")
                    name = filename(upload.filename or "")
                    if name.casefold() in names:
                        raise problem(422, "duplicate_document", "Document filenames must be unique.")
                    names.add(name.casefold())
                    files.append((name, upload.file))
                return await run_in_threadpool(jobs.create, options, files)
        except StarletteHTTPException as error:
            if error.status_code == 400:
                raise problem(400, "invalid_multipart", str(error.detail))
            raise

    @app.get("/api/runs/{run_id}")
    def detail(run_id: str):
        path = artifacts.directory(run_id)
        return {
            **jobs.summary(path),
            "brief": read_artifact(path, "brief.txt", None),
            "requirements": read_artifact(path, "requirements.json"),
            "agent": read_artifact(path, "agent.json"),
        }

    @app.get("/api/runs/{run_id}/status")
    def status(run_id: str):
        return jobs.status(artifacts.directory(run_id))

    @app.post("/api/runs/{run_id}/cancel", status_code=202)
    def cancel(run_id: str, request: Request):
        check_origin(request)
        return jobs.cancel(artifacts.directory(run_id))

    @app.post("/api/runs/{run_id}/chat")
    async def ask_agent(run_id: str, request: Request):
        check_origin(request)
        jobs.require_execution()
        directory = artifacts.directory(run_id)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise problem(415, "json_required", "Send a JSON object containing a question.")
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 16 * 1024:
                raise problem(413, "chat_request_too_large", "The chat request is too large.")
            body.extend(part)
        try:
            question = ChatRequest.model_validate_json(body).question
        except ValidationError:
            raise problem(422, "invalid_question", "Supply one question of 1 to 2,000 characters.")
        return await run_in_threadpool(chat, jobs, directory, question, invoke=chat_run)

    @app.get("/api/runs/{run_id}/requirements")
    def requirements(run_id: str):
        return read_artifact(artifacts.directory(run_id), "requirements.json")

    @app.get("/api/runs/{run_id}/agent")
    def agent(run_id: str):
        return read_artifact(artifacts.directory(run_id), "agent.json")

    @app.get("/api/runs/{run_id}/evaluations")
    def evaluations(run_id: str):
        return artifacts.evaluations(artifacts.directory(run_id))

    @app.get("/api/runs/{run_id}/optimization")
    def optimization(run_id: str):
        return artifacts.optimization(artifacts.directory(run_id))

    @app.get("/api/runs/{run_id}/events")
    def events(run_id: str):
        return artifacts.events(artifacts.directory(run_id))

    @app.get("/api/runs/{run_id}/scorecard")
    def scorecard(run_id: str):
        return read_artifact(artifacts.directory(run_id), "scorecard.json")

    @app.get("/api/runs/{run_id}/report")
    def report(run_id: str):
        return read_artifact(artifacts.directory(run_id), "report.md", None)

    @app.get("/api/runs/{run_id}/report/download")
    def download(run_id: str):
        path = artifacts.directory(run_id)
        result = read_artifact(path, "report.md", None)
        if result.state != "available":
            raise problem(404 if result.state == "missing" else 409, "report_unavailable", "The report is not available.")
        return Response(result.data, media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="{path.name}-report.md"'})

    return app


app = create_app(enabled=os.getenv("FORGE_API_ENABLE_EXECUTION") == "1")