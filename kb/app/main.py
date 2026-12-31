import os, shutil, tempfile
from fastapi import FastAPI, HTTPException, Request, Form, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import config as C
from .llm import LLM
from .ingest import index_zip
from .retrieve import Engine, CollectionNotFoundError

app = FastAPI(title="Smart Knowledge Base for Agents")

@app.get("/health")
def health_check():
    return {"status": "ok", "model": C.MODEL}

llm = LLM()
engine = Engine(llm)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def get_ui():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Smart Knowledge Base API: POST /index, POST /query"}


class Q(BaseModel):
    collection_name: str = ""
    query: str = ""

    def __init__(self, **data):
        if "collection" in data and not data.get("collection_name"):
            data["collection_name"] = data["collection"]
        if "question" in data and not data.get("query"):
            data["query"] = data["question"]
        super().__init__(**data)


@app.get("/index")
def get_index_page(request: Request):
    ep_file = os.path.join(static_dir, "endpoints.html")
    if request.headers.get("accept") == "application/json":
        return {
            "endpoint": "POST /index",
            "description": "Upload a zip of PDF documents to index under a named collection.",
            "usage": "Send a multipart/form-data POST request with 'collection_name' and the zip file.",
            "interactive_docs": "/docs"
        }
    if os.path.exists(ep_file):
        return FileResponse(ep_file)
    return {"endpoint": "POST /index", "interactive_docs": "/docs"}

@app.get("/api/collections")
def list_collections():
    out = []
    data_dir = getattr(C, "DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
    if os.path.exists(data_dir):
        for d in sorted(os.listdir(data_dir)):
            p = os.path.join(data_dir, d, "store.pkl")
            if os.path.isfile(p):
                out.append({"name": d, "size_mb": round(os.path.getsize(p) / (1024 * 1024), 2)})
    return {"collections": out}


@app.get("/query")
def get_query_page(request: Request):
    q_file = os.path.join(static_dir, "query.html")
    if request.headers.get("accept") == "application/json":
        return {
            "endpoint": "POST /query",
            "description": "Query an indexed collection to retrieve evidence chunks and a grounded answer.",
            "usage": "Send a JSON POST request with 'collection_name' and 'query'.",
            "interactive_docs": "/docs"
        }
    if os.path.exists(q_file):
        return FileResponse(q_file)
    return {"endpoint": "POST /query", "interactive_docs": "/docs"}

@app.post("/index")
async def index(
    request: Request,
    collection_name: str = Form(None),
    file: UploadFile = File(None)
):
    """multipart/form-data: collection_name + a zip upload under ANY field name."""
    form = None
    try:
        form = await request.form()
    except Exception:
        pass

    coll = collection_name
    if not coll and form:
        for key in ("collection_name", "collection", "name", "collectionName"):
            v = form.get(key)
            if isinstance(v, str) and v.strip():
                coll = v.strip()
                break
    if not coll:
        coll = request.query_params.get("collection_name") or request.query_params.get("collection")
    if not coll:
        raise HTTPException(400, "collection_name (or collection) is required")

    target = None
    if file is not None and getattr(file, "filename", None):
        target = file
    elif form:
        for _, v in form.multi_items():
            if isinstance(v, UploadFile) and getattr(v, "filename", None):
                target = v
                break
    if target is None:
        raise HTTPException(400, "No zip file uploaded in request (checked all form fields)")

    fd, tmp = tempfile.mkstemp(suffix=".zip")
    try:
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(target.file, f)
        # run the blocking indexer in a worker thread so /query and /docs stay responsive
        stats = await run_in_threadpool(index_zip, tmp, coll, llm=llm)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"indexing failed: {type(e).__name__}: {e}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return {"status": "success", "collection_name": coll, **stats}


@app.post("/query")
def query(q: Q):
    coll = q.collection_name
    query_str = q.query
    if not coll or not query_str:
        raise HTTPException(400, "Both collection_name and query are required")
    try:
        return engine.query(coll, query_str)
    except CollectionNotFoundError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f"Query error: {type(e).__name__}: {e}")
