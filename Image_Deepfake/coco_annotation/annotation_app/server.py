"""Serve the COCO image annotation workspace with Python and SQLite."""

import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache, partial
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.parse import parse_qs, unquote, urlsplit


from coco_captions import CAPTIONS, ROOT, read_annotations
WEB = Path(__file__).resolve().parent / "web"
REVIEW_PER_PAIR = 5
MODELS = {
    "flux3": "FLUX 3",
    "qwen": "Qwen-Image-2.1",
    "sensenova": "SenseNova U1.6",
    "moss": "MOSS-Image-SFT",
}
OUTPUTS = ("generation_out_local", "generation_out_local_extra")
FILENAME = re.compile(r"([0-9]+)_([0-9]+)\.png")
ANNOTATOR = re.compile(r"[0-9a-f]{32}")
REFERENCE = re.compile(r"\[@([1-9][0-9]*)\]")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class RequestError(ValueError):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def load_dataset(root, caption_file=CAPTIONS, outputs=OUTPUTS):
    items = []
    paths = {}
    caption_ids = set()
    for model in MODELS:
        for output in outputs:
            folder = (root / output / model / "images").resolve()
            if not folder.is_relative_to(root):
                raise ValueError(f"Image output must be inside the dataset directory: {folder}")
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                match = FILENAME.fullmatch(path.name)
                if not match or not path.is_file():
                    continue
                caption_id, sample_index = map(int, match.groups())
                key = f"{model}:{caption_id}:{sample_index}"
                if key in paths:
                    raise ValueError(f"Duplicate image {key}: {paths[key]} and {path}")
                items.append({
                    "id": key,
                    "model": model,
                    "caption_id": caption_id,
                    "sample_index": sample_index,
                    "file": path.relative_to(root).as_posix(),
                })
                paths[key] = path
                caption_ids.add(caption_id)

    if not items:
        raise ValueError(f"No generated PNGs in {root}")
    captions = {row["id"]: row["caption"] for row in read_annotations(caption_file) if row["id"] in caption_ids}
    missing = caption_ids - captions.keys()
    if missing:
        raise ValueError(f"Missing captions for {len(missing)} COCO IDs, starting with {min(missing)}")
    model_order = {model: index for index, model in enumerate(MODELS)}
    items.sort(key=lambda item: (item["caption_id"], item["sample_index"], model_order[item["model"]]))
    return items, paths, captions


def select_review_images(items, handled, drafts, limit):
    pairs = defaultdict(list)
    for item in items:
        pairs[item["caption_id"], item["model"]].append(item)

    def priority(item):
        image_id = item["id"]
        state = 0 if image_id in handled else 1 if image_id in drafts else 2
        # Fresh pairs for the same prompt use the same sample indices across models.
        order = sha256(f'{item["caption_id"]}:{item["sample_index"]}'.encode()).digest()
        return state, order

    return [
        item["id"]
        for images in pairs.values()
        for item in sorted(images, key=priority)[:limit]
    ]


def load_translations(path):
    translations = {}
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    translations[row["annotator_id"], row["image_id"]] = row
    except FileNotFoundError:
        pass
    return translations


class AnnotationStore:
    def __init__(self, root, database, review_per_pair=REVIEW_PER_PAIR, caption_file=CAPTIONS, outputs=OUTPUTS):
        self.items, self.paths, self.captions = load_dataset(root, caption_file, outputs)
        self.translations = load_translations(root / "annotation_exports" / "annotations_completed_en.jsonl")
        self.review_per_pair = review_per_pair
        self.by_id = {item["id"]: item for item in self.items}
        self.database = database
        database.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS annotations (
                    annotator_id TEXT NOT NULL,
                    image_id TEXT NOT NULL,
                    annotator_name TEXT NOT NULL,
                    note TEXT NOT NULL,
                    refs TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    saved_at TEXT NOT NULL,
                    submitted_at TEXT,
                    status TEXT NOT NULL DEFAULT 'completed' CHECK (status IN ('draft', 'completed', 'skipped')),
                    PRIMARY KEY (annotator_id, image_id)
                )
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(annotations)")}
            if "submitted_at" not in columns:
                connection.execute("ALTER TABLE annotations ADD COLUMN submitted_at TEXT")
            if "status" not in columns:
                connection.execute(
                    "ALTER TABLE annotations ADD COLUMN status TEXT NOT NULL DEFAULT 'completed' "
                    "CHECK (status IN ('draft', 'completed', 'skipped'))"
                )

            connection.execute("""
                CREATE TABLE IF NOT EXISTS workspace (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    annotator_id TEXT NOT NULL
                )
            """)
            connection.execute("""
                INSERT OR IGNORE INTO workspace (id, annotator_id)
                VALUES (1, COALESCE(
                    (SELECT annotator_id FROM annotations GROUP BY annotator_id
                     ORDER BY count(*) DESC, annotator_id LIMIT 1),
                    lower(hex(randomblob(16)))
                ))
            """)
            self.workspace_annotator = connection.execute(
                "SELECT annotator_id FROM workspace WHERE id = 1"
            ).fetchone()["annotator_id"]

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.database, timeout=10)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                yield connection

    def resume_annotator(self, previous):
        if previous and previous != self.workspace_annotator:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT 1 FROM annotations WHERE annotator_id = ? LIMIT 1", (previous,)
                ).fetchone()
            if row:
                return previous
        return self.workspace_annotator

    def states(self, annotator):
        by_status = {"completed": [], "skipped": [], "draft": []}
        with self.connect() as connection:
            for row in connection.execute(
                "SELECT image_id, status FROM annotations WHERE annotator_id = ?", (annotator,)
            ):
                if row["image_id"] in self.by_id:
                    by_status[row["status"]].append(row["image_id"])
        return by_status

    def get(self, annotator, image_id):
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM annotations WHERE annotator_id = ? AND image_id = ?",
                (annotator, image_id),
            ).fetchone()
        if row is None:
            return {"note": "", "references": [], "version": 0, "status": "draft"}

        result = self.record(row)
        translation = self.translations.get((annotator, image_id))
        if translation is not None and result["status"] == "completed":
            result["translation"] = {
                "note": translation["note"],
                "stale": (translation["version"], translation["saved_at"]) != (result["version"], result["saved_at"]),
            }
        return result

    def save(self, annotator, image_id, name, note, points, version, status):
        saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT version FROM annotations WHERE annotator_id = ? AND image_id = ?",
                (annotator, image_id),
            ).fetchone()
            if version != (previous["version"] if previous else 0):
                raise RequestError("다른 탭이나 기기에서 먼저 저장했어요. 내용을 복사한 뒤 새로고침해 주세요.", HTTPStatus.CONFLICT)
            connection.execute("""
                INSERT INTO annotations (
                    annotator_id, image_id, annotator_name, note, refs, version, saved_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (annotator_id, image_id) DO UPDATE SET
                    annotator_name = excluded.annotator_name, note = excluded.note,
                    refs = excluded.refs, version = excluded.version, saved_at = excluded.saved_at,
                    status = excluded.status
            """, (annotator, image_id, name, note, json.dumps(points), version + 1, saved_at, status))
        return {"version": version + 1, "saved_at": saved_at, "status": status}

    @staticmethod
    def record(row):
        result = dict(row)
        result["references"] = json.loads(result.pop("refs"))
        return result

    def export(self):
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM annotations ORDER BY image_id, annotator_id")
            return b"".join(
                encode({
                    **item, **self.record(row),
                    "caption": self.captions[item["caption_id"]],
                }) + b"\n"
                for row in rows
                if (item := self.by_id.get(row["image_id"]))
            )


@lru_cache(maxsize=512)
def thumbnail(path, modified):
    try:
        from PIL import Image
        with Image.open(path) as source:
            source.thumbnail((112, 112))
            buffer = io.BytesIO()
            source.convert("RGB").save(buffer, format="JPEG", quality=78)
            return buffer.getvalue()
    except (ImportError, OSError):
        return None


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def validate_annotator(value):
    if not isinstance(value, str) or not ANNOTATOR.fullmatch(value):
        raise RequestError("작성자 ID가 올바르지 않아요.")
    return value


def validate_references(raw, note):
    if not isinstance(raw, list) or len(raw) > 512:
        raise RequestError("이미지 참조 목록이 올바르지 않아요.")
    points = {}
    for point in raw:
        if not isinstance(point, dict):
            raise RequestError("이미지 참조 형식이 올바르지 않아요.")
        ref = point.get("id")
        xy = (point.get("x"), point.get("y"))
        if type(ref) is not int or not 1 <= ref <= 1_000_000 or ref in points:
            raise RequestError("이미지 참조 번호가 올바르지 않아요.")
        if not all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in xy):
            raise RequestError("이미지 좌표는 0과 1 사이여야 해요.")
        points[ref] = {"id": ref, "x": xy[0], "y": xy[1]}
    used_refs = dict.fromkeys(REFERENCE.findall(note))
    by_token = {str(ref): point for ref, point in points.items()}
    if not used_refs.keys() <= by_token.keys():
        raise RequestError("텍스트에 연결된 위치가 없는 참조가 있어요.")
    return [by_token[ref] for ref in used_refs]


class AnnotationHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, store, **kwargs):
        self.store = store
        super().__init__(*args, **kwargs)

    def headers_for(self, content_type, length, disposition=None, cache="no-store"):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.end_headers()

    def data(self, value):
        data = encode(value)
        self.headers_for("application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def error(self, exc):
        data = encode({"error": str(exc)})
        self.send_response(exc.status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def file(self, path, content_type, cache="no-store"):
        try:
            stream = path.open("rb")
        except FileNotFoundError as error:
            raise RequestError("파일을 찾을 수 없어요.", HTTPStatus.NOT_FOUND) from error
        with stream:
            self.headers_for(content_type, path.stat().st_size, cache=cache)
            shutil.copyfileobj(stream, self.wfile)

    def thumb(self, path):
        try:
            modified = path.stat().st_mtime_ns
        except FileNotFoundError as error:
            raise RequestError("파일을 찾을 수 없어요.", HTTPStatus.NOT_FOUND) from error
        data = thumbnail(path, modified)
        if data is None:
            self.file(path, "image/png", cache="private, max-age=3600")
        else:
            self.headers_for("image/jpeg", len(data), cache="private, max-age=3600")
            self.wfile.write(data)

    def image_id(self, key):
        if not isinstance(key, str) or key not in self.store.by_id:
            raise RequestError("이미지를 찾을 수 없어요.", HTTPStatus.NOT_FOUND)
        return key

    def do_GET(self):
        try:
            self.get_route()
        except RequestError as error:
            self.error(error)

    def get_route(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            self.file(WEB / filename, content_type)
        elif path.startswith("/images/"):
            key = self.image_id(unquote(path.removeprefix("/images/")))
            self.file(self.store.paths[key], "image/png", cache="private, max-age=3600")
        elif path.startswith("/thumbnails/"):
            key = self.image_id(unquote(path.removeprefix("/thumbnails/")))
            self.thumb(self.store.paths[key])
        elif path == "/api/catalog":
            if "annotator" in query:
                annotator = validate_annotator(query["annotator"][0])
            else:
                previous = query.get("previous_annotator", [""])[0]
                annotator = self.store.resume_annotator(previous if ANNOTATOR.fullmatch(previous) else None)
            states = self.store.states(annotator)
            completed, skipped = states["completed"], states["skipped"]
            review_ids = select_review_images(
                self.store.items, set(completed) | set(skipped), set(states["draft"]),
                self.store.review_per_pair,
            )
            self.data({
                "annotator_id": annotator,
                "items": self.store.items, "captions": self.store.captions,
                "models": MODELS, "reviewed": completed, "skipped": skipped,
                "review_ids": review_ids, "review_per_pair": self.store.review_per_pair,
            })
        elif path == "/api/annotation":
            annotator = validate_annotator(query.get("annotator", [None])[0])
            image_id = self.image_id(query.get("image", [None])[0])
            self.data(self.store.get(annotator, image_id))
        elif path == "/api/export":
            data = self.store.export()
            self.headers_for("application/x-ndjson; charset=utf-8", len(data), 'attachment; filename="annotations.jsonl"')
            self.wfile.write(data)
        else:
            raise RequestError("페이지를 찾을 수 없어요.", HTTPStatus.NOT_FOUND)

    def do_PUT(self):
        try:
            if urlsplit(self.path).path != "/api/annotation":
                raise RequestError("페이지를 찾을 수 없어요.", HTTPStatus.NOT_FOUND)
            if self.headers.get_content_type() != "application/json":
                raise RequestError("JSON 요청만 저장할 수 있어요.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 262_144:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeError) as error:
                raise RequestError("저장할 내용을 읽을 수 없어요.") from error
            key = self.image_id(body.get("image_id"))
            annotator = validate_annotator(body.get("annotator_id"))
            name, note, version = body.get("annotator_name"), body.get("note"), body.get("version")
            if not isinstance(name, str) or len(name) > 80 or not isinstance(note, str) or len(note) > 20_000:
                raise RequestError("작성자 이름이나 메모가 너무 길거나 올바르지 않아요.")
            if type(version) is not int or version < 0:
                raise RequestError("저장 버전이 올바르지 않아요.")
            if body.get("submit"):
                raise RequestError("화면을 새로고침한 뒤 넘기기를 사용해 주세요.", HTTPStatus.CONFLICT)
            status = body.get("status", "draft")
            if status not in ("draft", "completed", "skipped"):
                raise RequestError("작성 상태가 올바르지 않아요.")
            points = validate_references(body.get("references"), note)
            self.data(self.store.save(annotator, key, name.strip(), note, points, version, status))
        except RequestError as error:
            self.error(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT)
    parser.add_argument("--captions", type=Path, default=CAPTIONS)
    parser.add_argument("--outputs", nargs="+", default=OUTPUTS, help="Image batch directories within --dataset-dir.")
    parser.add_argument("--db", type=Path, default=ROOT / "annotation_app" / "annotations.sqlite3")
    parser.add_argument("--review-per-pair", type=int, default=REVIEW_PER_PAIR,
                        help="Number of images per model and COCO caption")
    args = parser.parse_args()
    if args.review_per_pair < 1:
        parser.error("--review-per-pair must be positive")

    store = AnnotationStore(args.dataset_dir.resolve(), args.db.resolve(), args.review_per_pair,
                            args.captions.resolve(), args.outputs)
    with ThreadingHTTPServer((args.host, args.port), partial(AnnotationHandler, store=store)) as server:
        print(f"Annotation server · http://{args.host}:{server.server_port} · {len(store.items):,} images", flush=True)
        print(f"SQLite · {store.database}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
