"""Submit one private CUDA smoke round using six individually delegated tokens."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from urllib.parse import urljoin, urlsplit

from tools.build_kaggle_operator_smoke import SOURCE
from tools.kaggle_parallel_vision import (
    TERMINAL, digest, get_existing, normalize_kernel_ref, notebook_fingerprint,
    now, status_request, write_json,
)


SCHEMA = "kaggle_oauth_smoke_v1"
ACCELERATOR = "NvidiaTeslaT4"
ROUND = re.compile(r"portal-oauth-gpu-smoke-\d{8}t\d{6}z-[0-9a-f]{6}")
OWNER = re.compile(r"[a-z0-9_][a-z0-9_-]{0,63}")
ARTIFACT_LIMIT = 16384
UNCERTAIN = {"SAVE_INTENT", "AMBIGUOUS"}


@contextmanager
def oauth_client(_owner, token):
    """Bind the SDK to the validated token and the production service."""
    from kagglesdk import KaggleClient
    from kagglesdk.kaggle_env import KaggleEnv

    if not isinstance(token, str) or not token.strip():
        raise ValueError("Owner authorization is unavailable")
    with KaggleClient(env=KaggleEnv.PROD, api_token=token) as client:
        session = client.http_client()._session
        session.trust_env = False
        raw_send = session.send

        def bounded_send(request, **options):
            options.update(timeout=(5, 15), allow_redirects=False)
            return raw_send(request, **options)

        session.send = bounded_send
        yield client


def notebook_source(run_id):
    code = f"# OAuth smoke round: {run_id}\n" + SOURCE
    return json.dumps({
        "cells": [{"cell_type": "code", "id": "cuda-smoke", "metadata": {},
                   "source": code, "outputs": [], "execution_count": None}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


def save_request(ref, title, source):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    request = ApiSaveKernelRequest()
    request.slug, request.new_title, request.text = ref, title, source
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_tpu, request.enable_internet = True, True, False, False
    request.machine_shape = ACCELERATOR
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.dataset_data_sources = []
    request.kernel_data_sources = []
    request.competition_data_sources = []
    request.model_data_sources = []
    return request


def verify_version(client, ref, fingerprint):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = ref.split("/", 1)
    request.version_label = "v1"
    found = client.kernels.kernels_api_client.get_kernel(request)
    metadata = found.metadata
    normalize_kernel_ref(metadata.ref, ref)
    sources = ("dataset_data_sources", "kernel_data_sources", "competition_data_sources", "model_data_sources")
    if (metadata.current_version_number != 1 or not metadata.is_private
            or not (metadata.enable_gpu or metadata.machine_shape == ACCELERATOR)
            or metadata.enable_internet or any(getattr(metadata, field) for field in sources)
            or notebook_fingerprint(found.blob.source) != fingerprint):
        raise ValueError("Kaggle did not verify the expected private notebook version")


def download_summary(url):
    import requests

    with requests.Session() as session:
        session.trust_env = False
        for _ in range(4):
            parsed = urlsplit(url)
            host = parsed.hostname or ""
            if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443)
                    or not (host in {"kaggle.com", "www.kaggle.com", "api.kaggle.com", "storage.googleapis.com"}
                            or host.endswith((".storage.googleapis.com", ".kaggleusercontent.com")))):
                raise ValueError("Unexpected Kaggle artifact URL")
            with session.get(url, stream=True, timeout=(5, 15), allow_redirects=False) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                data = bytearray()
                for block in response.iter_content(chunk_size=4096):
                    data.extend(block)
                    if len(data) > ARTIFACT_LIMIT:
                        raise ValueError("Unexpected Kaggle artifact size")
                return bytes(data)
    raise ValueError("Too many Kaggle artifact redirects")


def summary_bytes(client, ref, fetch):
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = ref.split("/", 1)
    request.version_label, request.page_size = "v1", 20
    response = client.kernels.kernels_api_client.list_kernel_session_output(request)
    # The synthetic notebook produces only one file.
    files = [entry.url for entry in response.files if entry.file_name == "summary.json"]
    if not files:
        raise FileNotFoundError("CUDA output is not available yet")
    if len(files) != 1 or response.next_page_token:
        raise ValueError("Unexpected CUDA output listing")
    return fetch(files[0])


def summary_devices(raw):
    if len(raw) > ARTIFACT_LIMIT:
        raise ValueError("CUDA proof exceeds the expected size")
    result = json.loads(raw)
    devices = result.get("devices") if isinstance(result, dict) and result.get("status") == "passed" else None
    if not isinstance(devices, list) or not 1 <= len(devices) <= 16:
        raise ValueError("CUDA proof is missing GPU results")
    names = []
    for index, device in enumerate(devices):
        if (not isinstance(device, dict) or type(device.get("index")) is not int or device["index"] != index
                or device.get("checksum") != 1240 or not isinstance(device.get("name"), str)
                or not device["name"].strip() or len(device["name"]) > 160 or not device["name"].isprintable()):
            raise ValueError("CUDA proof has an unexpected device or checksum")
        names.append(device["name"])
    measured = result.get("measured_at_utc")
    if not isinstance(measured, str) or not datetime.fromisoformat(measured).tzinfo:
        raise ValueError("CUDA proof lacks a timestamp")
    return names


class OAuthSmoke:
    def __init__(self, directory, accounts, access_token, *, client=oauth_client, fetch=download_summary):
        self.directory = Path(directory)
        self.accounts = tuple(accounts)
        if len(self.accounts) != 6 or len(set(self.accounts)) != 6 or not all(OWNER.fullmatch(owner) for owner in self.accounts):
            raise ValueError("The smoke round requires six distinct project accounts")
        self.access_token = access_token
        self.client = client
        self.fetch = fetch
        self._lock = Lock()
        self._worker = None

    def _round_path(self, run_id):
        if not isinstance(run_id, str) or not ROUND.fullmatch(run_id):
            raise ValueError("Unexpected smoke round identifier")
        return self.directory / run_id / "round.json"

    def _read(self):
        latest = self.directory / "latest.json"
        if not latest.exists():
            return None
        run_id = json.loads(latest.read_text(encoding="utf-8"))["id"]
        state = json.loads(self._round_path(run_id).read_text(encoding="utf-8"))
        if (state["schema"] != SCHEMA or state["id"] != run_id
                or [row["owner"] for row in state["runs"]] != list(self.accounts)
                or any(row["ref"] != f"{row['owner']}/{run_id}" for row in state["runs"])):
            raise ValueError("Unexpected smoke round state")
        return state

    def _busy(self):
        return self._worker is not None and self._worker.is_alive()

    def _snapshot(self, state):
        if state is None:
            return None
        runs = state["runs"]
        statuses = {row["status"] for row in runs}
        busy = self._busy()
        if busy and "PREFLIGHT" in statuses:
            phase = "submitting" if statuses & UNCERTAIN else "preparing"
        elif statuses & UNCERTAIN:
            phase = "submitting" if busy and "SAVE_INTENT" in statuses else "ambiguous"
        elif any(self._needs_check(row) for row in runs):
            phase = "running"
        elif statuses <= {"PREFLIGHT", "NOT_SUBMITTED"}:
            phase = "preflight_failed"
        else:
            phase = "finished"
        fields = ("owner", "ref", "version", "status", "cuda_verified", "devices", "check_status",
                  "checked_at", "artifact_sha256")
        return {"id": state["id"], "phase": phase,
                "runs": [{key: row[key] for key in fields if key in row} for row in runs]}

    def snapshot(self):
        with self._lock:
            return self._snapshot(self._read())

    def _write_update(self, run_id, owner, **fields):
        with self._lock:
            state = self._read()
            if state is None or state["id"] != run_id:
                raise RuntimeError("Smoke round changed")
            state["runs"][self.accounts.index(owner)].update(fields)
            path = self._round_path(run_id)
            write_json(path, state)
            if fields.get("status") == "SAVE_INTENT":
                with path.open("r+b") as journal:
                    os.fsync(journal.fileno())

    def _launch(self, target, *args):
        self._worker = Thread(target=target, args=args, daemon=True)
        self._worker.start()

    def start(self):
        with self._lock:
            if self._read() is not None:
                raise RuntimeError("An existing smoke round is already registered")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dt%H%M%Sz")
            title = f"Portal OAuth GPU smoke {stamp}-{token_hex(3)}"
            run_id = title.lower().replace(" ", "-")
            source = notebook_source(run_id)
            state = {"schema": SCHEMA, "id": run_id, "title": title, "source": source,
                     "fingerprint": notebook_fingerprint(source), "created_at": now(),
                     "runs": [{"owner": owner, "ref": f"{owner}/{run_id}", "version": None,
                               "status": "PREFLIGHT", "cuda_verified": False, "devices": []}
                              for owner in self.accounts]}
            path = self._round_path(run_id)
            path.parent.mkdir(parents=True, exist_ok=False)
            write_json(path, state)
            write_json(self.directory / "latest.json", {"id": run_id})
            self._launch(self._submit_round, state)
            return self._snapshot(state)

    def _preflight(self, row):
        owner, ref = row["owner"], row["ref"]
        try:
            token = self.access_token(owner)
            with self.client(owner, token) as client:
                if get_existing(client, {"account": owner, "kernel_slug": ref}):
                    return None
            return token
        except Exception:
            return None

    def _submit_round(self, state):
        rows = state["runs"]
        with ThreadPoolExecutor(max_workers=len(rows)) as pool:
            tokens = list(pool.map(self._preflight, rows))
            if not all(tokens):
                for row, token in zip(rows, tokens, strict=True):
                    self._write_update(state["id"], row["owner"], status="NOT_SUBMITTED",
                                       check_status="round_blocked" if token else "preflight_failed")
                return
            list(pool.map(self._submit_one, (state for _ in rows), rows, tokens))

    def _submit_one(self, state, row, token):
        run_id, owner, ref = state["id"], row["owner"], row["ref"]
        attempted = False
        try:
            request = save_request(ref, state["title"], state["source"])
            with self.client(owner, token) as client:
                # Keep the state written before SaveKernel so a lost response is reconcilable.
                self._write_update(run_id, owner, status="SAVE_INTENT", attempted_at=now())
                attempted = True
                response = client.kernels.kernels_api_client.save_kernel(request)
                normalize_kernel_ref(response.ref, ref)
                if (response.version_number != 1 or response.error or response.invalid_dataset_sources
                        or response.invalid_kernel_sources or response.invalid_competition_sources
                        or response.invalid_model_sources):
                    raise ValueError("Kaggle did not confirm the expected submission")
                self._write_update(run_id, owner, version=1, status="SUBMITTED")
                self._observe(client, state, row)
        except Exception:
            self._write_update(run_id, owner, status="AMBIGUOUS" if attempted else "NOT_SUBMITTED",
                               check_status="unavailable")
            if attempted:
                self._refresh_one(state, row, token)

    @staticmethod
    def _needs_check(row):
        if row["status"] == "COMPLETE":
            return not row["cuda_verified"] and row.get("check_status") != "proof_invalid"
        return row["status"] not in TERMINAL | {"PREFLIGHT", "NOT_SUBMITTED"}

    def refresh(self):
        with self._lock:
            state = self._read()
            if state is not None and not self._busy():
                rows = [row for row in state["runs"] if self._needs_check(row)]
                if rows:
                    self._launch(self._refresh_round, state, rows)
            return self._snapshot(state)

    def _refresh_round(self, state, rows):
        with ThreadPoolExecutor(max_workers=len(rows)) as pool:
            list(pool.map(self._refresh_one, (state for _ in rows), rows))

    def _refresh_one(self, state, row, token=None):
        owner = row["owner"]
        try:
            with self.client(owner, token or self.access_token(owner)) as client:
                self._observe(client, state, row)
        except Exception:
            self._write_update(state["id"], owner, check_status="unavailable", checked_at=now())

    def _observe(self, client, state, row):
        run_id, owner, ref = state["id"], row["owner"], row["ref"]
        verify_version(client, ref, state["fingerprint"])
        result = status_request(client, {"kernel_slug": ref}, 1)
        fields = {"version": 1, "status": result["status"], "checked_at": result["checked_at"],
                  "check_status": "verified"}
        if result["status"] == "COMPLETE" and not row["cuda_verified"]:
            self._write_update(run_id, owner, **fields)
            try:
                raw = summary_bytes(client, ref, self.fetch)
                names = summary_devices(raw)
            except (ValueError, TypeError):
                fields["check_status"] = "proof_invalid"
            except Exception:
                fields["check_status"] = "proof_pending"
            else:
                self._save_artifact(run_id, owner, raw)
                fields.update(cuda_verified=True, devices=names, artifact_sha256=digest(raw))
        self._write_update(run_id, owner, **fields)

    def _save_artifact(self, run_id, owner, raw):
        directory = self._round_path(run_id).parent
        destination = directory / f"{owner}-summary.json"
        if destination.exists():
            if destination.read_bytes() != raw:
                raise ValueError("Previously retained CUDA output has changed")
            return
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            temporary.write(raw)
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            os.replace(temporary.name, destination)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
