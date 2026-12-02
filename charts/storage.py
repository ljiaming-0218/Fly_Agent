"""Upload chart PNGs to a MinIO bucket that browsers read anonymously."""

import asyncio
import json
import threading
from datetime import datetime
from io import BytesIO
from uuid import uuid4

from minio import Minio
from minio.error import S3Error


class ChartStore:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str,
                 public_base_url: str, secure: bool = False):
        self.client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self.bucket = bucket
        self.public_base_url = public_base_url.rstrip("/")
        self._ready = False
        self._lock = threading.Lock()

    @property
    def url_prefix(self) -> str:
        return f"{self.public_base_url}/{self.bucket}/"

    def _ensure_bucket(self) -> None:
        with self._lock:
            if self._ready:
                return
            if not self.client.bucket_exists(self.bucket):
                try:
                    self.client.make_bucket(self.bucket)
                except S3Error as exc:
                    if exc.code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                        raise
            # Anonymous read of objects only; listing the bucket and writing still need the key.
            self.client.set_bucket_policy(self.bucket, json.dumps({
                "Version": "2012-10-17",
                "Statement": [{"Effect": "Allow", "Principal": {"AWS": ["*"]}, "Action": ["s3:GetObject"],
                               "Resource": [f"arn:aws:s3:::{self.bucket}/*"]}],
            }))
            self._ready = True

    def _put_file(self, content: bytes, prefix: str, suffix: str, content_type: str, filename: str | None) -> str:
        self._ensure_bucket()
        name = f"{prefix}/{datetime.now():%Y/%m}/{uuid4().hex}.{suffix}"
        disposition = "inline" if content_type == "application/pdf" else "attachment"
        options = {"metadata": {"Content-Disposition": f'{disposition}; filename="{filename}"'}} if filename else {}
        self.client.put_object(self.bucket, name, BytesIO(content), len(content), content_type=content_type, **options)
        return self.url_prefix + name

    def _put(self, png: bytes) -> str:
        return self._put_file(png, "charts", "png", "image/png", None)

    async def upload(self, png: bytes) -> str:
        """Public URL of the stored PNG; the MinIO SDK is blocking, so it runs in a worker thread."""
        return await asyncio.to_thread(self._put, png)

    async def upload_file(self, content: bytes, *, prefix: str, suffix: str, content_type: str,
                          filename: str | None = None) -> str:
        """Upload a gateway-generated artifact; file names and types are set by code."""
        return await asyncio.to_thread(self._put_file, content, prefix, suffix, content_type, filename)
