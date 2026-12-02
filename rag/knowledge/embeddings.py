"""Use the existing BGE HTTP service, validating inputs before it can truncate."""

from hashlib import sha256
import math

import httpx

from .config import KnowledgeSettings
from .corpus import IndexingError


class BGEClient:
    def __init__(self, settings: KnowledgeSettings, client: httpx.Client | None = None):
        from tokenizers import Tokenizer
        self.settings = settings
        try:
            data = settings.tokenizer_path.read_bytes()
            self.tokenizer = Tokenizer.from_str(data.decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise IndexingError("无法加载 BGE 服务所用的本地 tokenizer.json，请检查 KNOWLEDGE_TOKENIZER_PATH。") from exc
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.tokenizer_sha256 = sha256(data).hexdigest()
        self.client = client or httpx.Client(timeout=settings.bge_timeout, trust_env=False)
        self.owns_client = client is None

    def close(self):
        if self.owns_client:
            self.client.close()

    @property
    def configuration(self) -> dict:
        return {"model": self.settings.bge_model, "dimension": self.settings.bge_dimension,
                "revision": self.settings.bge_revision,
                "max_tokens": self.settings.bge_max_tokens, "normalize": True,
                "tokenizer_sha256": self.tokenizer_sha256, "protocol": "openai-dense-v1"}

    def token_lengths(self, texts: list[str]) -> list[int]:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise IndexingError("BGE 输入必须是非空文本列表。")
        lengths = [len(encoding.ids) for encoding in self.tokenizer.encode_batch(texts, add_special_tokens=True)]
        too_long = [(index + 1, count) for index, count in enumerate(lengths) if count > self.settings.bge_max_tokens]
        if too_long:
            raise IndexingError(f"BGE 输入超过 {self.settings.bge_max_tokens} token，未调用服务：{too_long}。请先调整并重新核验。")
        return lengths

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.token_lengths(texts)
        vectors = []
        size = self.settings.bge_batch_size
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            try:
                response = self.client.post(self.settings.bge_url.rstrip("/") + "/v1/embeddings", json={"input": batch})
                response.raise_for_status()
                body = response.json()
                if body.get("model") != self.settings.bge_model:
                    raise IndexingError("BGE 响应模型名称与配置不一致。")
                data = body["data"]
                if len(data) != len(batch) or {item["index"] for item in data} != set(range(len(batch))):
                    raise IndexingError("BGE 返回的数量或 index 不匹配。")
                for item in sorted(data, key=lambda item: item["index"]):
                    vector = item["embedding"]
                    if (len(vector) != self.settings.bge_dimension or
                            any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                                not math.isfinite(value) for value in vector)):
                        raise IndexingError("BGE 返回的向量维度或数值无效。")
                    norm = math.sqrt(sum(value * value for value in vector))
                    if norm <= 1e-12:
                        raise IndexingError("BGE 返回了零向量。")
                    vectors.append([float(value / norm) for value in vector])
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                raise IndexingError("BGE 编码失败，请检查本地服务及响应格式。") from exc
        return vectors
