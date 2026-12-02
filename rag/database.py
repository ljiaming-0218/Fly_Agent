"""Bounded, parameterized, read-only access to maintenance records."""

import json
from threading import BoundedSemaphore

from .config import RagSettings
from .contracts import RagError, Record


def is_socket_timeout(exc: BaseException) -> bool:
    # PyMySQL wraps socket timeouts in OperationalError(2013); an ordinary lost
    # connection uses the same code. Inspect the exception chain, not the message.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, TimeoutError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def connect(settings: RagSettings):
    try:
        import pymysql
    except ImportError as exc:
        raise RagError(503, "mysql_driver_missing", "请先安装 rag/requirements.txt") from exc
    return pymysql.connect(
        host=settings.host, port=settings.port, user=settings.user,
        password=settings.password.get_secret_value(), database=settings.database,
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=settings.connect_timeout, read_timeout=settings.query_timeout + 2,
        write_timeout=settings.query_timeout + 2, autocommit=False, local_infile=False,
    )


class ManualDatabase:
    def __init__(self, settings: RagSettings):
        self.settings = settings
        self.slots = BoundedSemaphore(settings.max_concurrent_queries)

    def query(self, codes: list[str]) -> list[Record]:
        if not codes:
            return []
        if not self.slots.acquire(blocking=False):
            raise RagError(503, "database_busy", "手册查询繁忙，请稍后重试")
        connection = None
        try:
            connection = connect(self.settings)
            with connection.cursor() as cursor:
                cursor.execute("SET SESSION MAX_EXECUTION_TIME = %s", (self.settings.query_timeout * 1000,))
                cursor.execute("START TRANSACTION READ ONLY")
                placeholders = ",".join(["%s"] * len(codes))
                cursor.execute(
                    "SELECT r.id, r.error_code, s.category, r.fields_json, r.row_start, r.row_end, "
                    "s.source_file, s.source_sheet, s.content_sha256 "
                    "FROM maintenance_records r JOIN maintenance_sources s ON s.id = r.source_id "
                    f"WHERE r.error_code IN ({placeholders}) ORDER BY r.id LIMIT 33", tuple(codes),
                )
                rows = list(cursor.fetchall())
            if len(rows) > 32:
                raise RagError(422, "too_many_matches", "匹配的手册记录超过32条，请减少本次查询的错误码")
            records = [Record.model_validate({
                "record_id": row["id"], "error_code": row["error_code"], "category": row["category"],
                "fields": json.loads(row["fields_json"]),
                "source": {"file": row["source_file"], "sheet": row["source_sheet"],
                           "row_start": row["row_start"], "row_end": row["row_end"],
                           "sha256": row["content_sha256"]},
            }) for row in rows]
            order = {code: index for index, code in enumerate(codes)}
            return sorted(records, key=lambda item: (order[item.error_code], item.record_id))
        except RagError:
            raise
        except Exception as exc:
            code = exc.args[0] if exc.args else None
            if code in (1205, 1317, 3024) or is_socket_timeout(exc):
                raise RagError(504, "database_timeout", "手册数据库查询超时，请稍后重试") from exc
            raise RagError(503, "database_unavailable", "手册查询失败，请检查MySQL配置并执行手册导入") from exc
        finally:
            try:
                if connection is not None:
                    connection.close()
            finally:
                self.slots.release()
