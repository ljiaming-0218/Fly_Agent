"""CLI for explicit approval, dual-index builds, validation and per-route smoke tests."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

from .config import DIRECTORY, load_settings
from .corpus import IndexingError, approve_review, build_lock
from .releases import build_release, migrate_source_fields, search_index, validate_active


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="构建已批准网页语料的 BGE/Milvus 与 Python BM25 两路索引。")
    parser.add_argument("--config", type=Path, help="知识库 .env 路径")
    commands = parser.add_subparsers(dest="command", required=True)
    default = DIRECTORY / "review" / "product-support.review.md"
    approve = commands.add_parser("approve", help="仅在用户明确确认后记录文本批准状态")
    approve.add_argument("--review", type=Path, default=default)
    approve.add_argument("--evidence", required=True, help="记录用户明确确认的依据")
    build = commands.add_parser("build", help="全量构建两路候选索引，一致性验证后发布")
    build.add_argument("--review", type=Path, default=default)
    commands.add_parser("migrate-fields", help="复用现有向量，将来源字段迁移至新集合并保留旧集合")
    commands.add_parser("validate", help="重新核对当前两路索引及版本")
    search = commands.add_parser("search", help="验证单路索引或 hybrid RRF 融合检索")
    search.add_argument("query")
    search.add_argument("--route", choices=["bm25", "dense", "hybrid"], default="bm25")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--mode", choices=["search", "list"], default="search", help="hybrid 支持完整语料分页")
    search.add_argument("--chapter")
    search.add_argument("--offset", type=int, default=0)
    args = parser.parse_args(argv)
    embedder = dense = None
    try:
        settings = load_settings(args.config)
        if args.command == "search" and args.route == "hybrid":
            from .search import KnowledgeSearch
            settings.result_limit = min(max(args.limit, 1), 20)
            result = asyncio.run(KnowledgeSearch(settings).search(args.query, args.mode, args.chapter, args.offset))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["status"] in ("ok", "not_found") else 1
        if args.command == "approve":
            with build_lock(settings.data_dir):
                result = approve_review(args.review, args.evidence)
        else:
            if args.command in {"build", "validate", "migrate-fields"} or args.route == "dense":
                from .milvus import MilvusIndex
                dense = MilvusIndex(settings)
            if args.command == "build" or (args.command == "search" and args.route == "dense"):
                from .embeddings import BGEClient
                embedder = BGEClient(settings)
            if args.command == "build":
                print("正在校验批准语料，构建并验证两路索引……", file=sys.stderr)
                result = build_release(settings, args.review, embedder, dense)
            elif args.command == "migrate-fields":
                result = migrate_source_fields(settings, dense)
            elif args.command == "validate":
                result = validate_active(settings, dense)
            else:
                result = search_index(settings, args.query, args.route, args.limit, embedder, dense)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (IndexingError, OSError, ValueError, ImportError) as exc:
        print(f"知识库操作失败：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # SDK errors may contain connection details; keep credentials out of CLI output.
        print(f"知识库操作失败（{type(exc).__name__}），请检查 Milvus/BGE 服务及配置；活动版本未切换。", file=sys.stderr)
        return 1
    finally:
        if embedder is not None:
            embedder.close()
        if dense is not None:
            dense.close()


if __name__ == "__main__":
    raise SystemExit(main())
