# Agent 职责与调用流程

2026-11-27：super_agent 在一次模型调用中识别意图；判定为闲聊、通用知识、翻译、写作或图片理解时，同一响应直接给出最终答案。业务请求仍交给对应子 agent，因此会在路由调用后继续原有工具流程。两个子 agent 按数据归属划分。

| Agent | 职责 | 工具 / 执行方式 |
| --- | --- | --- |
| super_agent | 意图识别、闲聊、通用知识、翻译、写作、图片理解、分派组合问题 | 一次结构化模型调用；闲聊答案随路由结果直接返回，不挂载业务工具 |
| database_agent | Java 平台数据库查询、统计分析、图表，以及日报周报 | `tools.json` 全部29个 Java 工具；配置 MinIO 且问题需要图表时追加本地 `render_chart`；日报周报走内部固定流程 |
| knowledge_agent | DJI 上云 API 网页知识、产品支持与错误码 | 本地 `search_knowledge`；产品支持用 Milvus 稠密 + Python BM25 + RRF；明确错误码精确查询原 MySQL 手册库 |

```text
聊天入口
  ├─ 日报 / 周报关键词 → database_agent 报表工作流 → Java统计 → PDF + 模型总结
  ├─ 故障码 / 错误码 + 独立六位数字 → knowledge_agent 精确查询 → 手册原文
  └─ super_agent 单次模型调用：识别意图
       ├─ super  → 同次调用生成并返回闲聊与通用问题答案
       ├─ database_agent → Java工具往返 → 数据回答 / 本地图表
       └─ knowledge_agent → 本地知识工具 → 原文与来源回填 → 有出处的回答
```

只有日报周报和明确错误码直接跳过 super 的模型识别；报表总结仍调用所选模型，错误码原文不需要模型。闲聊由一次 super 调用完成路由与回答；启用超长历史压缩时，摘要仍可能额外调用模型。错误码还附带其他独立请求时，先查原文，再分派其余请求。报表附带独立网页问题时，先完成报表，再直接让 knowledge_agent 检索和回答；不会经过 super，也不会把 M5TD 等型号数字当作报告日期。

普通业务与网页的组合请求由 super 返回 database_agent 和独立 `knowledge_query`，knowledge_agent 先检索网页资料，database_agent 使用资料和 Java 数据完成回答。工具回传时沿用当前工具所属 agent；进程内保存最近128个问题的识别结果（1小时），以便组合请求在 Java 往返后重新获取所需知识资料。重启或缓存淘汰后，从用户问题重新识别知识部分，Java 工具仍由 database_agent 处理。

当前 Java 工具协议保持原样。`search_knowledge` 与 `render_chart` 都由 Python 执行，不下发 Java。图表工具沿用现有单数名称 `render_chart`，即架构讨论中的生图能力。显式传入 tools / tool_choice 的调用方继续使用自带工具协议。

## 代码位置

| 文件 | 用途 |
| --- | --- |
| `super_agent.py` | 快捷路由、结构化 Intent、当前工具所属 agent |
| `database_agent.py` | 数据库 agent 和内部 report 能力 |
| `knowledge_agent.py` | 上云 API 知识 agent 和精确错误码能力 |
| `../app.py` | 模型意图识别、HTTP入口、Java往返、本地工具执行与 SSE |
| `../rag/knowledge/search.py` | 固定发布版本、融合检索、分页、降级与并发限制 |
| `../prompts/database_agent.json`、`knowledge_agent.json` | 两个子 agent 的职责和回答规则 |
| `../prompts/super_agent.json`、`intent_router.json` | super 闲聊提示词和意图识别规则 |

`general_agent.py` / `Agents.general` 保留为 database_agent 的兼容名称；`report_agent.py` 是 database_agent 的内部报表能力，`repair_agent.py` 是 knowledge_agent 使用的错误码规则与原文查询模块，不再表示额外的同级子 agent。

## 网页索引与配置

保留已发布的产品支持语料、Milvus collection 和 Python BM25 文件，不重建或迁移数据。每路默认20条，RRF 使用 `1/(60+rank)`，最终最多5条；完整三段编码与 `domain=…` 等字段值先约束到精确匹配的批准正文，避免相近数字记录代答；完整列举使用批准语料分页，默认25条一页。错误码原库不迁移到向量库。

配置位于 `../rag/knowledge/.env`，示例为 `config.example.env`；`KNOWLEDGE_ENABLED=false` 可停用网页检索。未就绪、单路故障、版本不匹配通过工具结果反馈，模型不得编造缺失资料。详细配置和 CLI 见 `../rag/knowledge/README.md`。

验证：

```powershell
python -m unittest test_agent_architecture test_agent_routing -q
python -m unittest discover -s rag/tests -q
python -m unittest discover -s report/tests -q
python -m rag.knowledge.build_index search "M5TD 用什么网关上云" --route hybrid
```

## 本次验证范围

已通过本地 Ollama 的普通聊天和产品支持检索端到端验证；真实流式聊天已核验 `domain=9` 的机场4上云方式；模型改写查询时由工具执行层保留原始字段值和完整编码。真实 BGE + Milvus + BM25 返回 M5TD 配套网关原文，`product-support-0006` 为两路首条；`domain=9` 命中 `product-support-0042`，完整编码查询排除相近数字，完整语料分页读取74条。远端通道、Java往返、报表与图表流程采用模拟上游和存储验证；不代表已完成真实Java业务库、真实MinIO上传或远端模型的联调。真实问题集 Recall@5 与上线阈值仍在计划中，不能把个别问法成功作为整库质量验收。
