# 会话上下文压缩

Java 继续保存、传递完整聊天历史和稳定的 `user_id` / `session_id`，不用修改数据库表。网关根据本次请求的历史生成模型输入，不覆盖原始消息。

## 默认规则

| 配置项 | 默认值 |
| --- | --- |
| `CONTEXT_COMPACTION_ENABLED` | `true` |
| `CONTEXT_TRIGGER_TOKENS` | `600000` |
| `CONTEXT_SUMMARY_TOKENS` | `32000` |
| `CONTEXT_KEEP_ROUNDS` | `4` |
| `CONTEXT_SUMMARY_BATCH_TOKENS` | `200000` |
| `CONTEXT_CACHE_ENTRIES` | `128` |
| `CONTEXT_CACHE_BYTES` | `33554432` |
| `CONTEXT_CACHE_TTL_SECONDS` | `3600` |

本地模型和 DeepSeek 使用相同压缩模块与参数；摘要始终使用 `DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY`。不根据本地模型窗口缩小阈值，也不增加小模型溢出重试。短对话不会调用摘要模型。

阈值使用统一的保守估算：ASCII 约 3 字符/token，其他字符预留 1.5 token/字符，图片预留固定额度，计入系统提示词、工具定义、消息结构和当前工具链。此值不是模型原生 tokenizer 的精确计数，也不保证极端单轮请求不会溢出。

达到阈值时，把较早的历史合并为结构化摘要，优先保留最近 4 轮已完成问答正文，并额外保留当前问题的全部消息、工具调用、工具结果和 reasoning_content。保留轮次过长时，从最早的完整轮次继续纳入摘要；系统指令和当前问题不压缩。没有可以安全压缩的旧历史时，原样继续，抓取元数据标记为 `protected_input`。压缩后不设固定总长度。

摘要字段为 `goals`、`entities`、`constraints`、`facts`、`corrections`、`pending`，保存目标、设备/位置/编号、查询条件、带口径的结果、用户纠正和待办。历史工具参数与结果在摘要前保留，摘要后沿用托管 Agent 既有的旧工具消息清理；调用方自带工具的历史不做这项清理。历史图片仅概括已有文字分析，不重新识别，不把 Base64 送入摘要模型。提示词位于 `prompts/context_compaction.json`。

摘要以明确标识的历史资料消息注入，不增加新的系统权限。摘要调用不提供业务工具，要求完整 JSON、正常结束，并校验字段、非空内容和摘要预算。生成失败、截断或没有缩短输入时返回明确错误，不写入失败检查点，不静默丢弃旧历史。

## 缓存和重试

摘要检查点缓存在进程内，不依赖聊天数据库。使用用户、会话、系统指令和被覆盖历史的 SHA-256 指纹匹配。每次 Java 重传完整历史时，先验证历史前缀再复用摘要；只有压缩后的输入再次达到阈值，才把旧摘要与新增待压缩轮次合并。

重复请求复用同一检查点；编辑历史、重新生成、历史分支只复用仍匹配的前缀，不能匹配时从本次原文重建。会话内摘要更新串行，失败或取消不会保存半成品。多个内容寻址检查点允许旧请求重试和分支并存，受全局数量、字节数和过期时间限制。没有 `session_id` 时仍可压缩，但不缓存。重启后可从 Java 完整历史重建；多进程各有缓存，可能重复摘要，不共享检查点。

## 请求与观察

原始请求上限和模型输入预算分离：最多 20000 条消息、单条文本最多 4000000 字符、合计文本最多 8000000 字符，图片仍最多 4 张。上限用于接收保护，不代表模型可直接容纳这些内容。

抓取台保留 Java 原始请求；中间模型输入面板显示压缩状态、压缩前后估算 token、摘要覆盖轮数。摘要调用以 `DeepSeek context-summary /chat/completions` 独立记录，主回答展示实际压缩后输入。详细记录和 model-input JSON 中的 `context_compaction` 包含统计信息。摘要用量由该独立调用的原始响应记录，主回答的 usage 维持原协议。

修改 `.env` 或配置后重启网关生效。

验证：`python -m unittest discover -s tests -v`，以及 `python -m unittest test_context_compaction -v`。
