# 日报 / 周报固定工作流

请求仍发送到 `POST /v1/chat/completions`，也支持 `/chat/completions`。
启用网关托管工具（默认开启），且最新用户问题包含“日报”或“周报”时，
直接进入本目录的固定工作流，跳过意图分类和历史压缩；查询与 PDF 生成完成后，
由请求所选大模型生成一段中文总结，再附上下载链接。
日报周报是 `database_agent` 的固定能力；普通统计、设备查询由 super_agent 模型识别意图后交给 database_agent，闲聊由 super_agent 直接回答，上云 API 文档由 knowledge_agent 检索。
同一问题包含“故障码/错误码+6位数字”时直接查询原有维修库，不调用模型分类，错误码不作为报告日期；最终回答先展示手册原文，再展示报告总结和 PDF 链接，JSON 格式额外包含 `repair`。
同一问题附带独立上云API网页请求时，日期仅从报表部分解析，PDF生成后直接由knowledge_agent检索并回答网页部分，仍跳过super模型分类；JSON输出中额外提供 `knowledge`。
调用方自行提供 `tools` / `tool_choice` 时仍使用调用方工具协议，不会进入固定工作流。

## 执行与日期

1. 返回 `get_current_time`，由 Java 执行，以业务后端返回的日期时间作为报告基准。
2. 根据固定清单返回统计工具调用，每批最多 8 个。Java 按原协议执行，
   将完整 assistant 消息和所有 tool 结果追加到 messages 后再次请求。
3. 本轮统计齐全后，校验日期、数值与数据结构，生成三页 PDF，上传现有 MinIO。
4. 使用请求所选模型（本地 Ollama 或 DeepSeek）生成约 150～250 字的总结，
   内容包括报告周期、巡检概况、告警与事件处置重点，然后追加真实 PDF 下载链接。
   仅发送本次报告的已校验数据、查询口径与缺失项，不发送历史对话、原始工具备注或业务工具定义，
   不让模型重新查询、计算或生成下载地址。提示词位于 `prompts/report_agent.json` 的 `summary_system`。
5. 返回总结、下载链接和结构化报告信息。工具调用阶段 `usage` 为 0，最终响应记录总结调用的 token 用量。

| 输入示例 | 统计周期 |
| --- | --- |
| `生成日报`、`今天日报` | 当天 |
| `昨天日报`、`前天日报`、`大前天日报` | 对应日期 |
| `2026-11-19 日报`、`2026年11月19日日报`、`2026.11.19 日报`、`20261119 日报` | 指定日期 |
| `生成周报`、`本周周报` | 本周一至当天 |
| `上周周报`、`上个星期周报` | 上一周周一至周日 |
| `2026-11-11 周报` | 指定日期所在的自然周，截至当天 |
| `2026-11-09 至 2026-11-15 周报` | 指定范围，最多连续 7 天 |

日报的汇总指标使用报告当日，飞行趋势、告警趋势及事件处置使用截至报告日的近 7 天。
周报的所有章节使用报告周范围。开始日、结束日均包含在内。
包含当天的报告注明“数据截至取数时间”，不会把未结束周期当作完整周期。
同一问题包含“日报”和“周报”时，分别生成两种报告，按“日报总结、日报 PDF、周报总结、周报 PDF”的顺序返回。
重复提及同一种报告只生成一次，例如 `生成日报总结+日报pdf+周报总结+周报pdf`。
默认日报统计当天，周报统计本周一至当天；也可分别指定周期，例如 `生成昨天日报和上周周报`。
相同工具和参数的统计查询在两份报告之间复用，每批仍最多 8 个工具调用。
不支持的日期表达、未来日期、多日报表、机场/设备局部筛选会明确报错，
不会悄悄取消筛选或改查当天。

当前固定报表统计当前登录用户的整个工作空间；Java 工具执行器继续负责身份和工作空间授权。
不需要新建 Java 查询工具或安装模型技能。

## 固定查询清单

| 用途 | 工具 | 日期 / 筛选 |
| --- | --- | --- |
| 飞行架次、时长、照片、里程、覆盖面积 | `query_patrol_summary` | 本期，指定 5 个 metrics |
| 飞行趋势 | `query_patrol_trend` | 趋势周期，4 个飞行 metrics |
| 各机场飞行次数 | `query_airport_patrol_flight_count` | 本期，按架次排序，前 20 名 |
| 有效告警 | `query_valid_alarm_count` | 本期，全来源 |
| 监控来源有效告警 | `query_valid_alarm_count` | 本期，sourceType=2 |
| 告警趋势 | `query_alarm_trend` | 趋势周期，groupBy=day |
| 告警类型分析 | `query_alarm_type_analysis` | 本期 |
| 本期形成事件 | `query_event_count` | 本期 |
| 事件处置章节的形成事件 | `query_event_count` | 趋势周期 |
| 逾期、处置中、处置完成 | `query_event_disposal_status` | 趋势周期 |

日期和参数相同的查询只执行一次。日报一般为 `1 + 8 + 2` 个工具调用，
周报一般为 `1 + 8 + 1` 个工具调用，整个过程为 4 次 HTTP 请求。
固定查询不依赖 calculator 或模型决策；最后一次 HTTP 请求内部增加一次模型总结调用。
同时生成日报和周报一般为 `1 + 8 + 8 + 3` 个工具调用，整个过程为 5 次 HTTP 请求，
最后一次请求内部完成两份 PDF 和两次独立总结。

## 文件与返回值

复用已有 `MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET`、
`MINIO_SECURE`、`MINIO_PUBLIC_URL`，无需新增配置。
PDF 存到现有 bucket 的 `reports/YYYY/MM/<uuid>.pdf`，Content-Type 为 `application/pdf`，
Content-Disposition 为 `inline; filename="<报告文件名>"`，支持浏览器直接预览并从 PDF 查看器保存文件。
地址应能从 Java 后端和用户浏览器访问。此设置仅适用于新生成的 PDF，历史文件需更新对象元数据或重新生成。
存储沿用现有 bucket 的对象读取策略；PDF 与图表一样永久保存，需要时由运维设置清理规则。

最终普通响应保持 `response_type=chat`、`finish_reason=stop`，
`choices[0].message.content` 先输出一段大模型总结，最后附上 Markdown 链接“预览 | 下载 PDF”，并新增顶层 `report`：

```json
{
  "report": {
    "type": "daily",
    "title": "一网统飞平台巡检日报",
    "filename": "daily-2026-11-19-2026-11-19.pdf",
    "mime_type": "application/pdf",
    "url": "http://minio-host:9000/fly-agent-charts/reports/2026/11/example.pdf",
    "start_date": "2026-11-19",
    "end_date": "2026-11-19",
    "queried_at": "2026-11-20 10:20:30",
    "status": "complete",
    "errors": {}
  }
}
```

后端可直接读取 `report.url`。预览与下载入口共用此地址，不重复上传文件；普通链接会先在浏览器中预览，用户可通过 PDF 查看器下载。
现有只消费 content 的 Java 对话链路可直接展示这两个链接；
若使用强类型 Java DTO 读取新增的顶层字段，需要在 DTO 中增加对应的 report 字段。

`stream=true` 时工具调用仍使用标准 SSE；最终 PDF 上传成功、总结完成后发送总结和预览、下载链接，
并在 `finish_reason=stop` 的结束分片携带 `report`，然后发送 `[DONE]`。
`response_format={"type":"json_object"}` 时最终 content 为 `{"summary": "本期总结", "report": ...}` 的 JSON 字符串，
下载地址仍为 `report.url`。

同时生成两种报告时，普通响应及 SSE 结束分片携带顶层 `reports` 数组，
依次包含日报、周报的结构化报告信息，每项字段与单报告的 `report` 相同。
文本中每种报告都有独立总结和真实 PDF 链接；每份报告各调用一次总结模型，`usage` 合并两次调用的用量。
JSON 模式下 content 为 `{"reports": [{"summary": "日报总结", "report": {...}}, {"summary": "周报总结", "report": {...}}]}`。
单独生成一种报告时仍沿用原有 `report` 和 content 格式。

## 失败、重试与报告口径

- 某项查询失败、日期不匹配、数值缺失或数据不合法：不重试查询，PDF 中标注“暂无法获取”，
  返回 `report.status=partial` 与对应 errors。有效的零值正常显示为 0。
- 所有查询失败：HTTP 502，`report_data_unavailable`，不生成全空报告。
- 没有配置 MinIO：HTTP 503，`report_storage_unavailable`，不调用任何模型。
- 日期或工具历史不合法：HTTP 400，`invalid_report_request`。
- PDF 渲染或上传失败：HTTP 502，`report_generation_failed`，不返回虚假的文件链接。
- 生成并发已满：HTTP 503，`report_busy`。PDF 生成使用独立并发槽；总结调用使用对应模型的推理槽。
- 总结模型未配置、繁忙、超时、报错、输出为空或被截断：保留成功生成的 PDF，
  返回基于已校验指标的基础统计摘要，并注明“智能总结暂不可用”；不退回只有下载链接的回复。
- 模型仅回复“报告已生成”等无实质统计的回执，或自行生成 URL、下载链接等标记：
  同样使用基础摘要，下载入口仅由程序根据实际上传结果追加。
- 状态由最新用户问题之后的工具历史重建；后端应保留本轮完整调用与结果。
  请求打断后带完整历史重试即可继续。最终请求重试会新建一个 PDF 对象；
  返回的响应 ID 和 PDF 对象地址均不是幂等键。

模板参考现有巡检日报，分为总体情况、航班执行、告警情况、事件处置。
“各飞机”使用工具实际支持的“各机场”口径；有效告警不额外宣称去重；
监控来源不等同于所有地面感知设备；覆盖面积是按里程估算。
处置状态统计的是周期内形成事件在取数时的状态，并非历史时点快照。
值班人员没有数据来源，标为未配置。PDF 内的统计摘要仍由规则生成；对话中的总结由大模型生成。

## 本地验证

使用项目 Python 环境执行：

```text
python -m unittest report.tests.test_report -q
python -m unittest test_agent_routing test_context_compaction -q
python -m unittest discover -s tests -p "test_*.py" -q
```

测试覆盖真实 PDF 渲染、日报/周报日期、固定调用与去重、同工具不同日期和来源、
异常/缺失数据、普通响应与 SSE、JSON 输出、上传失败、工具阶段不调用模型、
每份报告仅一次总结调用、本地与远程模型、总结输入隔离及模型失败降级，
以及双报告输出顺序、独立周期、跨报告查询去重、部分数据和第二份 PDF 上传失败。
