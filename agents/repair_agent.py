"""KnowledgeAgent's exact error-code capability: original manual lookup without model inference."""

import logging
import re
import unicodedata

logger = logging.getLogger("agents.repair")
SIX_DIGITS = re.compile(r"(?<!\d)[0-9]{6}(?!\d)")
REPAIR_KEYWORDS = ("故障码", "错误码")
# Only explicit additional requests leave the direct manual path.
CLAUSES = re.compile(
    r"[，,。；;！？?!\n]|顺便|另外|此外|同时|然后|以及|并且|还有|还想|还要|也想|也要|再|并|"
    r"(?:和|\s+)(?=查询|查一下|查看|统计|生成|列出|解释|介绍|翻译|写|计算)|"
    r"(?<=[0-9])(?=查询|查一下|查看|统计|生成|列出|解释|介绍|翻译|写|计算)"
)
GENERAL_REQUEST = re.compile(
    r"查|看|统计|生成|列出|多少|数量|在线|离线|列表|状态|趋势|排名|吗|呢"
)
GENERAL_TOPIC = re.compile(
    r"机场|设备|无人机|任务|巡检|飞行|告警|事件|媒体|算法|航线|计划|申请|地块|监控点|月报|报告|天气|时间"
)
OTHER_REQUEST = re.compile(
    r"(?:解释|介绍)(?:一下|下)?什么是.{2,}|翻译.+|写(?:一篇|一首|一段|一份|一封).+|计算.+"
)
KNOWLEDGE_REQUEST = re.compile(
    r"(?:上云|API|api|网关|产品支持|gimbalindex|domain\s*=)|"
    r"(?:Matrice|Mavic|M\d+[A-Z]*|机场\s*[1-9]).*(?:支持|配套|搭配|接入|如何|什么|吗|呢)"
)
REPAIR_REQUEST = re.compile(
    r"故障码|错误码|告警码|原因|含义|意思|解决|处理方法|处理步骤|处理建议|怎么处理|如何处理|"
    r"维修|修理|修复|排查|重启|复位|恢复|怎么办|预防|注意事项|影响|严重|危险|安全|这个码|这串码|该码|"
    r"还能|能否|是否可以|可以继续|正常工作|有用|能确认|检查设备"
)


def wants_repair(text: str) -> bool:
    """Match either repair keyword plus a standalone six-digit code, without a model."""
    text = unicodedata.normalize("NFKC", text)
    return any(keyword in text for keyword in REPAIR_KEYWORDS) and SIX_DIGITS.search(text) is not None


def needs_general(text: str) -> bool:
    """Keep repair explanations in the manual; chain explicit unrelated requests."""
    text = unicodedata.normalize("NFKC", text)
    return any(not REPAIR_REQUEST.search(clause) and (KNOWLEDGE_REQUEST.search(clause) or OTHER_REQUEST.search(clause)
               or (GENERAL_TOPIC.search(clause) and GENERAL_REQUEST.search(clause)))
               for clause in CLAUSES.split(text) if clause.strip())


async def answer(lookup, question: str) -> str:
    """Return the manual's template text; failures become a readable reply instead of an error."""
    from rag.contracts import RagError

    if lookup is None or not lookup.settings.enabled:
        return "维修手册查询未启用，暂时无法查询错误码。请联系管理员运行 rag/setup.ps1 并设置 RAG_ENABLED=true。"
    try:
        return (await lookup.lookup(question)).answer
    except RagError as exc:
        logger.warning("Manual lookup failed: %s", exc.code)
        return f"维修手册查询失败：{exc.message}"
