"""Canonical strategy & pact catalog for Stronghold Protocol Season 3: Regulation.

Models the direct coupling between `1/3 确认本局信息` (opening pact/operator bans)
and `2/3 选择策略` (strategy selection, where pact-bound strategies display the red
`StrategyDisabledMarker` when their required pact is banned).
"""

from __future__ import annotations

from dataclasses import dataclass, field


ALL_CORE_PACTS: tuple[str, ...] = (
    "炎",
    "萨尔贡",
    "阿戈尔",
    "乌萨斯",
    "伊比利亚",
    "维多利亚",
    "谢拉格",
    "叙拉古",
    "卡西米尔",
    "莱塔尼亚",
)

ALL_SUB_PACTS: tuple[str, ...] = (
    "精准",
    "迅捷",
    "远见",
    "奇迹",
    "投资人",
    "调和",
    "协防干员",
    "独行",
    "绝技",
    "聚合",
    "奥术",
    "灵巧",
    "坚守",
    "助力",
    "突袭",
    "不屈",
)


@dataclass(frozen=True)
class StrategyMeta:
    name: str
    category: str = "general"  # "pact" (盟约型策略) | "general" (泛用型策略)
    required_pacts: tuple[str, ...] = ()
    synergy_sub_pacts: tuple[str, ...] = ()
    is_active: bool = False
    skill_name: str = ""
    initial_hp: int = 24
    active_cost: int = -1
    discount_on_buy_pact: str = ""
    reset_cost: int = -1
    default_pos: tuple[int, int, int, int] = (1192, 190, 79, 88)


# Known Regulation strategies (core pact-bound + common general strategies).
# Unknown strategies fall back cleanly to a generic general-strategy metadata entry.
STRATEGY_LIST: tuple[StrategyMeta, ...] = (
    # ---- 盟约型策略 (bound to core pacts -> red disabled marker if pact is banned in 1/3) ----
    StrategyMeta(
        name="怒潮凛冬",
        category="pact",
        required_pacts=("乌萨斯",),
        synergy_sub_pacts=("奇迹", "奥术", "迅捷", "聚合"),
        is_active=True,
        skill_name="无惧风雪",
        initial_hp=26,
        active_cost=5,
        discount_on_buy_pact="乌萨斯",
        reset_cost=5,
    ),
    StrategyMeta(
        name="玛恩纳",
        category="pact",
        required_pacts=("卡西米尔",),
        synergy_sub_pacts=("精准", "迅捷", "灵巧", "突袭"),
        is_active=False,
        skill_name="业务指标",
        initial_hp=28,
    ),
    StrategyMeta(
        name="佩佩",
        category="pact",
        required_pacts=("萨尔贡",),
        synergy_sub_pacts=("聚合", "精准", "迅捷"),
        is_active=False,
        skill_name="博学多通",
        initial_hp=23,
    ),
    StrategyMeta(
        name="娜仁图亚",
        category="pact",
        required_pacts=("萨尔贡",),
        synergy_sub_pacts=("迅捷", "精准", "独行"),
        is_active=False,
        skill_name="沙洲梦魇",
        initial_hp=24,
    ),
    StrategyMeta(
        name="歌蕾蒂娅",
        category="pact",
        required_pacts=("阿戈尔",),
        synergy_sub_pacts=("灵巧", "不屈", "突袭"),
        is_active=True,
        skill_name="猎人战法",
        initial_hp=23,
        active_cost=1,
        reset_cost=1,
    ),
    StrategyMeta(
        name="克莱门莎",
        category="pact",
        required_pacts=("阿戈尔",),
        synergy_sub_pacts=("灵巧", "不屈"),
        is_active=False,
        skill_name="崇高牺牲",
        initial_hp=26,
    ),
    StrategyMeta(
        name="引星棘刺",
        category="pact",
        required_pacts=("伊比利亚",),
        synergy_sub_pacts=("精准", "迅捷", "聚合"),
        is_active=True,
        skill_name="出航时刻",
        initial_hp=23,
    ),
    StrategyMeta(
        name="德米特里",
        category="pact",
        required_pacts=("叙拉古",),
        synergy_sub_pacts=("突袭", "迅捷"),
        is_active=False,
        initial_hp=24,
    ),
    StrategyMeta(
        name="阿勒黛",
        category="pact",
        required_pacts=("维多利亚",),
        synergy_sub_pacts=("坚守", "助力"),
        is_active=False,
        initial_hp=24,
    ),
    StrategyMeta(
        name="灵知",
        category="pact",
        required_pacts=("谢拉格",),
        synergy_sub_pacts=("奥术", "远见"),
        is_active=False,
        initial_hp=24,
    ),
    StrategyMeta(
        name="白垩",
        category="pact",
        required_pacts=("莱塔尼亚",),
        synergy_sub_pacts=("奥术", "绝技"),
        is_active=False,
        initial_hp=24,
    ),
    # ---- 泛用型策略 (not bound to a single core pact, still conditioned on unbanned pool / boss / elites) ----
    StrategyMeta(name="阿米娅", category="general", skill_name="众志合一", initial_hp=25),
    StrategyMeta(name="老鲤", category="general", skill_name="得闲饮茶", initial_hp=24),
    StrategyMeta(name="森蚺", category="general", skill_name="暴躁铁皮", initial_hp=29),
    StrategyMeta(name="布丁", category="general", is_active=True, skill_name="电气化！", initial_hp=23, active_cost=1, reset_cost=1),
    StrategyMeta(name="苏苏洛", category="general", is_active=True, skill_name="强制休整", initial_hp=21, active_cost=0, reset_cost=0),
    StrategyMeta(name="三船光平", category="general", is_active=True, skill_name="兼之极道", initial_hp=22, active_cost=0, reset_cost=0),
    StrategyMeta(name="“变形者集群”", category="general", skill_name="变形同构", initial_hp=22),
    StrategyMeta(name="变形者集群", category="general", skill_name="变形同构", initial_hp=22),
    StrategyMeta(name="大帝", category="general", skill_name="加急调派", initial_hp=26),
    StrategyMeta(
        name="焰尾",
        category="pact",
        required_pacts=("卡西米尔",),
        synergy_sub_pacts=("突袭", "不屈", "精准", "迅捷"),
        is_active=True,
        skill_name="骑士团长",
        initial_hp=25,
        active_cost=6,
        reset_cost=6,
    ),
    StrategyMeta(name="昆图斯", category="general", is_active=True, skill_name="不稳定要素", initial_hp=24),
    StrategyMeta(name="小贾斯汀", category="general", is_active=True, skill_name="私募基金", initial_hp=23),
    StrategyMeta(name="大嘴莫布", category="general", is_active=True, skill_name="全场聚焦", initial_hp=26, active_cost=1, reset_cost=1),
    StrategyMeta(name="Pith", category="general", skill_name="优等生", initial_hp=24),
    StrategyMeta(name="雅拉", category="general", is_active=True, skill_name="人才锁定", initial_hp=24),
    StrategyMeta(name="追随者们", category="general", is_active=False, skill_name="更换指令", initial_hp=21),
)

STRATEGY_BY_NAME: dict[str, StrategyMeta] = {s.name: s for s in STRATEGY_LIST}

# Canonical 8-slot pact strategy grid shown in `2/3 选择策略` -> [盟约型策略]
DEFAULT_PACT_STRATEGY_POOL: tuple[str, ...] = (
    "佩佩",
    "德米特里",
    "歌蕾蒂娅",
    "克莱门莎",
    "玛恩纳",
    "阿勒黛",
    "灵知",
    "怒潮凛冬",
)


def lookup_strategy(name: str) -> StrategyMeta:
    """Return canonical StrategyMeta or a sensible general fallback."""
    clean = name.strip()
    if clean in STRATEGY_BY_NAME:
        return STRATEGY_BY_NAME[clean]
    # Also match without Chinese quotation marks
    stripped = clean.strip("“”\"'")
    if stripped in STRATEGY_BY_NAME:
        return STRATEGY_BY_NAME[stripped]
    return StrategyMeta(name=clean or "unknown", category="general")


def is_strategy_disabled_by_bans(name: str, banned_pacts: set[str]) -> tuple[bool, list[str]]:
    """Return (disabled_by_ban, banned_required_pacts) for a strategy given opening banned pacts."""
    meta = lookup_strategy(name)
    if not meta.required_pacts:
        return False, []
    hit = [p for p in meta.required_pacts if p in banned_pacts]
    return bool(hit), hit


def compute_available_pacts(banned_pacts: set[str]) -> tuple[list[str], list[str]]:
    """Split remaining unbanned pacts into (available_core_pacts, available_sub_pacts)."""
    avail_core = [p for p in ALL_CORE_PACTS if p not in banned_pacts]
    avail_sub = [p for p in ALL_SUB_PACTS if p not in banned_pacts]
    return avail_core, avail_sub
