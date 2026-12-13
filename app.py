# -*- coding: utf-8 -*-
"""
期末复习与 DDL 智能规划助手 (ExamFlow)
=======================================
课程：《人工智能B-2026秋》实验11 综合设计
技术栈：Python + Streamlit + Pandas + Altair
核心功能：
    1. 科目/DDL 任务管理与本地 JSON 持久化存储
    2. 基于紧迫度、掌握度与重要度的多因子智能排程算法
    3. 专注番茄钟与学习打卡记录（支持答辩快速演示模式）
    4. 复习进度与专注时长交互式数据可视化看板
    5. 本地智能复习诊断 + 可选大模型 API 复习顾问
"""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as url_error
from urllib import request as url_request

import pandas as pd
import streamlit as st

# 尝试导入 Altair 用于绘制支持中文的交互式图表（Streamlit 默认自带）
try:
    import altair as alt

    HAS_ALTAIR = True
except ImportError:
    HAS_ALTAIR = False

# =============================================================================
# 1. 全局配置与数据持久化模块
# =============================================================================

DATA_FILE = "study_data.json"

CATEGORY_OPTIONS = ["期末考试", "课程大作业", "实验报告", "答辩汇报", "日常作业"]

# 默认演示样例数据：方便首次运行与课堂答辩一键展示
def get_default_data() -> Dict[str, Any]:
    """生成贴合大学生期末周场景的初始演示数据。"""
    today = date.today()
    return {
        "tasks": [
            {
                "id": 1,
                "name": "量子力学期末考试",
                "category": "期末考试",
                "deadline": (today + timedelta(days=9)).isoformat(),
                "mastery": 2,
                "importance": 5,
                "total_hours": 18.0,
                "completed_hours": 5.5,
                "notes": "重点复习微扰论、角动量耦合与散射理论习题",
            },
            {
                "id": 2,
                "name": "电动力学核心推导与刷题",
                "category": "期末考试",
                "deadline": (today + timedelta(days=12)).isoformat(),
                "mastery": 3,
                "importance": 5,
                "total_hours": 15.0,
                "completed_hours": 6.0,
                "notes": "整理麦克斯韦方程组边值问题与电磁波辐射公式",
            },
            {
                "id": 3,
                "name": "人工智能B综合设计大作业",
                "category": "课程大作业",
                "deadline": (today + timedelta(days=4)).isoformat(),
                "mastery": 4,
                "importance": 4,
                "total_hours": 8.0,
                "completed_hours": 5.0,
                "notes": "完善设计文档截图、代码注释与答辩PPT",
            },
            {
                "id": 4,
                "name": "近代物理实验数据分析报告",
                "category": "实验报告",
                "deadline": (today + timedelta(days=6)).isoformat(),
                "mastery": 3,
                "importance": 3,
                "total_hours": 6.0,
                "completed_hours": 2.0,
                "notes": "补齐误差传递计算与拟合曲线图",
            },
            {
                "id": 5,
                "name": "科研训练开题答辩演练",
                "category": "答辩汇报",
                "deadline": (today + timedelta(days=3)).isoformat(),
                "mastery": 4,
                "importance": 5,
                "total_hours": 5.0,
                "completed_hours": 3.5,
                "notes": "控制讲述时间在5分钟内，准备常见提问回答",
            },
        ],
        "focus_logs": [
            {
                "date": (today - timedelta(days=4)).isoformat(),
                "task_name": "量子力学期末考试",
                "minutes": 90,
            },
            {
                "date": (today - timedelta(days=3)).isoformat(),
                "task_name": "电动力学核心推导与刷题",
                "minutes": 120,
            },
            {
                "date": (today - timedelta(days=2)).isoformat(),
                "task_name": "人工智能B综合设计大作业",
                "minutes": 110,
            },
            {
                "date": (today - timedelta(days=1)).isoformat(),
                "task_name": "科研训练开题答辩演练",
                "minutes": 85,
            },
            {
                "date": today.isoformat(),
                "task_name": "量子力学期末考试",
                "minutes": 50,
            },
        ],
    }


def load_data(filepath: str = DATA_FILE) -> Dict[str, Any]:
    """从本地 JSON 文件加载数据；若文件不存在或损坏则自动初始化默认数据。"""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "tasks" in data and "focus_logs" in data:
                return data
        except (json.JSONDecodeError, OSError):
            pass
    default_data = get_default_data()
    save_data(default_data, filepath)
    return default_data


def save_data(data: Dict[str, Any], filepath: str = DATA_FILE) -> None:
    """将当前任务与打卡记录持久化保存到本地 JSON 文件。"""
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError:
        # 在只读云端环境（如部分托管平台）中静默降级为会话内存存储
        pass


# =============================================================================
# 2. 核心算法模块：多因子优先级评分与每日智能排程
# =============================================================================


def parse_iso_date(date_str: str) -> date:
    """将 YYYY-MM-DD 字符串安全转换为 date 对象。"""
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def compute_priority_metrics(task: Dict[str, Any], ref_date: Optional[date] = None) -> Dict[str, Any]:
    """
    计算单个任务的剩余时长、剩余天数、紧迫度与综合优先级得分。

    核心公式：
        1. 剩余时长 R = max(0, total_hours - completed_hours)
        2. 剩余天数 D = (deadline - ref_date).days
        3. 日均需求强度 U = R / max(1, D)
        4. 难度/薄弱系数 M = (6 - mastery) / 5.0  （掌握度越低，系数越高）
        5. 重要度系数 I = 0.6 + 0.4 * (importance / 5.0)
        6. 综合优先级得分 Score = U * I * (0.7 + 0.6 * M) * 逾期加权
    """
    today = ref_date or date.today()
    deadline_dt = parse_iso_date(task["deadline"])
    days_left = (deadline_dt - today).days
    remaining_hours = max(0.0, round(float(task["total_hours"]) - float(task["completed_hours"]), 2))
    progress = (
        min(100.0, round(float(task["completed_hours"]) / float(task["total_hours"]) * 100, 1))
        if float(task["total_hours"]) > 0
        else 100.0
    )

    if remaining_hours <= 0.01:
        return {
            "days_left": days_left,
            "remaining_hours": 0.0,
            "progress": 100.0,
            "daily_needed": 0.0,
            "priority_score": 0.0,
            "risk_level": "已完成",
        }

    effective_days = max(1, days_left)
    daily_needed = round(remaining_hours / effective_days, 2)
    weakness_factor = (6 - int(task["mastery"])) / 5.0
    importance_factor = 0.6 + 0.4 * (int(task["importance"]) / 5.0)
    overdue_boost = 1.8 if days_left < 0 else (1.3 if days_left <= 2 else 1.0)

    priority_score = round(
        daily_needed * importance_factor * (0.7 + 0.6 * weakness_factor) * overdue_boost,
        3,
    )

    if days_left < 0:
        risk_level = "已逾期"
    elif days_left <= 3 or daily_needed >= 2.5:
        risk_level = "高紧急"
    elif days_left <= 7 or daily_needed >= 1.2:
        risk_level = "中优先"
    else:
        risk_level = "从容推进"

    return {
        "days_left": days_left,
        "remaining_hours": remaining_hours,
        "progress": progress,
        "daily_needed": daily_needed,
        "priority_score": priority_score,
        "risk_level": risk_level,
    }


def generate_smart_schedule(
    tasks: List[Dict[str, Any]],
    daily_capacity: float = 4.0,
    horizon_days: int = 7,
    ref_date: Optional[date] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    基于多因子动态权重生成未来 horizon_days 天的每日复习排程表。

    算法思路：
        - 逐日推进，每天筛选所有未完成且尚未过截止日（或已逾期仍需补救）的任务；
        - 按当日动态优先级得分按比例分配每日可用时长 daily_capacity；
        - 每个任务当日分配时长以 0.5 小时为最小粒度（同时不超过其剩余需求时长），
          确保计划表清晰可执行；
        - 同步检测是否存在无法在截止前完成的过载任务并生成预警列表。
    """
    today = ref_date or date.today()
    # 深拷贝任务剩余时长用于排程模拟
    sim_remaining: Dict[int, float] = {}
    task_map: Dict[int, Dict[str, Any]] = {}
    for t in tasks:
        rem = max(0.0, float(t["total_hours"]) - float(t["completed_hours"]))
        if rem > 0.01:
            sim_remaining[t["id"]] = rem
            task_map[t["id"]] = t

    schedule_rows: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if not sim_remaining:
        return pd.DataFrame(columns=["日期", "星期", "任务名称", "类型", "建议时长(h)", "优先级状态", "复习重点"]), warnings

    weekday_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

    for offset in range(horizon_days):
        cur_day = today + timedelta(days=offset)
        day_budget = float(daily_capacity)

        # 筛选当日可排程的候选任务
        candidates = []
        for tid, rem in sim_remaining.items():
            if rem <= 0.01:
                continue
            t = task_map[tid]
            temp_task = dict(t)
            temp_task["completed_hours"] = float(t["total_hours"]) - rem
            metrics = compute_priority_metrics(temp_task, ref_date=cur_day)
            candidates.append((tid, t, rem, metrics))

        if not candidates:
            break

        # 按动态优先级从高到低排序
        candidates.sort(key=lambda x: x[3]["priority_score"], reverse=True)
        total_score = sum(max(0.05, c[3]["priority_score"]) for c in candidates)

        # 第一轮：按权重比例分配，单次最小 0.5h，且单日最多安排 4 个任务避免过度碎片化
        selected = candidates[:4]
        selected_score = sum(max(0.05, c[3]["priority_score"]) for c in selected)

        day_allocations: Dict[int, float] = {}
        for tid, t, rem, metrics in selected:
            if day_budget <= 0.01:
                break
            share = day_budget * (max(0.05, metrics["priority_score"]) / selected_score)
            # 对齐到 0.5 小时粒度，同时不超过剩余所需时长和剩余当日预算
            alloc = max(0.5, round(share * 2) / 2)
            alloc = min(alloc, rem, day_budget)
            alloc = round(alloc, 2)
            if alloc > 0:
                day_allocations[tid] = alloc
                day_budget = round(day_budget - alloc, 2)

        # 第二轮：若当天仍有空闲时间，顺次补给最紧急且仍有剩余的任务
        if day_budget >= 0.5:
            for tid, t, rem, metrics in candidates:
                if day_budget < 0.5:
                    break
                already = day_allocations.get(tid, 0.0)
                still_need = round(rem - already, 2)
                if still_need >= 0.5:
                    extra = min(day_budget, round(still_need * 2) / 2)
                    extra = min(extra, still_need)
                    if extra > 0:
                        day_allocations[tid] = round(already + extra, 2)
                        day_budget = round(day_budget - extra, 2)

        # 记录当日排程并扣减模拟剩余时长
        for tid, t, rem, metrics in candidates:
            alloc = day_allocations.get(tid, 0.0)
            if alloc > 0:
                sim_remaining[tid] = max(0.0, round(sim_remaining[tid] - alloc, 2))
                schedule_rows.append(
                    {
                        "日期": cur_day.isoformat(),
                        "星期": weekday_cn[cur_day.weekday()],
                        "任务名称": t["name"],
                        "类型": t["category"],
                        "建议时长(h)": alloc,
                        "优先级状态": metrics["risk_level"],
                        "复习重点": t.get("notes", "") or "按章节推进并完成核心习题",
                    }
                )

    # 检测在截止日期前总工作量是否超出每日可用容量
    for t in tasks:
        m = compute_priority_metrics(t, ref_date=today)
        if m["remaining_hours"] > 0:
            if m["days_left"] < 0:
                warnings.append(f"【已逾期】「{t['name']}」已超过截止日期 {abs(m['days_left'])} 天，还剩 {m['remaining_hours']} 小时，请优先补救。")
            elif m["daily_needed"] > daily_capacity:
                warnings.append(
                    f"【时间过载】「{t['name']}」距离截止仅剩 {m['days_left']} 天，单科日均需 {m['daily_needed']} 小时，"
                    f"已超出当前每日上限（{daily_capacity} 小时），建议调高每日学习时长或拆分任务。"
                )

    # 检测近 7 天总需求与总供给
    total_7d_need = sum(
        compute_priority_metrics(t, ref_date=today)["remaining_hours"]
        for t in tasks
        if compute_priority_metrics(t, ref_date=today)["days_left"] <= horizon_days
    )
    if total_7d_need > daily_capacity * horizon_days:
        warnings.append(
            f"【周期预警】未来 {horizon_days} 天内到期的任务共需 {round(total_7d_need, 1)} 小时，"
            f"高于当前总可用时长（{round(daily_capacity * horizon_days, 1)} 小时），建议每天至少安排 "
            f"{round(total_7d_need / horizon_days, 1)} 小时。"
        )

    schedule_df = pd.DataFrame(schedule_rows)
    return schedule_df, warnings


def build_local_diagnosis(tasks: List[Dict[str, Any]], daily_capacity: float) -> str:
    """
    本地智能复习诊断引擎（零 API 依赖，离线可用）。
    基于任务紧迫度、薄弱程度与工作量分布生成个性化复习建议。
    """
    today = date.today()
    enriched = []
    for t in tasks:
        m = compute_priority_metrics(t, ref_date=today)
        if m["remaining_hours"] > 0:
            enriched.append((t, m))

    if not enriched:
        return "太棒了！当前所有期末任务和 DDL 都已完成，可以适当放松休息或整理错题归档。"

    enriched.sort(key=lambda x: x[1]["priority_score"], reverse=True)
    top_task, top_m = enriched[0]
    weakest = min(enriched, key=lambda x: int(x[0]["mastery"]))
    total_rem = round(sum(x[1]["remaining_hours"] for x in enriched), 1)
    est_days = round(total_rem / max(0.5, daily_capacity), 1)

    lines = [
        f"### 今日核心突破口：**{top_task['name']}**",
        f"- 当前综合优先级最高（状态：**{top_m['risk_level']}**），距离截止还剩 **{top_m['days_left']} 天**，剩余 **{top_m['remaining_hours']} 小时**，建议今天优先安排黄金专注时段攻克。",
        f"- **最薄弱科目提醒**：「{weakest[0]['name']}」当前掌握度仅 **{weakest[0]['mastery']} / 5 星**，建议采用“先梳理核心公式框架 + 再刷真题例题”的策略，避免陷入盲目通读课本。",
        f"- **总体工作量评估**：当前未完成任务共 **{len(enriched)} 项**，累计剩余 **{total_rem} 小时**。按每天投入 **{daily_capacity} 小时** 估算，约需 **{est_days} 天** 全部清空。",
        "- **执行建议**：每次开启 25–45 分钟番茄钟后立即打卡记录，利用看板实时跟踪薄弱科目进度，防止临考前扎堆熬夜。",
    ]
    return "\n".join(lines)


def query_llm_advisor(
    tasks: List[Dict[str, Any]],
    user_question: str,
    api_base: str,
    api_key: str,
    model_name: str,
) -> str:
    """
    调用兼容 OpenAI 协议的大模型接口（支持 DeepSeek、通义千问、智谱、硅基流动等），
    结合当前用户的真实任务清单生成定制化复习建议。
    """
    today = date.today().isoformat()
    task_summary = []
    for t in tasks:
        m = compute_priority_metrics(t)
        task_summary.append(
            f"- {t['name']}（{t['category']}）：截止 {t['deadline']}（剩{m['days_left']}天），"
            f"掌握度 {t['mastery']}/5，重要度 {t['importance']}/5，"
            f"已完成 {t['completed_hours']}/{t['total_hours']}h，备注：{t.get('notes', '无')}"
        )

    system_prompt = (
        "你是一位高效、理性的大学期末复习规划导师。请根据学生的当前任务清单和提问，"
        "给出具体、可落地的复习优先级、时间分配和应试策略建议，语言简洁清晰，使用中文分点回答。"
    )
    user_prompt = f"今天是 {today}。\n当前任务清单：\n" + "\n".join(task_summary) + f"\n\n学生提问：{user_question}"

    endpoint = api_base.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.6,
        }
    ).encode("utf-8")

    req = url_request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.strip()}",
        },
        method="POST",
    )

    try:
        with url_request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
    except url_error.HTTPError as e:
        return f"接口调用失败（HTTP {e.code}）：请检查 API Base URL、模型名称与 API Key 是否正确。"
    except Exception as e:
        return f"请求大模型接口时出现异常：{e}"


# =============================================================================
# 3. Streamlit 前端界面与交互逻辑
# =============================================================================


def inject_custom_css() -> None:
    """注入轻量自定义样式，提升卡片与标题视觉质感。"""
    st.markdown(
        """
        <style>
        .main-title {
            font-size: 2.0rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 0.95rem;
            color: #475569;
            margin-bottom: 1.2rem;
        }
        .kpi-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(data: Dict[str, Any]) -> Tuple[float, int, str, str, str]:
    """渲染左侧参数设置栏（排程参数、数据管理、可选大模型配置）。"""
    with st.sidebar:
        st.header("规划参数设置")
        daily_capacity = st.slider(
            "每日可用学习时长（小时）",
            min_value=1.0,
            max_value=12.0,
            value=4.5,
            step=0.5,
            help="用于计算每日排程上限与过载预警",
        )
        horizon_days = st.slider(
            "智能排程周期（天）",
            min_value=3,
            max_value=14,
            value=7,
            step=1,
        )

        st.divider()
        st.subheader("数据快捷管理")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("重置演示数据", use_container_width=True):
                st.session_state.study_data = get_default_data()
                save_data(st.session_state.study_data)
                st.success("已恢复演示样例")
                st.rerun()
        with col_b:
            if st.button("清空所有任务", use_container_width=True):
                st.session_state.study_data = {"tasks": [], "focus_logs": []}
                save_data(st.session_state.study_data)
                st.warning("已清空任务")
                st.rerun()

        st.divider()
        with st.expander("可选：接入大模型 API 顾问"):
            st.caption("不填 Key 也可正常使用内置的本地智能诊断功能。")
            api_base = st.text_input("API Base URL", value="https://api.deepseek.com/v1")
            model_name = st.text_input("模型名称", value="deepseek-chat")
            api_key = st.text_input("API Key", type="password", placeholder="sk-...")

    return daily_capacity, horizon_days, api_base, model_name, api_key


def render_kpi_header(data: Dict[str, Any]) -> None:
    """渲染顶部核心指标概览卡片。"""
    tasks = data["tasks"]
    logs = data["focus_logs"]

    active_tasks = [t for t in tasks if compute_priority_metrics(t)["remaining_hours"] > 0]
    total_hours = sum(float(t["total_hours"]) for t in tasks)
    done_hours = sum(min(float(t["completed_hours"]), float(t["total_hours"])) for t in tasks)
    overall_pct = round(done_hours / total_hours * 100, 1) if total_hours > 0 else 0.0

    nearest_text = "暂无待办"
    if active_tasks:
        nearest = min(active_tasks, key=lambda t: compute_priority_metrics(t)["days_left"])
        d_left = compute_priority_metrics(nearest)["days_left"]
        nearest_text = f"{nearest['name'][:8]}（{'逾期' if d_left < 0 else f'剩{d_left}天'}）"

    total_focus_min = sum(int(log["minutes"]) for log in logs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("待完成任务", f"{len(active_tasks)} / {len(tasks)} 项")
    c2.metric("总体复习进度", f"{overall_pct}%", f"已学 {round(done_hours, 1)}h")
    c3.metric("最近 DDL 提醒", nearest_text)
    c4.metric("累计专注打卡", f"{round(total_focus_min / 60, 1)} 小时", f"{total_focus_min} 分钟")


def tab_task_manager(data: Dict[str, Any]) -> None:
    """标签页 1：期末任务与 DDL 管理（增删改查与优先级排序表）。"""
    st.subheader("期末任务与 DDL 清单")

    # 1. 添加新任务表单
    with st.expander("添加新科目 / DDL 任务", expanded=False):
        with st.form("add_task_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                name = st.text_input("科目 / 任务名称*", placeholder="例如：固体物理期末复习")
                category = st.selectbox("任务类型", CATEGORY_OPTIONS)
                deadline = st.date_input("截止日期*", value=date.today() + timedelta(days=7))
            with col2:
                total_hours = st.number_input("预计总需时长（小时）", min_value=0.5, max_value=100.0, value=10.0, step=0.5)
                completed_hours = st.number_input("已完成时长（小时）", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
                c_m, c_i = st.columns(2)
                mastery = c_m.slider("当前掌握度（1最弱-5最强）", 1, 5, 3)
                importance = c_i.slider("重要程度（1-5）", 1, 5, 4)

            notes = st.text_input("复习重点 / 备注", placeholder="例如：重点刷第3-5章课后题与往年真题")
            submitted = st.form_submit_button("确认添加任务", type="primary")
            if submitted:
                if not name.strip():
                    st.error("请填写科目或任务名称。")
                else:
                    next_id = max((t["id"] for t in data["tasks"]), default=0) + 1
                    data["tasks"].append(
                        {
                            "id": next_id,
                            "name": name.strip(),
                            "category": category,
                            "deadline": deadline.isoformat(),
                            "mastery": mastery,
                            "importance": importance,
                            "total_hours": float(total_hours),
                            "completed_hours": float(min(completed_hours, total_hours)),
                            "notes": notes.strip(),
                        }
                    )
                    save_data(data)
                    st.success(f"已添加任务「{name.strip()}」！")
                    st.rerun()

    # 2. 展示当前任务优先级总表
    if not data["tasks"]:
        st.info("当前还没有任务，点击上方「添加新科目 / DDL 任务」或从左侧栏加载演示样例吧。")
        return

    rows = []
    for t in data["tasks"]:
        m = compute_priority_metrics(t)
        rows.append(
            {
                "ID": t["id"],
                "任务名称": t["name"],
                "类型": t["category"],
                "截止日期": t["deadline"],
                "剩余天数": m["days_left"],
                "掌握度": "★" * int(t["mastery"]) + "☆" * (5 - int(t["mastery"])),
                "进度(%)": m["progress"],
                "剩余时长(h)": m["remaining_hours"],
                "优先级得分": m["priority_score"],
                "状态": m["risk_level"],
                "复习重点": t.get("notes", ""),
            }
        )

    df_tasks = pd.DataFrame(rows).sort_values(by="优先级得分", ascending=False)
    st.dataframe(
        df_tasks.drop(columns=["ID"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "进度(%)": st.column_config.ProgressColumn("完成进度", min_value=0, max_value=100, format="%.1f%%"),
        },
    )

    # 3. 快速更新进度或删除任务
    st.markdown("#### 快速更新 / 删除任务")
    task_options = {f"{t['name']}（截止 {t['deadline']}）": t["id"] for t in data["tasks"]}
    selected_label = st.selectbox("选择要操作的任务", list(task_options.keys()))
    selected_id = task_options[selected_label]
    target_task = next(t for t in data["tasks"] if t["id"] == selected_id)

    u1, u2, u3 = st.columns([2, 2, 1])
    with u1:
        new_done = st.number_input(
            "更新已完成时长（h）",
            min_value=0.0,
            max_value=float(target_task["total_hours"]),
            value=float(min(target_task["completed_hours"], target_task["total_hours"])),
            step=0.5,
            key=f"edit_done_{selected_id}",
        )
    with u2:
        new_mastery = st.slider(
            "更新当前掌握度",
            1,
            5,
            int(target_task["mastery"]),
            key=f"edit_mastery_{selected_id}",
        )
    with u3:
        st.write("")
        st.write("")
        if st.button("保存修改", type="primary", use_container_width=True):
            target_task["completed_hours"] = float(new_done)
            target_task["mastery"] = int(new_mastery)
            save_data(data)
            st.success("已更新任务进度！")
            st.rerun()

    if st.button("删除该任务", type="secondary"):
        data["tasks"] = [t for t in data["tasks"] if t["id"] != selected_id]
        save_data(data)
        st.warning(f"已删除「{target_task['name']}」")
        st.rerun()


def tab_smart_schedule(data: Dict[str, Any], daily_capacity: float, horizon_days: int) -> None:
    """标签页 2：多因子智能复习排程表与预警。"""
    st.subheader(f"未来 {horizon_days} 天智能复习排程（每日上限 {daily_capacity} 小时）")

    schedule_df, warnings = generate_smart_schedule(
        data["tasks"],
        daily_capacity=daily_capacity,
        horizon_days=horizon_days,
    )

    for w in warnings:
        st.warning(w)

    if schedule_df.empty:
        st.success("当前没有需要排程的待办任务，全部已完成！")
        return

    st.dataframe(schedule_df, use_container_width=True, hide_index=True)

    # 导出排程表为 CSV
    csv_bytes = schedule_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="一键导出复习计划表（CSV / Excel 可直接打开）",
        data=csv_bytes,
        file_name=f"期末复习计划_{date.today().isoformat()}.csv",
        mime="text/csv",
    )


def tab_pomodoro_focus(data: Dict[str, Any]) -> None:
    """标签页 3：专注番茄钟与手动打卡模块。"""
    st.subheader("专注番茄钟与学习打卡")

    active_tasks = [t for t in data["tasks"] if compute_priority_metrics(t)["remaining_hours"] > 0]
    if not active_tasks:
        st.info("暂无未完成任务，所有目标都已达成！")
        return

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("#### 开启番茄专注")
        task_names = [t["name"] for t in active_tasks]
        chosen_name = st.selectbox("选择本次专注任务", task_names, key="pomo_task")
        mode = st.radio(
            "选择时长模式",
            ["标准番茄（25分钟）", "深度攻坚（45分钟）", "答辩快速演示（5秒倒计时记25分钟）"],
            horizontal=False,
        )

        if st.button("开始专注倒计时", type="primary"):
            if "5秒" in mode:
                total_sec = 5
                credit_minutes = 25
            elif "45" in mode:
                total_sec = 45 * 60
                credit_minutes = 45
            else:
                total_sec = 25 * 60
                credit_minutes = 25

            progress_bar = st.progress(0)
            timer_placeholder = st.empty()

            for elapsed in range(total_sec):
                rem_sec = total_sec - elapsed
                mins, secs = divmod(rem_sec, 60)
                timer_placeholder.markdown(f"### 专注进行中：`{mins:02d}:{secs:02d}`")
                progress_bar.progress((elapsed + 1) / total_sec)
                time.sleep(1)

            timer_placeholder.success(f"专注完成！已自动为「{chosen_name}」记录 {credit_minutes} 分钟学习时长。")

            # 自动累计到对应任务与日志
            for t in data["tasks"]:
                if t["name"] == chosen_name:
                    t["completed_hours"] = round(
                        min(float(t["total_hours"]), float(t["completed_hours"]) + credit_minutes / 60.0), 2
                    )
                    break
            data["focus_logs"].append(
                {
                    "date": date.today().isoformat(),
                    "task_name": chosen_name,
                    "minutes": credit_minutes,
                }
            )
            save_data(data)
            st.balloons()

    with col_right:
        st.markdown("#### 手动补录学习时长")
        manual_task = st.selectbox("补录任务", task_names, key="manual_task")
        manual_mins = st.number_input("本次学习分钟数", min_value=10, max_value=300, value=45, step=5)
        if st.button("记录本次学习", use_container_width=True):
            for t in data["tasks"]:
                if t["name"] == manual_task:
                    t["completed_hours"] = round(
                        min(float(t["total_hours"]), float(t["completed_hours"]) + manual_mins / 60.0), 2
                    )
                    break
            data["focus_logs"].append(
                {
                    "date": date.today().isoformat(),
                    "task_name": manual_task,
                    "minutes": int(manual_mins),
                }
            )
            save_data(data)
            st.success(f"已补录 {manual_mins} 分钟至「{manual_task}」！")
            st.rerun()


def tab_analytics_and_ai(
    data: Dict[str, Any],
    daily_capacity: float,
    api_base: str,
    model_name: str,
    api_key: str,
) -> None:
    """标签页 4：可视化进度看板 + 本地诊断/AI 复习顾问。"""
    st.subheader("复习数据看板")

    tasks = data["tasks"]
    logs = data["focus_logs"]

    if tasks:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### 各科目已完成 vs 剩余时长（小时）")
            chart_rows = []
            for t in tasks:
                done = min(float(t["completed_hours"]), float(t["total_hours"]))
                rem = max(0.0, round(float(t["total_hours"]) - done, 2))
                chart_rows.append({"任务": t["name"], "状态": "已完成", "小时": done})
                chart_rows.append({"任务": t["name"], "状态": "剩余", "小时": rem})
            df_prog = pd.DataFrame(chart_rows)

            if HAS_ALTAIR:
                chart1 = (
                    alt.Chart(df_prog)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("任务:N", sort="-x", title=None),
                        x=alt.X("小时:Q", title="时长（小时）"),
                        color=alt.Color(
                            "状态:N",
                            scale=alt.Scale(domain=["已完成", "剩余"], range=["#2563EB", "#CBD5E1"]),
                        ),
                        tooltip=["任务", "状态", "小时"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart1, use_container_width=True)
            else:
                pivot_df = df_prog.pivot(index="任务", columns="状态", values="小时").fillna(0)
                st.bar_chart(pivot_df)

        with col2:
            st.markdown("##### 每日专注学习趋势（分钟）")
            if logs:
                df_logs = pd.DataFrame(logs)
                df_daily = df_logs.groupby("date", as_index=False)["minutes"].sum().sort_values("date")
                if HAS_ALTAIR:
                    chart2 = (
                        alt.Chart(df_daily)
                        .mark_area(
                            line={"color": "#0EA5E9", "strokeWidth": 2.5},
                            color=alt.Gradient(
                                gradient="linear",
                                stops=[
                                    alt.GradientStop(color="rgba(14,165,233,0.35)", offset=0),
                                    alt.GradientStop(color="rgba(14,165,233,0.03)", offset=1),
                                ],
                                x1=1,
                                x2=1,
                                y1=0,
                                y2=1,
                            ),
                        )
                        .encode(
                            x=alt.X("date:N", title="日期"),
                            y=alt.Y("minutes:Q", title="专注分钟数"),
                            tooltip=["date", "minutes"],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(chart2, use_container_width=True)
                else:
                    st.line_chart(df_daily.set_index("date")["minutes"])
            else:
                st.info("完成一次番茄钟或手动补录后，这里将展示你的每日学习曲线。")

    st.divider()
    st.subheader("智能复习诊断与 AI 顾问")

    # 1. 本地零依赖诊断（永远可用）
    st.markdown(build_local_diagnosis(tasks, daily_capacity))

    # 2. 可选大模型自由提问
    st.markdown("#### 向 AI 复习顾问提问（可选）")
    user_q = st.text_input(
        "输入你的复习困惑",
        placeholder="例如：离量子力学考试只剩9天，我应该怎么分配课本复习和刷真题的时间？",
    )
    if st.button("获取 AI 定制建议"):
        if not user_q.strip():
            st.warning("请先输入你的问题。")
        elif not api_key.strip():
            st.info("未检测到 API Key：请在左侧栏展开「可选：接入大模型 API 顾问」填入 Key；上方已为你提供本地智能诊断结果。")
        else:
            with st.spinner("正在结合你的任务清单生成定制建议..."):
                reply = query_llm_advisor(tasks, user_q, api_base, api_key, model_name)
                st.markdown(reply)


def main() -> None:
    """应用主入口函数。"""
    st.set_page_config(
        page_title="期末复习与 DDL 智能规划助手",
        page_icon="📅",
        layout="wide",
    )
    inject_custom_css()

    if "study_data" not in st.session_state:
        st.session_state.study_data = load_data()

    data = st.session_state.study_data
    daily_capacity, horizon_days, api_base, model_name, api_key = render_sidebar(data)

    st.markdown('<div class="main-title">期末复习与 DDL 智能规划助手</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">多因子优先级排程 · 专注番茄钟打卡 · 进度可视化看板 · 智能复习诊断</div>',
        unsafe_allow_html=True,
    )

    render_kpi_header(data)
    st.write("")

    t1, t2, t3, t4 = st.tabs(["任务与 DDL 管理", "智能复习排程", "专注番茄钟", "数据看板与 AI 诊断"])
    with t1:
        tab_task_manager(data)
    with t2:
        tab_smart_schedule(data, daily_capacity, horizon_days)
    with t3:
        tab_pomodoro_focus(data)
    with t4:
        tab_analytics_and_ai(data, daily_capacity, api_base, model_name, api_key)


if __name__ == "__main__":
    main()