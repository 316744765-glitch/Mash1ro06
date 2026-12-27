"""血细胞智能分类系统 · 组员 C 的 Streamlit 网页工作台。

页面只做三件事：调用后端控制训练、调用后端做单图识别、读取评估结果展示。
训练线程、状态机、数据库、模型推理都留给 B/A 的模块；这里不写数据库。
默认是带明显提示的模拟模式；BLOODCELL_BACKEND=real 后才调用真实接口。
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from ui.backend import RealBackend, get_backend
from ui.contract import (
    ACTIVATION_CHOICES,
    ACTIVE_STATES,
    CLASS_COUNT,
    CLASS_NAMES,
    HISTORY_COLUMNS,
    MODEL_CHOICES,
    MODEL_INFO,
    SPLIT_SIZES,
    steps_per_epoch,
    OPTIMIZER_CHOICES,
    STATE_LABELS,
    STATE_TONES,
    TERMINAL_STATES,
    best_row,
    default_config,
    format_metric,
    format_percent,
    validate_run_config,
)
from ui.theme import CSS


st.set_page_config(
    page_title="血细胞智能分类系统",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# 基础常量与查询参数
# ---------------------------------------------------------------------------
PAGE_CHOICES = ("训练控制", "单图识别", "实验对比")
PAGE_SLUG = {"训练控制": "train", "单图识别": "predict", "实验对比": "compare"}
SLUG_PAGE = {v: k for k, v in PAGE_SLUG.items()}
PAGE_LABELS = {
    "训练控制": "01   训练控制",
    "单图识别": "02   单图识别",
    "实验对比": "03   实验对比",
}
NO_RUN_LABEL = "__no_run_selected__"
HISTORY_VALUE_COLS = ("train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "seconds")


def _qget(key: str) -> str | None:
    """Query params 在旧版 Streamlit 可能是 list；这里统一成字符串。"""
    try:
        value = st.query_params.get(key)
    except Exception:
        return None
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return None
    return str(value)


def _flash(message: str) -> None:
    st.session_state["_flash_message"] = message


def _show_flash() -> None:
    message = st.session_state.pop("_flash_message", None)
    if message:
        st.toast(str(message), icon="✅")


def _set_query(**values: str) -> None:
    for key, value in values.items():
        st.query_params[key] = value


def _goto_run(run_id: str) -> None:
    # 不在控件实例化后写控件的 session_state，改 query param，下一次 rerun 前同步。
    _set_query(run=str(run_id))
    st.rerun()


def _goto_page(page: str) -> None:
    _set_query(nav=PAGE_SLUG[page])
    st.rerun()


def _on_nav_change() -> None:
    page = st.session_state.get("nav_radio", PAGE_CHOICES[0])
    _set_query(nav=PAGE_SLUG.get(page, "train"))


def _on_run_pick() -> None:
    value = st.session_state.get("sidebar_run_picker")
    if value and value != NO_RUN_LABEL:
        _set_query(run=str(value))
    else:
        st.query_params.clear()
        _set_query(nav=PAGE_SLUG.get(st.session_state.get("nav_radio", PAGE_CHOICES[0]), "train"))


def _prepare_query_state(runs: list[str]) -> None:
    """在 sidebar 控件创建之前，把 URL 恢复成 widget 的 session state。"""
    slug = _qget("nav") or "train"
    page = SLUG_PAGE.get(slug, PAGE_CHOICES[0])
    st.session_state["nav_radio"] = page
    _set_query(nav=PAGE_SLUG[page])

    run_q = _qget("run")
    if run_q and run_q not in runs:
        _flash(f"找不到任务 {run_q}，已回到任务列表。可能是 cookie 或链接已过期。")
        run_q = None
        st.query_params.clear()
        _set_query(nav=PAGE_SLUG[page])
    st.session_state["sidebar_run_picker"] = run_q or NO_RUN_LABEL


def _selected_run_from_state() -> str | None:
    value = st.session_state.get("sidebar_run_picker")
    if not value or value == NO_RUN_LABEL:
        return None
    return str(value)


def _run_picker_format(value: str) -> str:
    if value == NO_RUN_LABEL:
        return "— 请选择一个任务 —"
    return value


# ---------------------------------------------------------------------------
# HTML 小部件
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _empty_block(symbol: str, title: str, body: str) -> str:
    return (
        '<div class="empty-state">'
        f'<div class="empty-symbol">{_esc(symbol)}</div>'
        f"<h4>{_esc(title)}</h4>"
        f"<p>{body}</p>"
        "</div>"
    )


def _page_header(eyebrow: str, title: str, lede: str) -> None:
    st.html(
        f'<div class="eyebrow">{_esc(eyebrow)}</div>'
        f'<h1 class="page-title">{_esc(title)}</h1>'
        f'<p class="lede">{lede}</p>'
        '<div class="top-rule"></div>'
    )


def _section_heading(kicker: str, heading: str, aside: str = "") -> None:
    aside_html = f'<span class="aside">{_esc(aside)}</span>' if aside else ""
    st.html(
        '<div class="section-heading"><div>'
        f'<span class="kicker">{_esc(kicker)}</span><h3>{_esc(heading)}</h3>'
        f"</div>{aside_html}</div>"
    )


def _render_sidebar(backend: Any, runs: list[str], runs_error: str | None) -> None:
    with st.sidebar:
        st.html(
            '<div class="bm-brand">'
            '<span class="bm-mark">BC</span>'
            '<span class="bm-word"><b>BLOODMNIST</b><span>C / WEB CONSOLE</span></span>'
            "</div>"
        )
        st.markdown('<div class="side-label">Pages / 页面</div>', unsafe_allow_html=True)
        st.radio(
            "页面导航",
            PAGE_CHOICES,
            format_func=lambda p: PAGE_LABELS[p],
            key="nav_radio",
            label_visibility="collapsed",
            on_change=_on_nav_change,
        )
        st.html('<div class="side-rule"></div>')
        st.markdown('<div class="side-label">Current task / 当前任务</div>', unsafe_allow_html=True)

        if runs_error:
            st.error("读取任务列表失败")
            st.caption(runs_error[:280])
        else:
            # query → state；每次 rerun 的同步发生在 widget 创建之前。
            if st.session_state.get("sidebar_run_picker") not in ([NO_RUN_LABEL] + runs):
                st.session_state["sidebar_run_picker"] = NO_RUN_LABEL
            st.selectbox(
                "选择一个已保存的任务",
                options=[NO_RUN_LABEL] + list(runs),
                format_func=_run_picker_format,
                key="sidebar_run_picker",
                label_visibility="collapsed",
                on_change=_on_run_pick,
            )
            st.markdown(
                '<div class="side-hint">刷新、关闭页面都不会停止训练。'
                "页面只按当前 run_id 读取后台状态。</div>",
                unsafe_allow_html=True,
            )

        st.html('<div class="side-rule"></div>')
        st.markdown('<div class="side-label">Workflow / 操作顺序</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-hint">请用上方 <b>Pages / 页面</b> 的带圆点菜单切换页面。<br>'
            "① 看实时状态与曲线 → ② 上传验证图看八类概率 → ③ 读实验对比。</div>",
            unsafe_allow_html=True,
        )
        st.html('<div class="side-rule"></div>')
        st.markdown('<div class="side-label">Runtime</div>', unsafe_allow_html=True)
        if backend.is_mock:
            st.html('<span class="mode-pill mock">● 模拟模式 · MOCK</span>')
        else:
            st.html('<span class="mode-pill real">● 真实接口 · REAL</span>')
        st.html(
            '<div class="side-footer">BloodMNIST · 8 类 · 64 × 64<br>'
            "仅用于课程教学与演示，不构成医疗诊断。</div>"
        )


def _render_mode_banner(backend: Any) -> None:
    if backend.is_mock:
        st.html(
            '<div class="mock-banner"><span class="tag">MOCK</span><div>'
            "<b>模拟模式已开启：当前为页面开发与联调。</b> "
            "训练进度、模型、评估图及预测概率都由本地模拟数据生成，"
            "<b>不是真实训练成绩</b>。正式演示前应切换到真实接口（BLOODCELL_BACKEND=real）。"
            "</div></div>"
        )
    else:
        st.html(
            '<div class="real-banner"><span class="tag">REAL</span><div>'
            "<b>真实接口模式。</b> 页面调用 control / predict 与 runs/&lt;run_id&gt;/eval/；"
            "找不到模型或评估文件时显示空状态，不显示模拟数据。"
            "</div></div>"
        )


def _render_setup_required(backend: Any) -> None:
    _page_header(
        "REAL BACKEND / SETUP",
        "真实接口还没有接上",
        "页面保留了正式接口入口；缺少队友模块时不会退回模拟数据，以免把样例当成绩。",
    )
    with st.container(border=True):
        st.html(
            _empty_block(
                "↗",
                "缺少 B / A 的真实模块",
                "按任务书约定，网页只调用 control、predict 并读取 A 的 eval 文件。"
                "请先把真实模块放到 blood-cell 目录，再重新启动。",
            )
        )
        st.markdown("**当前连接检查**")
        st.code(str(backend.connection_error or "未找到 control / predict 模块"), language="text")
        st.markdown("**接入前检查清单**")
        st.markdown(
            "1. 将 B 的 `control.py`、`predict.py`（及 `models.py`、`train.py`）放到本目录。\n"
            "2. 将 A 的 `dataset.py`、`evaluate.py`、`artifacts/` 与测试数据放到本目录。\n"
            "3. 启用的权重放在 `runs/<run_id>/best.pt`，最终评估放在 `runs/<run_id>/eval/`。\n"
            "4. 在 PowerShell 设置 `$env:BLOODCELL_BACKEND='real'`，再运行 `python -m streamlit run app.py`。"
        )
        st.caption("不满足条件时页面会用空状态提示；不会把模拟任务、模拟概率当成真实结果。")


# ---------------------------------------------------------------------------
# 数据读取工具：所有页面函数都用它们包住可能缺失的真实接口输出
# ---------------------------------------------------------------------------
def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _safe_int(value: Any) -> int | None:
    number = _safe_float(value)
    if number is None:
        return None
    try:
        return int(number)
    except (TypeError, ValueError):
        return None


def _clean_history(history: Any) -> pd.DataFrame:
    if history is None:
        return pd.DataFrame(columns=list(HISTORY_COLUMNS))
    if not isinstance(history, pd.DataFrame):
        try:
            history = pd.DataFrame(history)
        except Exception:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
    frame = history.copy()
    for column in ("epoch", *HISTORY_VALUE_COLS):
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["epoch"]).copy()
    if frame.empty:
        return pd.DataFrame(columns=list(HISTORY_COLUMNS))
    frame["epoch"] = frame["epoch"].astype(int)
    return frame.sort_values("epoch", kind="stable").reset_index(drop=True)


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=list(HISTORY_COLUMNS))


def _best_row_from_frame(frame: pd.DataFrame) -> dict[str, Any] | None:
    if frame.empty or frame["val_loss"].notna().sum() == 0:
        return None
    records = frame.loc[frame["val_loss"].notna()].to_dict("records")
    try:
        return best_row(records)
    except Exception:
        return None


def _sum_seconds(frame: pd.DataFrame) -> float | None:
    if frame.empty or "seconds" not in frame.columns:
        return None
    seconds = pd.to_numeric(frame["seconds"], errors="coerce")
    if seconds.notna().sum() == 0:
        return None
    return float(seconds.sum(skipna=True))


def _model_name(model_id: Any) -> str:
    mid = str(model_id or "?")
    return f"{mid} · {MODEL_INFO.get(mid, {}).get('short', mid)}"


def _condition_label(overview: dict[str, Any]) -> str:
    config = overview.get("config") or {}
    device = config.get("device") or config.get("device_name") or "未记录 device"
    return str(device)


def _eval_is_mock(evaluation: dict[str, Any] | None) -> bool:
    return bool(evaluation) and str((evaluation or {}).get("source", "")).lower() == "mock"


def _overviews_for(backend: Any, runs: list[str]) -> list[dict[str, Any]]:
    """一趟读取状态、配置、历史与（若有）评估；每项都容错。"""
    rows: list[dict[str, Any]] = []
    for run_id in runs:
        status: dict[str, Any] = {}
        status_error = None
        try:
            value = backend.status(run_id)
            status = value if isinstance(value, dict) else {}
        except Exception as exc:  # 真实接口坏掉时，其余任务仍可读
            status_error = str(exc)
        try:
            config = backend.get_config(run_id) or {}
            if not isinstance(config, dict):
                config = {}
        except Exception:
            config = {}
        try:
            history = _clean_history(backend.get_history(run_id))
        except Exception:
            history = _empty_history()
        try:
            evaluation = backend.load_evaluation(run_id)
            if not isinstance(evaluation, dict):
                evaluation = None
        except Exception:
            evaluation = None
        best = _best_row_from_frame(history)
        rows.append(
            {
                "run_id": run_id,
                "status": status,
                "state": str(status.get("state", "ERROR" if status_error else "IDLE")).upper(),
                "config": config,
                "history": history,
                "evaluation": evaluation,
                "best": best,
                "total_seconds": _sum_seconds(history),
                "status_error": status_error,
            }
        )
    return rows


def _unregistered_checkpoint_runs(backend: Any, registered_runs: list[str]) -> list[str]:
    """Formal checkpoint directories that the control database does not list.

    B's first handoff shipped a valid ``run_001/best.pt`` without
    ``control.db``.  Such a weight can honestly be used for single-image
    prediction, but it must stay visibly separate from a control-confirmed
    DONE task: it cannot be paused/resumed/stopped or counted as a finished
    formal experiment.
    """
    getter = getattr(backend, "list_checkpoint_runs", None)
    if not callable(getter):
        return []
    try:
        candidates = getter()
    except Exception:
        return []
    registered = set(registered_runs)
    found: list[str] = []
    for value in candidates or []:
        run_id = str(value)
        if run_id in registered:
            continue
        try:
            config = backend.get_config(run_id) or {}
            if not isinstance(config, dict) or config.get("model_id") not in MODEL_CHOICES:
                continue
            if backend.best_checkpoint_path(run_id) is None:
                continue
        except Exception:
            continue
        found.append(run_id)
    return found


def _config_one_line(config: dict[str, Any]) -> str:
    model_id = str(config.get("model_id", "?"))
    lr = _safe_float(config.get("lr"))
    lr_text = f"{lr:g}" if lr is not None else "—"
    return (
        f"{_model_name(model_id)}　·　lr {lr_text}　·　{config.get('optimizer', '—')}"
        f"　·　{config.get('activation', '—')}　·　batch {config.get('batch_size', '—')}"
        f"　·　{config.get('epochs', '—')} 轮　·　seed {config.get('seed', '—')}"
    )


# ---------------------------------------------------------------------------
# 01 训练控制
# ---------------------------------------------------------------------------
# Keep the short explanation by each control. The question mark gives an example.
_MODEL_TIPS = {
    "M1": "两层卷积，结构最简单。第一次可以先用它，但长得很像的细胞可能分不清。",
    "M2": "三层卷积，训练时会随机关掉一部分神经元，减少死记硬背。比 M1 多算一层，训练可能更慢。",
    "M3": "五层卷积，把前面学到的细节传给后面一起用。能学更复杂的特征，但计算步骤多，未必更快。",
}
_OPTIMIZER_TIPS = {
    "Adam": "自动调整每个参数的步子，上手简单。比 AdamW 少了一道限制，可能更容易死记训练图。",
    "AdamW": "更新时还会把模型的权重往小调，减少死记硬背。但限制太强，模型也可能学不够。",
}
_ACTIVATION_TIPS = {
    "ReLU": "把负数变成 0，正数原样保留。算得快，但会丢掉负值里的信息。",
    "GELU": "让一部分负值也能通过，变化更平滑。计算稍复杂，不一定认得更准。",
}


def _parameter_tip(text: str) -> None:
    st.html(f'<div class="parameter-tip">{_esc(text)}</div>')


def _training_preview(config: dict[str, Any]) -> None:
    """Explain the pending form only. Never read or start a training task here."""
    defaults = default_config(config["model_id"])
    batches = steps_per_epoch(config)
    epochs = config["epochs"]
    batch = config["batch_size"]
    model = config["model_id"]
    with st.container(border=True):
        _section_heading("PREVIEW", "按这组设置，会怎么训练？", "新实验预览")
        st.markdown(
            f"训练集有 **{SPLIT_SIZES['train']:,} 张**图。{model} 每次最多看 **{batch:,} 张**，"
            "看完一批就调整一次参数。最后一批不够也算一次。"
        )
        st.html(
            '<div class="mini-stats">'
            f'<div class="mini-stat"><div class="label">每轮更新</div><div class="value">{batches:,} 次</div></div>'
            f'<div class="mini-stat"><div class="label">训练轮数</div><div class="value">{epochs} 轮</div></div>'
            f'<div class="mini-stat"><div class="label">总共更新</div><div class="value">{batches * epochs:,} 次</div></div>'
            '</div>'
        )
        ratio = config["lr"] / defaults["lr"]
        if math.isclose(ratio, 1):
            lr_note = f'这是 {model} 的默认值。如果训练时损失忽高忽低，可以试试 {defaults["lr"] / 2:g}。'
        elif ratio > 1:
            lr_note = "比默认值大。开始时可能进步更快，但如果损失忽高忽低，可以调小一点。"
        else:
            lr_note = "比默认值小。每次调整更谨慎，如果很多轮都没进步，可以调回默认值试试。"
        if not math.isclose(ratio, 1):
            lr_note += f"（默认 {defaults['lr']:g}）"
        st.markdown(f"**学习率 {config['lr']:g}**　{lr_note}")
        st.markdown(
            f"**随机种子 {config['seed']}**　"
            + ("固定这个数，方便比较两次实验的结果。" if config["seed"] == defaults["seed"]
               else "换了随机起点。想比较两组设置，请让两次用同一个种子。")
        )
        _parameter_tip("这里只预览新实验。点击“开始新训练”后，才会创建任务并显示进度。")


def _init_new_experiment_state() -> None:
    if st.session_state.get("new_model_id") not in MODEL_CHOICES:
        st.session_state["new_model_id"] = MODEL_CHOICES[0]
    for key, value in default_config(st.session_state["new_model_id"]).items():
        if key == "model_id":
            continue
        st.session_state.setdefault(f"new_{key}", value)


def _reset_defaults_for_model() -> None:
    model_id = st.session_state.get("new_model_id", "M1")
    for key, value in default_config(model_id).items():
        if key != "model_id":
            st.session_state[f"new_{key}"] = value


def _active_runs(backend: Any, runs: list[str]) -> list[tuple[str, str]]:
    active: list[tuple[str, str]] = []
    for run_id in runs:
        try:
            state = str((backend.status(run_id) or {}).get("state", "")).upper()
        except Exception:
            continue
        if state in ACTIVE_STATES:
            active.append((run_id, state))
    return active


def _alt_axis_style() -> dict[str, Any]:
    return {
        "gridColor": "#e4ece8",
        "domainColor": "#c8d9d3",
        "tickColor": "#c8d9d3",
        "labelColor": "#607975",
        "titleColor": "#607975",
        "labelFontSize": 11,
        "titleFontSize": 11,
    }


def _loss_chart(frame: pd.DataFrame) -> alt.LayerChart | alt.Chart:
    long = frame.melt(
        id_vars=["epoch"], value_vars=["train_loss", "val_loss"], var_name="curve", value_name="loss"
    ).dropna(subset=["loss"])
    long["curve"] = long["curve"].map({"train_loss": "训练损失", "val_loss": "验证损失"})
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("epoch:Q", title="轮次", axis=alt.Axis(tickMinStep=1, ** _alt_axis_style())),
            y=alt.Y("loss:Q", title="损失", axis=alt.Axis(**_alt_axis_style())),
            color=alt.Color(
                "curve:N",
                scale=alt.Scale(domain=["训练损失", "验证损失"], range=["#7eb7aa", "#0d665d"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("epoch:Q", title="轮次"),
                alt.Tooltip("curve:N", title="曲线"),
                alt.Tooltip("loss:Q", format=".4f", title="损失"),
            ],
        )
        .properties(height=245)
    )
    return chart


def _score_chart(frame: pd.DataFrame) -> alt.Chart:
    long = frame.melt(
        id_vars=["epoch"], value_vars=["train_acc", "val_acc", "val_macro_f1"],
        var_name="metric", value_name="value",
    ).dropna(subset=["value"])
    long["metric"] = long["metric"].map(
        {"train_acc": "训练准确率", "val_acc": "验证准确率", "val_macro_f1": "验证 Macro-F1"}
    )
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("epoch:Q", title="轮次", axis=alt.Axis(tickMinStep=1, **_alt_axis_style())),
            y=alt.Y(
                "value:Q", title="分数",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", **_alt_axis_style()),
            ),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(
                    domain=["训练准确率", "验证准确率", "验证 Macro-F1"],
                    range=["#7eb7aa", "#2d7d93", "#d09435"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("epoch:Q", title="轮次"),
                alt.Tooltip("metric:N", title="指标"),
                alt.Tooltip("value:Q", format=".4f", title="分数"),
            ],
        )
        .properties(height=245)
    )
    return chart


def _format_history_for_display(frame: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    columns = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "seconds"]
    view = frame.tail(limit).copy()
    view["epoch"] = view["epoch"].astype(int).astype(str)
    for column in ("train_loss", "val_loss"):
        view[column] = view[column].map(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
    for column in ("train_acc", "val_acc", "val_macro_f1"):
        view[column] = view[column].map(lambda v: f"{v:.4f}" if pd.notna(v) else "—")
    view["seconds"] = view["seconds"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
    return view.rename(
        columns={
            "epoch": "轮次", "train_loss": "训练损失", "val_loss": "验证损失",
            "train_acc": "训练准确率", "val_acc": "验证准确率",
            "val_macro_f1": "验证 Macro-F1", "seconds": "用时(秒)",
        }
    )[["轮次", "训练损失", "验证损失", "训练准确率", "验证准确率", "验证 Macro-F1", "用时(秒)"]]


@st.fragment(run_every="1s")
def _training_live_panel(backend: Any, run_id: str | None) -> None:
    """每秒只读一次当前任务状态；不触发 start，web 线程也不训练。"""
    with st.container(border=True):
        if not run_id:
            _section_heading("LIVE RUN", "当前任务", "每秒只读")
            st.html(
                _empty_block(
                    "⌁",
                    "暂无当前任务",
                    "在左侧选好参数并点击“开始新训练”，这里会显示轮次、进度、损失、验证曲线。"
                    "刷新或重新打开网页不会自动开始新的训练。",
                )
            )
            return

        try:
            entry = backend.status(run_id) or {}
            config = backend.get_config(run_id) or {}
            history = _clean_history(backend.get_history(run_id))
        except Exception as exc:
            st.error(f"读取任务 {run_id} 失败：{exc}")
            st.caption("页面不会用模拟状态补齐；请检查 run_id、后端进程和数据库。")
            return

        state = str(entry.get("state", "ERROR")).upper()
        label = STATE_LABELS.get(state, state)
        tone = STATE_TONES.get(state, "neutral")
        message = str(entry.get("message") or "")
        is_demo = bool(entry.get("is_demo"))
        source = "模拟演示" if is_demo else ("模拟任务" if backend.is_mock else "真实任务")

        st.html(
            '<div class="state-panel-head"><div>'
            '<div class="eyebrow" style="margin-bottom:.15rem;">LIVE RUN / 实时任务</div>'
            f'<div class="run-title">{_esc(run_id)}</div></div>'
            f'<div><span class="soft-tag">{_esc(source)}</span>　'
            f'<span class="state-chip {tone}">{_esc(label)}</span></div></div>'
            f'<div class="run-subtitle">{_esc(_config_one_line(config))}</div>'
            f'<div class="status-message">{_esc(message or "状态由后端返回，页面不自行推断。")}</div>'
        )

        total_epochs = _safe_int(entry.get("total_epochs")) or _safe_int(config.get("epochs")) or 1
        epoch = _safe_int(entry.get("epoch")) or 0
        step = _safe_int(entry.get("step")) or 0
        total_steps = _safe_int(entry.get("total_steps")) or 0
        fraction = max(0.0, min(1.0, step / total_steps)) if total_steps else 0.0
        st.progress(
            fraction,
            text=f"轮次 {epoch} / {total_epochs}　·　累计更新 {step:,} / {total_steps:,} 步　·　{fraction:.1%}",
        )

        best = _best_row_from_frame(history)
        if best is not None:
            best_text = f"{float(best['val_loss']):.4f}（第 {int(best['epoch'])} 轮）"
        else:
            best_text = "待实测"
        st.html(
            '<div class="mini-stats">'
            f'<div class="mini-stat"><div class="label">当前轮次 / 总轮次</div><div class="value">{epoch} / {total_epochs}</div></div>'
            f'<div class="mini-stat"><div class="label">累计参数更新步数</div><div class="value">{step:,}</div></div>'
            f'<div class="mini-stat"><div class="label">最佳验证损失</div><div class="value">{_esc(best_text)}</div></div>'
            "</div>"
        )

        button_cols = st.columns(3)
        with button_cols[0]:
            pause_clicked = st.button(
                "暂停", key=f"pause_{run_id}", width="stretch",
                disabled=state != "RUNNING", help="仅 RUNNING 时可暂停。B 会在本批结束后存 pause.pt。",
            )
        with button_cols[1]:
            resume_clicked = st.button(
                "继续", key=f"resume_{run_id}", width="stretch",
                disabled=state != "PAUSED", help="仅 PAUSED 时可继续。沿原 run_id 与配置恢复。",
            )
        with button_cols[2]:
            stop_clicked = st.button(
                "停止", key=f"stop_{run_id}", width="stretch",
                disabled=state not in ("RUNNING", "PAUSED"),
                help="训练中或已暂停时可停止；停止后该任务不能继续。",
            )

        action = None
        if pause_clicked:
            action = "pause"
        elif resume_clicked:
            action = "resume"
        elif stop_clicked:
            action = "stop"
        if action:
            try:
                backend.send(run_id, action)
            except Exception as exc:
                st.error(f"发送 {action} 失败：{exc}")
            else:
                _flash(f"已提交 {action} 指令。状态以后端查询为准。")
                st.rerun(scope="app")

        st.caption(
            "每 1 秒读取一次 control.status(run_id)。按钮返回只代表“指令已提交”；"
            "PAUSING / STOPPING 阶段请等待，不要重复点击。"
        )
        if state == "ERROR":
            st.info("任务处于 ERROR。请检查 message、进程日志与断点文件；当前界面不提供手册之外的恢复接口。")

        if history.empty:
            st.info("暂无验证记录：每完成一轮，history.csv 会追加一行，这里会显示损失与验证曲线。")
        else:
            if best is not None:
                st.caption(
                    f"最佳验证损失：{float(best['val_loss']):.4f}（第 {int(best['epoch'])} 轮）。"
                    "最佳轮次按 val_loss 严格最小值选取。"
                )
            chart_tabs = st.tabs(["损失曲线", "分数曲线"])
            with chart_tabs[0]:
                st.altair_chart(_loss_chart(history), width="stretch")
            with chart_tabs[1]:
                st.altair_chart(_score_chart(history), width="stretch")
            with st.expander("查看 history.csv（最近 8 轮）", expanded=False):
                st.dataframe(_format_history_for_display(history), hide_index=True, width="stretch")
                st.caption("准确率按 0 到 1 存储；表格显示时保留 4 位小数。每完成一轮追加一行。")

        # 让父页面在任务刚结束时重新计算“是否有活动任务”，从而重新启用开始按钮。
        was_active_key = f"_run_was_active_{run_id}"
        if state in ACTIVE_STATES:
            st.session_state[was_active_key] = True
        elif state in TERMINAL_STATES and st.session_state.get(was_active_key):
            st.session_state[was_active_key] = False
            st.rerun(scope="app")


def _render_training(backend: Any, current_run: str | None, runs: list[str]) -> None:
    _page_header(
        "01 / TRAIN　·　训练控制",
        "设置训练参数",
        "第一次可以用默认设置。想看某一项有没有用，每次只改一项。"
        "<b>切换模型会重置其余六项。</b>如果只想认图，直接去“单图识别”即可。",
    )
    st.html("""<style>
        .parameter-tip {color:var(--ink-soft); font-size:.89rem; line-height:1.6;
                        margin:-.4rem 0 .1rem; overflow-wrap:anywhere}
    </style>""")
    missing_control = _unregistered_checkpoint_runs(backend, runs)
    if missing_control:
        st.warning(
            "已在 runs/ 中发现正式权重 "
            + "、".join(f"`{run_id}`" for run_id in missing_control)
            + "，但 control.list_runs() 没有登记（缺少 B 的 control.db）。"
            "先到“单图识别”可使用该权重做真实预测；"
            "训练控制、暂停/继续/停止仍须等 control.db 补齐后才能联调，页面不会伪造状态。"
            "补齐前已锁定“开始新训练”：空控制库可能再次分配 run_001 并覆盖现有正式文件。"
        )
    left, right = st.columns([1.08, 1], gap="medium")
    _init_new_experiment_state()
    active = _active_runs(backend, runs)

    with left:
        with st.container(border=True):
            _section_heading("NEW EXPERIMENT", "新建实验", "问号里有例子")
            model_id = st.selectbox(
                "模型结构", MODEL_CHOICES,
                format_func=lambda m: f"{m} · {MODEL_INFO[m]['name']}",
                key="new_model_id", on_change=_reset_defaults_for_model,
                help="三种模型都认同样的八类细胞。M1 适合做起点，M2 尝试减少死记硬背，M3 能把前面几层学到的细节用到后面。切换模型会重设下面六项。",
            )
            _parameter_tip(_MODEL_TIPS[model_id])

            c1, c2 = st.columns(2)
            with c1:
                lr = st.number_input(
                    "学习率 lr", min_value=1e-6, max_value=1.0, step=0.0001,
                    format="%.6f", key="new_lr",
                    help="控制每次调整的幅度。比如从 0.001 调到 0.0005，基础步幅就减半了。其他设置先不动，看看模型识别验证集图片时，出错的情况有没有减少。",
                )
                _parameter_tip("每次改多少。调大可能学得快，也容易调过头。调小通常更稳，但可能学得慢。")
            with c2:
                optimizer = st.selectbox(
                    "优化器", OPTIMIZER_CHOICES, key="new_optimizer",
                    help="决定怎么改参数。Adam 会根据之前的调整决定下一步怎么走。AdamW 还会让权重逐渐变小。训练图认得准、新图却总认错时，可以对比两者。",
                )
                _parameter_tip(_OPTIMIZER_TIPS[optimizer])
            c3, c4 = st.columns(2)
            with c3:
                activation = st.selectbox(
                    "激活函数", ACTIVATION_CHOICES, key="new_activation",
                    help="决定一层算出的信号怎样传给下一层，让模型能学习复杂的图像特征。比如某个信号是 −1，ReLU 会把它清零，GELU 会保留一小部分，约为 −0.16。",
                )
                _parameter_tip(_ACTIVATION_TIPS[activation])
            with c4:
                batch_size = st.number_input(
                    "批大小 batch_size", min_value=1, max_value=4096, step=1, key="new_batch_size",
                    help="每次一起看几张图。比如从 64 改成 32，单次占用的内存更少，但看完同样多的图片需要更新更多次。",
                )
                _parameter_tip("每批看几张图。调大后每次更新通常更稳，但更占内存。调小省内存，波动可能更大。")
            c5, c6 = st.columns(2)
            with c5:
                epochs = st.number_input(
                    "训练轮数 epochs", min_value=1, max_value=200, step=1, key="new_epochs",
                    help="看完全部训练图算一轮。只想体验可以先跑 2 轮。如果训练图认得越来越准，验证图反而越认越差，就不必再加轮数。",
                )
                _parameter_tip("整套图学几遍。少跑几轮省时间，但可能没学够。多跑能多练习，也可能只记住训练图。")
            with c6:
                seed = st.number_input(
                    "随机种子 seed", min_value=0, max_value=100000, step=1, key="new_seed",
                    help="它影响模型的起点、图片顺序和随机翻转等。比较两种学习率时都用 42。想看结果稳不稳，再换成 43 重新跑一次。",
                )
                _parameter_tip("固定它方便公平比较。换一个能看结果稳不稳，但多次试跑更费时。数字越大并不会越准。")

            config = {
                "model_id": model_id,
                "lr": float(lr),
                "optimizer": optimizer,
                "activation": activation,
                "batch_size": int(batch_size),
                "epochs": int(epochs),
                "seed": int(seed),
            }
            try:
                validate_run_config(config)
                config_error = None
            except Exception as exc:
                config_error = str(exc)

            with st.expander("查看本次训练设置（JSON）", expanded=False):
                st.code(json.dumps(config, ensure_ascii=False, indent=2), language="json")
                st.caption("可以用这七项设置核对两次实验改了什么。")

            if active:
                active_id = active[0][0]
                # The live fragment updates the status badge every second; this
                # full-page notice deliberately avoids a stale state label.
                st.warning(
                    f"已有活动任务 {active_id}，当前占用后端。"
                    "请等它完成或停止后再新建训练。暂停的任务仍会占用训练位置。"
                )
            if config_error:
                st.error(f"配置校验失败：{config_error}")

            start_clicked = st.button(
                "开始新训练",
                type="primary",
                key="start_training",
                width="stretch",
                disabled=bool(active) or config_error is not None or bool(missing_control),
                help=(
                    "control.db 未登记已有 checkpoint，启动可能覆盖 run_001；"
                    "补齐原始控制库前按钮保持锁定。"
                    if missing_control
                    else "用当前设置从头训练，新任务会单独保存，不会覆盖之前的模型。"
                ),
            )
            if start_clicked:
                try:
                    run_id = backend.start(config)
                except Exception as exc:
                    st.error(f"启动失败：{exc}")
                else:
                    if not isinstance(run_id, str) or not run_id.strip():
                        st.error("control.start 返回了无效的 run_id；未启动页面轮询。")
                    else:
                        _flash(f"已创建 {run_id}，正在读取真实状态。")
                        _goto_run(run_id)

            # 第一轮互测：B 只需要这个七字段 JSON。导出内容与点击“开始新训练”
            # 传给 backend.start(config) 的字典是同一个对象，不写页面状态。
            st.download_button(
                "导出 exchange/config.json",
                data=(json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                file_name="config.json",
                mime="application/json",
                key="export_config",
                width="stretch",
                disabled=config_error is not None,
                help="下载这七项设置，方便下次对照。导出设置不会启动训练，也不包含训练好的模型。",
            )
            if backend.is_mock:
                st.caption("当前为模拟模式，进度和成绩只用于体验操作。")

    with right:
        if current_run or config_error:
            _training_live_panel(backend, current_run)
        if not config_error:
            _training_preview(config)


# ---------------------------------------------------------------------------
# 02 单图识别
# ---------------------------------------------------------------------------
def _probability_chart(probs: list[float], class_id: int) -> alt.Chart:
    frame = pd.DataFrame(
        {
            "class_id": list(range(CLASS_COUNT)),
            "label": [f"{i:02d}　{CLASS_NAMES[i]}" for i in range(CLASS_COUNT)],
            "probability": probs,
        }
    )
    frame["is_prediction"] = np.where(frame["class_id"] == class_id, "最高概率", "其他类别")
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, size=16)
        .encode(
            x=alt.X(
                "probability:Q", title="概率",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", **_alt_axis_style()),
            ),
            y=alt.Y("label:N", title=None, sort="-x", axis=alt.Axis(**_alt_axis_style())),
            color=alt.Color(
                "is_prediction:N",
                scale=alt.Scale(domain=["最高概率", "其他类别"], range=["#0d6a60", "#a9c8c0"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("class_id:Q", title="类别编号"),
                alt.Tooltip("label:N", title="中文类别"),
                alt.Tooltip("probability:Q", format=".4%", title="概率"),
            ],
        )
        .properties(height=272)
    )


def _validate_prediction_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise ValueError("predict_one 必须返回 dict")
    probs_raw = result.get("probs")
    if not isinstance(probs_raw, (list, tuple, np.ndarray)) or len(probs_raw) != CLASS_COUNT:
        raise ValueError(f"probs 必须是长度 {CLASS_COUNT} 的列表")
    probs = [float(x) for x in probs_raw]
    if any((not math.isfinite(x)) or x < 0.0 or x > 1.0 for x in probs):
        raise ValueError("probs 含非法值")
    total = sum(probs)
    if not (0.999 <= total <= 1.001):
        raise ValueError(f"probs 之和应接近 1，实际 {total:.6f}")
    class_id = int(result.get("class_id"))
    if not 0 <= class_id < CLASS_COUNT:
        raise ValueError("class_id 不在 0 到 7")
    confidence = float(result.get("confidence"))
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence 非法")
    if abs(confidence - max(probs)) > 1e-6:
        raise ValueError("confidence 与 probs 最大值不一致")
    if class_id != int(np.argmax(np.asarray(probs))):
        raise ValueError("class_id 不是最大概率的下标")
    return {
        "class_id": class_id,
        "label": str(result.get("label", "")),
        "probs": probs,
        "confidence": confidence,
    }


def _render_prediction(backend: Any, current_run: str | None, runs: list[str]) -> None:
    _page_header(
        "02 / PREDICT　·　单图识别",
        "上传一张血细胞图，读懂模型的判断",
        "选择 control 已登记为 DONE 且已有 best.pt 的模型；如果正式权重已交付但 control.db 缺记录，"
        "页面会明确标注“仅权重”，仍可先做单图预测。上传 PNG / JPEG。"
        "页面先校验并预览原图，再调用 B 的 <code>predict_one(image, checkpoint_path)</code>；"
        "展示固定类别顺序的 8 类概率和人工复核阈值提示。",
    )
    if backend.is_mock:
        st.caption("当前模型、图片、概率均为模拟数据，用于检查交互；不能用于诊断，也不能作为真实模型结论。")

    eligible: list[str] = []
    done_runs: set[str] = set()
    for run_id in runs:
        try:
            status = backend.status(run_id) or {}
            if str(status.get("state", "")).upper() != "DONE":
                continue
            if backend.best_checkpoint_path(run_id) is not None:
                eligible.append(run_id)
                done_runs.add(run_id)
        except Exception:
            continue
    unregistered = _unregistered_checkpoint_runs(backend, runs)
    for run_id in unregistered:
        if run_id not in eligible:
            eligible.append(run_id)

    if not eligible:
        with st.container(border=True):
            st.html(
                _empty_block(
                    "◌",
                    "暂无模型",
                    "单图识别只加载已完成（DONE）且存在 best.pt 的任务。"
                    "请先到“训练控制”完成一次训练；如果真实接口已接入，请确认 runs/&lt;run_id&gt;/best.pt 已生成。",
                )
            )
        return

    if st.session_state.get("pred_model") not in eligible:
        st.session_state["pred_model"] = current_run if current_run in eligible else eligible[0]
    config_col, threshold_col = st.columns([1.1, 0.9], gap="large")
    with config_col:
        selected_run = st.selectbox(
            "已保存的模型",
            eligible,
            format_func=lambda rid: (
                f"{rid} · {_model_name((backend.get_config(rid) or {}).get('model_id'))}"
                + ("" if rid in done_runs else " · 仅权重")
            ),
            key="pred_model",
            help="优先列出状态 DONE 且 best.pt 存在的任务；control.db 未附时，"
                 "也会列出可用正式权重并标注“仅权重”。",
        )
    with threshold_col:
        threshold = st.slider(
            "人工复核阈值",
            min_value=0.0,
            max_value=1.0,
            value=0.65,
            step=0.01,
            format="%.2f",
            key="review_threshold",
            help="最高概率严格低于阈值时才提示人工复核；等于阈值时不提示。比较使用未四舍五入的原值。",
        )
    config = backend.get_config(selected_run) or {}
    checkpoint = backend.best_checkpoint_path(selected_run)
    selected_is_only_weight = selected_run not in done_runs
    if selected_is_only_weight:
        st.warning(
            f"`{selected_run}` 的 config 与 best.pt 已在 runs/ 中，但 control.list_runs() 没有登记它"
            "（目前缺少 B 的 control.db）。可先用它做真实单图预测；"
            "这不代表已确认 DONE，也不能用于暂停/继续/停止或正式对比。"
        )
    st.html(
        '<div class="source-row">'
        f'<span class="state-chip {"amber" if selected_is_only_weight else "green"}">'
        f'{"仅权重 · 未登记" if selected_is_only_weight else "已完成"}</span>'
        f'<span class="soft-tag">{_esc(_model_name(config.get("model_id")))}</span>'
        f'<span class="file-chip">runs/{_esc(selected_run)}/best.pt</span>'
        f'<span class="soft-tag">候选 {len(eligible)} 个</span>'
        "</div>"
    )
    st.caption(_config_one_line(config) + "　·　只用 best.pt，不读取测试集。")

    left, right = st.columns([0.92, 1.08], gap="large")
    image: Image.Image | None = None
    image_bytes: bytes | None = None
    image_error: str | None = None
    uploaded = None

    with left:
        with st.container(border=True):
            _section_heading("INPUT", "上传并预览原图", "PNG / JPEG")
            uploaded = st.file_uploader(
                "选择血细胞图像",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=False,
                key="cell_image",
                help="只接受 PNG / JPEG。会校验格式、大小并解码；失败时不调用模型。",
            )
            if uploaded is None:
                st.html(
                    _empty_block(
                        "⌃",
                        "等待上传图像",
                        "建议先用验证集里的单细胞图。上传后这里会显示未经预处理的原始预览；"
                        "页面不会替你裁剪、旋转或改变颜色。",
                    )
                )
            else:
                raw = uploaded.getvalue()
                if len(raw) == 0:
                    image_error = "文件为空，请重新选择。"
                elif len(raw) > 15 * 1024 * 1024:
                    image_error = "文件超过 15 MB，请压缩后再上传（图像本身通常远小于此）。"
                else:
                    try:
                        image = Image.open(io.BytesIO(raw))
                        image.load()
                        if (image.format or "").upper() not in ("PNG", "JPEG"):
                            image_error = f"不支持的图像格式：{image.format or '未知'}。请上传 PNG 或 JPEG。"
                        else:
                            image = image.convert("RGB")
                            image_bytes = raw
                    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
                        image_error = f"无法解码为有效图像：{exc}。请重选 PNG / JPEG。"
                        image = None
                if image_error:
                    st.error(image_error)
                    st.caption("未调用 predict_one——坏图不进入模型。")
                elif image is not None:
                    st.image(image, caption="原图预览（仅解码为 RGB，未做预处理）", width=320)
                    st.caption(f"{uploaded.name}　·　{image.width} × {image.height} px　·　RGB")
                    st.markdown(
                        '<div class="source-row"><span class="file-chip">解码成功</span>'
                        '<span class="soft-tag">尚未预处理</span></div>',
                        unsafe_allow_html=True,
                    )
            st.caption(
                "本地没有图片？真实样图在 demo/real_samples/（A 提供，文件名前缀是真实类别）；"
                "模拟验证样图在 demo/samples/。把其中一张拖到上传框即可。"
            )

    with right:
        with st.container(border=True):
            _section_heading("RESULT", "预测与八类概率", "predict_one → 原值")
            if image is None or image_bytes is None:
                st.html(
                    _empty_block(
                        "↗",
                        "等待图像输入",
                        "上传并成功解码后，这里会显示中文类别、confidence、固定编号顺序的 p0–p7 "
                        "和人工复核提示。",
                    )
                )
            else:
                raw_digest = hashlib.sha256(image_bytes).hexdigest()
                cache_key = f"{selected_run}|{raw_digest}"
                cache = st.session_state.get("_prediction_cache")
                if not isinstance(cache, dict) or cache.get("key") != cache_key:
                    try:
                        checkpoint_path = checkpoint if checkpoint is not None else backend.best_checkpoint_path(selected_run)
                        if checkpoint_path is None:
                            raise FileNotFoundError("缺少 best.pt")
                        with st.spinner("正在调用 predict_one …"):
                            raw_result = backend.predict_one(image, checkpoint_path)
                        result = _validate_prediction_result(raw_result)
                        cache = {"key": cache_key, "result": result}
                        st.session_state["_prediction_cache"] = cache
                    except Exception as exc:
                        cache = None
                        st.error(f"预测失败：{exc}")
                        st.caption("不展示模拟概率；请检查权重、predict.py 返回结构与图像颜色通道。")
                if cache is not None:
                    result = cache["result"]
                    class_id = int(result["class_id"])
                    probs = list(result["probs"])
                    confidence = float(result["confidence"])
                    st.html(
                        '<div class="result-headline"><span class="verdict-label">最高概率类别</span>'
                        f'<span class="verdict-class">{_esc(CLASS_NAMES[class_id])}</span>'
                        f'<span class="verdict-id">class_id = {class_id}　·　confidence = {confidence:.4f}</span></div>'
                    )
                    st.altair_chart(_probability_chart(probs, class_id), width="stretch")
                    st.caption(
                        "图中类别按概率排序仅用于阅读；predict_one 返回的 probs 顺序始终是固定编号 "
                        "p0–p7（0 嗜碱性粒细胞 … 7 血小板）。"
                    )
                    if str(result.get("label", "")) != CLASS_NAMES[class_id]:
                        st.warning(
                            f"后端 label={result.get('label')!r} 与固定类别名 {CLASS_NAMES[class_id]!r} 不一致；"
                            "界面按 class_id 使用固定类别表显示，请核对 B 的标签表。"
                        )
                    st.metric("最高概率 confidence", f"{confidence:.2%}", help="比较阈值时使用未四舍五入的原值。")
                    triggers_review = confidence < float(threshold)
                    if triggers_review:
                        st.html(
                            '<div class="review-alert"><span class="mark">!</span><div>'
                            "<b>请人工复核。</b> "
                            f"原始 confidence {confidence:.6f} < 阈值 {float(threshold):.2f}（严格小于）。"
                            "该结果置信度不足，建议交给检验人员复核或重新摄片。"
                            "</div></div>"
                        )
                    else:
                        st.html(
                            '<div class="review-alert pass"><span class="mark">✓</span><div>'
                            "<b>未触发复核提示。</b> "
                            f"原始 confidence {confidence:.6f} ≥ 阈值 {float(threshold):.2f}（等于时不提示）。"
                            "阈值提示只是交互规则，不等于临床诊断。"
                            "</div></div>"
                        )
                    with st.expander("查看按编号顺序的原始概率 p0–p7", expanded=False):
                        raw_probs = pd.DataFrame(
                            {
                                "编号": list(range(CLASS_COUNT)),
                                "中文类别": list(CLASS_NAMES),
                                "概率": probs,
                            }
                        )
                        st.dataframe(
                            raw_probs,
                            hide_index=True,
                            width="stretch",
                            column_config={"概率": st.column_config.NumberColumn(format="%.8f")},
                        )
                        st.caption("这里不排序、不四舍五入存储；界面上的百分数是显示格式。")
                    st.caption(
                        "仅用于课程演示，不构成医疗诊断。预测由 B 的 predict_one 完成；"
                        "页面不另写预处理，也不改写模型的原始概率。"
                    )


# ---------------------------------------------------------------------------
# 03 实验对比
# ---------------------------------------------------------------------------
def _metric_value(metrics: dict[str, Any], key: str, percent: bool = False) -> str:
    value = metrics.get(key) if isinstance(metrics, dict) else None
    return format_percent(value) if percent else format_metric(value)


def _render_evaluation_leaderboard(evaluated: list[dict[str, Any]]) -> None:
    records: list[dict[str, Any]] = []
    for overview in evaluated:
        evaluation = overview["evaluation"]
        metrics = evaluation.get("metrics") if isinstance(evaluation, dict) else {}
        if not isinstance(metrics, dict):
            metrics = {}
        records.append(
            {
                "模型": _model_name(overview["config"].get("model_id")),
                "实验编号": overview["run_id"],
                "Accuracy": _metric_value(metrics, "accuracy", percent=True),
                "Macro-F1": _metric_value(metrics, "macro_f1", percent=True),
                "Weighted-F1": _metric_value(metrics, "weighted_f1", percent=True),
                "Macro-AUC": _metric_value(metrics, "macro_auc", percent=True),
                "来源": "模拟评估" if _eval_is_mock(evaluation) else "正式评估",
                "_model": str(overview["config"].get("model_id", "?")),
            }
        )
    records.sort(key=lambda r: (r["_model"], r["实验编号"]))
    for row in records:
        row.pop("_model", None)
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
    st.caption(
        "数值直接来自每组 runs/&lt;run_id&gt;/eval/metrics.json；缺失字段显示“待实测”。"
        "按实验编号展示，不用测试集结果重新选模型。"
    )


def _pair_confusions(predictions: Any) -> list[tuple[int, int, int]]:
    try:
        if not isinstance(predictions, pd.DataFrame) or predictions.empty:
            return []
        needed = {"y_true", "y_pred"}
        if not needed.issubset(predictions.columns):
            return []
        wrong = predictions[predictions["y_true"] != predictions["y_pred"]].copy()
        wrong["y_true"] = pd.to_numeric(wrong["y_true"], errors="coerce")
        wrong["y_pred"] = pd.to_numeric(wrong["y_pred"], errors="coerce")
        wrong = wrong.dropna(subset=["y_true", "y_pred"])
        grouped = wrong.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).head(3)
        out: list[tuple[int, int, int]] = []
        for (true_id, pred_id), count in grouped.items():
            out.append((int(true_id), int(pred_id), int(count)))
        return out
    except Exception:
        return []


def _render_n2_gallery(backend: Any, overview: dict[str, Any]) -> None:
    run_id = overview["run_id"]
    file_level_done = bool(overview.get("file_only") and overview.get("evaluation"))
    if (str(overview.get("state", "")).upper() != "DONE" and not file_level_done) or not overview.get("evaluation"):
        st.info("错分图库仅在最终评估完成后开放。")
        return
    try:
        predictions = backend.get_predictions(run_id)
    except Exception as exc:
        st.info(f"暂无预测明细：{exc}")
        return
    if not isinstance(predictions, pd.DataFrame) or predictions.empty:
        st.info("暂无 predictions.csv，因此错分图库暂不可用。")
        return
    if not {"index", "y_true", "y_pred"}.issubset(predictions.columns):
        st.warning("predictions.csv 缺少 index / y_true / y_pred 列，无法筛选错分结果。")
        return
    frame = predictions.copy()
    for column in ("index", "y_true", "y_pred"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["index", "y_true", "y_pred"]).copy()
    for column in ("index", "y_true", "y_pred"):
        frame[column] = frame[column].astype(int)
    wrong = frame[frame["y_true"] != frame["y_pred"]].copy()
    if wrong.empty:
        st.success("这组评估的 predictions.csv 中没有错分样本。")
        return
    st.caption(
        "筛选的是 A 的 predictions.csv；index 为官方测试集原始顺序（从 0 开始）。"
        "图像直接取 test 切分的原图，不翻转、不增强。"
    )
    # Offer all eight labels for both selectors.  This lets the user ask for
    # a pair with zero misclassified cases (for example true=单核细胞,
    # pred=血小板) and see an explicit empty result instead of the option
    # silently disappearing from the dropdown.
    true_available = list(range(CLASS_COUNT))
    pred_available = list(range(CLASS_COUNT))
    true_label = st.selectbox(
        "真实类 y_true",
        true_available,
        format_func=lambda i: f"{i} · {CLASS_NAMES[i] if 0 <= i < CLASS_COUNT else i}",
        key=f"n2_true_{run_id}",
    )
    subset = wrong[wrong["y_true"] == true_label]
    pred_label = st.selectbox(
        "预测类 y_pred",
        pred_available,
        format_func=lambda i: f"{i} · {CLASS_NAMES[i] if 0 <= i < CLASS_COUNT else i}",
        key=f"n2_pred_{run_id}_{true_label}",
    )
    cases = subset[subset["y_pred"] == pred_label].sort_values("index", kind="stable")
    st.markdown(
        f"**真实 {CLASS_NAMES[true_label]} → 预测 {CLASS_NAMES[pred_label]}**　"
        f"共 {len(cases)} 张；显示前 {min(12, len(cases))} 张（index 升序）。"
    )
    if cases.empty:
        st.info(
            f"没有符合条件的错分样本（0 张）：真实 {CLASS_NAMES[true_label]} → "
            f"预测 {CLASS_NAMES[pred_label]}。A 的 predictions.csv 中没有这个误分类组合。"
        )
        return
    prob_columns = [f"p{i}" for i in range(CLASS_COUNT)]
    show = cases.head(12)
    grid = st.columns(4)
    for position, (_, row) in enumerate(show.iterrows()):
        test_index = int(row["index"])
        with grid[position % 4]:
            with st.container(border=True):
                try:
                    image = backend.test_image(test_index)
                    st.image(image, caption=f"index {test_index}", width="stretch")
                except Exception as exc:
                    st.warning(f"index {test_index} 图像不可用：{exc}")
                pred_conf = _safe_float(row.get(f"p{pred_label}"))
                true_conf = _safe_float(row.get(f"p{true_label}"))
                conf_text = "p{}={}".format(pred_label, f"{pred_conf:.2%}" if pred_conf is not None else "待实测")
                st.caption(conf_text)
                prob_map: list[tuple[int, float]] = []
                for class_id in range(CLASS_COUNT):
                    value = _safe_float(row.get(f"p{class_id}"))
                    if value is not None:
                        prob_map.append((class_id, value))
                prob_map.sort(key=lambda pair: pair[1], reverse=True)
                prob_html = []
                for class_id, value in prob_map[:3]:
                    cls = " is-pred" if class_id == pred_label else ""
                    width = max(0.0, min(1.0, value)) * 100
                    prob_html.append(
                        f'<div class="mini-prob-row{cls}">'
                        f'<span class="mini-prob-label">{_esc(CLASS_NAMES[class_id])}</span>'
                        f'<span class="mini-prob-track"><span class="mini-prob-fill" style="display:block;width:{width:.1f}%"></span></span>'
                        f'<span class="mini-prob-num">{value:.2%}</span></div>'
                    )
                st.html('<div class="mini-probs">' + "".join(prob_html) + "</div>")
                st.caption(
                    f"真实类 p{true_label}="
                    + (f"{true_conf:.2%}" if true_conf is not None else "待实测")
                )
    st.caption("miniprob 显示每张图概率最高的三个类别；完整 p0–p7 保存在 predictions.csv。")
    if _eval_is_mock(overview.get("evaluation")):
        st.caption("模拟错分图库仅用于界面验收；真实报告请引用 A 的正式评估 predictions.csv 与原测试图。")
    else:
        st.caption("真实错分图库：index 直接指向官方 test 集原图，概率来自 A 的 predictions.csv，图像未翻转、未增强。")


def _render_eval_detail(backend: Any, overview: dict[str, Any]) -> None:
    run_id = overview["run_id"]
    evaluation = overview["evaluation"]
    metrics = evaluation.get("metrics") if isinstance(evaluation, dict) else {}
    if not isinstance(metrics, dict):
        metrics = {}
    config = overview["config"]
    evaluation_is_mock = _eval_is_mock(evaluation)
    source_label = "模拟评估" if evaluation_is_mock else "正式评估"
    try:
        prediction_count = len(backend.get_predictions(run_id))
    except Exception:
        prediction_count = None

    with st.container(border=True):
        st.html(
            '<div class="state-panel-head"><div>'
            '<div class="eyebrow" style="margin-bottom:.15rem;">SELECTED EVALUATION / 评估详情</div>'
            f'<div class="run-title">{_esc(run_id)}</div></div>'
            f'<div><span class="soft-tag">{_esc(_model_name(config.get("model_id")))}</span>　'
            f'<span class="state-chip {"amber" if evaluation_is_mock else "green"}">{source_label}</span></div>'
            "</div>"
            f'<div class="run-subtitle">{_esc(_config_one_line(config))}</div>'
        )
        if evaluation_is_mock:
            st.caption("模拟评估仅用于页面联调，不是真实训练成绩。正式报告请切换真实接口。")
        if overview.get("file_only"):
            st.caption(
                "文件级快照：以下数字来自已交付的 runs/<run_id>/eval/ 与 history.csv，"
                "不是 control.list_runs() 确认的 DONE（B 的 control.db 尚未登记）。"
            )
        if prediction_count is not None:
            st.caption(f"评估样本数：{prediction_count:,}　·　原始指标文件：runs/{run_id}/eval/metrics.json")

        tabs = st.tabs(["指标总览", "混淆矩阵 / ROC", "逐类指标", "N2 错分图库"])
        with tabs[0]:
            metric_cols = st.columns(4)
            metric_cols[0].metric("Accuracy · 准确率", _metric_value(metrics, "accuracy", True))
            metric_cols[1].metric("Macro-F1", _metric_value(metrics, "macro_f1", True))
            metric_cols[2].metric("Weighted-F1", _metric_value(metrics, "weighted_f1", True))
            metric_cols[3].metric("Macro-AUC", _metric_value(metrics, "macro_auc", True))
            best = overview.get("best")
            if best is not None:
                st.caption(
                    f"验证集选择依据（不读测试集）：最佳轮次 {int(best['epoch'])}　·　"
                    f"val_loss {float(best['val_loss']):.4f}　·　"
                    f"val_acc {format_percent(best.get('val_acc'))}　·　"
                    f"val_Macro-F1 {format_percent(best.get('val_macro_f1'))}"
                )
            try:
                predictions = backend.get_predictions(run_id)
            except Exception:
                predictions = None
            top_confusions = _pair_confusions(predictions)
            if top_confusions:
                parts = [
                    f"{CLASS_NAMES[true_id] if 0 <= true_id < CLASS_COUNT else true_id} → "
                    f"{CLASS_NAMES[pred_id] if 0 <= pred_id < CLASS_COUNT else pred_id}（{count} 张）"
                    for true_id, pred_id, count in top_confusions
                ]
                st.markdown("**最常见的三个错分方向（按错误张数）：** " + "；".join(parts))
            st.caption(
                "百分比显示仅为阅读格式；比较和复核判断使用未四舍五入的原值。"
                "AUC 口径：每类对其余七类做 One-vs-Rest，再取算术平均。"
            )

        with tabs[1]:
            confusion_path = evaluation.get("confusion_path") if isinstance(evaluation, dict) else None
            roc_path = evaluation.get("roc_path") if isinstance(evaluation, dict) else None
            c1, c2 = st.columns(2, gap="large")
            with c1:
                if confusion_path and Path(confusion_path).exists():
                    st.image(
                        str(confusion_path),
                        caption=f"混淆矩阵 · {source_label} · 行=真实类，列=预测类（计数 + 行百分比）",
                        width="stretch",
                    )
                else:
                    st.info("待实测：尚未生成 runs/<run_id>/eval/confusion.png。")
            with c2:
                if roc_path and Path(roc_path).exists():
                    st.image(
                        str(roc_path),
                        caption=f"ROC 曲线 · {source_label} · 每类对其余七类（One-vs-Rest）",
                        width="stretch",
                    )
                else:
                    st.info("待实测：尚未生成 runs/<run_id>/eval/roc.png。")
            st.caption("纵轴/横轴说明见图内；Macro-AUC 为八条 ROC 对应八个类别 AUC 的算术平均。")

        with tabs[2]:
            per_class = metrics.get("per_class") if isinstance(metrics, dict) else []
            if not isinstance(per_class, list):
                per_class = []
            by_id: dict[int, dict[str, Any]] = {}
            for position, item in enumerate(per_class):
                if not isinstance(item, dict):
                    continue
                class_id = _safe_int(item.get("class_id", position))
                if class_id is not None:
                    by_id[class_id] = item
            rows: list[dict[str, Any]] = []
            for class_id in range(CLASS_COUNT):
                item = by_id.get(class_id, {})
                rows.append(
                    {
                        "编号": class_id,
                        "中文类别": CLASS_NAMES[class_id],
                        "Precision": _metric_value(item, "precision", True),
                        "Recall": _metric_value(item, "recall", True),
                        "F1": _metric_value(item, "f1", True),
                        "Support": _safe_int(item.get("support")) if item else None,
                        "AUC": _metric_value(item, "auc", True) if item else "待实测",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "固定顺序按 class_id 0–7 展示。Support 为该类真实样本数；"
                "per_class 缺失时显示待实测，不拿模拟值补。"
            )

        with tabs[3]:
            _render_n2_gallery(backend, overview)


def _render_n3_budget(overviews: list[dict[str, Any]]) -> None:
    _section_heading(
        "N3 / BUDGET-AWARE SHORTLIST",
        "用时筛选：在预算内选一个可复现的模型",
        "N3 新需求",
    )
    complete: list[dict[str, Any]] = []
    for overview in overviews:
        frame = overview["history"]
        config = overview["config"]
        expected_epochs = _safe_int(config.get("epochs"))
        if (
            (str(overview.get("state", "")).upper() == "DONE" or bool(overview.get("file_only")))
            and not frame.empty
            and expected_epochs is not None
            and len(frame) >= expected_epochs
            and overview.get("total_seconds") is not None
        ):
            complete.append(overview)
    if not complete:
        st.html(
            _empty_block(
                "Σ",
                "暂无可筛选的完整训练记录",
                "N3 只在 state=DONE，或已交付的完整文件级记录（明确标注 control.db 未登记），"
                "且 history.csv 含完整轮次和 seconds 时开放。"
                "请先完成三次正式训练，再来比较用时与验证集表现。",
            )
        )
        return

    conditions = sorted({_condition_label(o) for o in complete})
    if st.session_state.get("n3_condition") not in conditions:
        st.session_state["n3_condition"] = conditions[0]
    if "n3_budget" not in st.session_state:
        totals = [float(o["total_seconds"]) for o in complete]
        median = float(np.median(totals))
        st.session_state["n3_budget"] = float(max(0.1, round(median * 1.08 + 0.1, 1)))

    c1, c2 = st.columns([1.0, 0.7], gap="large")
    with c1:
        condition = st.selectbox(
            "同机条件（config.json → device）",
            conditions,
            key="n3_condition",
            help="只比较相同 device 字符串的任务；避免把不同机器的用时混在一起排序。",
        )
    with c2:
        budget = st.number_input(
            "训练预算（秒）",
            min_value=0.1,
            max_value=86400.0,
            step=1.0,
            format="%.1f",
            key="n3_budget",
            help="预算≤多少秒才可选。默认值取完整任务用时中位数的约 1.08 倍，方便先看到两条候选。",
        )

    group = [o for o in overviews if _condition_label(o) == condition]
    eligible: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
    excluded: list[dict[str, Any]] = []
    for overview in group:
        state = str(overview.get("state", "")).upper()
        frame = overview["history"]
        config = overview["config"]
        expected_epochs = _safe_int(config.get("epochs"))
        total = overview.get("total_seconds")
        best = overview.get("best")
        is_complete = (
            (state == "DONE" or bool(overview.get("file_only")))
            and not frame.empty and expected_epochs is not None
            and len(frame) >= expected_epochs and total is not None and best is not None
        )
        val_f1 = _safe_float(best.get("val_macro_f1")) if best is not None else None
        if is_complete and val_f1 is not None and float(total) <= float(budget):
            eligible.append((overview, float(total), best))
        else:
            if not is_complete:
                state_text = "文件级记录不完整" if overview.get("file_only") else f"state={state}"
                reason = f"未完整完成（{state_text}，已记录 {len(frame)}/{expected_epochs or '?'} 轮）"
            elif total is None:
                reason = "history.csv 缺少 seconds"
            elif best is None:
                reason = "history.csv 缺少 val_loss"
            elif val_f1 is None:
                reason = "最佳权重缺少 val_macro_f1"
            else:
                reason = f"超过预算（需要 {float(total):.1f} 秒）"
            excluded.append(
                {
                    "实验编号": overview["run_id"],
                    "模型": _model_name(config.get("model_id")),
                    "累计用时(秒)": f"{float(total):.1f}" if total is not None else "待实测",
                    "未入选原因": reason,
                }
            )

    eligible.sort(key=lambda item: float(item[2].get("val_macro_f1", 0.0)), reverse=True)
    if eligible:
        rows = []
        for rank, (overview, total, best) in enumerate(eligible, start=1):
            rows.append(
                {
                    "排序": rank,
                    "模型": _model_name(overview["config"].get("model_id")),
                    "实验编号": overview["run_id"],
                    "累计用时(秒)": f"{total:.1f}",
                    "最佳轮次": int(best["epoch"]),
                    "验证 val_loss": f"{float(best['val_loss']):.4f}",
                    "验证 Macro-F1": format_percent(best.get("val_macro_f1")),
                }
            )
        st.success(f"预算 {float(budget):.1f} 秒内可选 {len(eligible)} 个模型。排序依据：最佳验证 Macro-F1 降序。")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.warning(
            f"预算 {float(budget):.1f} 秒内没有完整任务。"
            "可调高预算，或查看下方未入选原因；不要用测试集表现替代验证集选择。"
        )

    st.html(
        '<div class="budget-note"><b>口径：</b>'
        "① 只比较同一 device 条件且 state=DONE（或文件级快照，明确标注 control.db 未登记）、history.csv 有全部轮次的记录。"
        "② 用时 = history.csv 所有轮次 seconds 求和（训练轮次记录，不含评估与网页轮询）。"
        "③ 每组的“最佳”是 val_loss 严格最小值对应轮次；按该轮 val_macro_f1 降序。"
        "④ 测试集只做最终报告，不参与本筛选。"
        "</div>"
    )
    if any(o.get("file_only") for o in complete):
        st.caption(
            "当前 N3 用到 B 的 history.csv 文件级完整记录（30/30 轮且含 seconds）："
            "这是只读文件证据，不是 control.status 确认的 DONE；训练开始/暂停/继续/停止仍须等原始 control.db。"
        )
    st.caption("N3 为课程自选新增需求，不代表老师指定数量。")

    if excluded:
        with st.expander("查看同条件下的其余记录与未入选原因", expanded=False):
            st.dataframe(pd.DataFrame(excluded), hide_index=True, width="stretch")
            st.caption("其它设备条件不在本次筛选中；预算不足时可试试增加预算，但不要跨条件比较用时。")
    elif group:
        st.caption("同条件下的全部完整任务都在预算内。")
    with st.expander("查看全部任务的验证集概览（非最终测试成绩）", expanded=False):
        overview_rows = []
        for item in overviews:
            cfg = item["config"]
            row_best = item.get("best")
            overview_rows.append(
                {
                    "实验编号": item["run_id"],
                    "模型": _model_name(cfg.get("model_id")),
                    "状态": (
                        "文件级快照（control 未登记）"
                        if item.get("file_only")
                        else STATE_LABELS.get(item.get("state", ""), item.get("state", "—"))
                    ),
                    "已记录轮次": len(item["history"]),
                    "最佳轮次": int(row_best["epoch"]) if row_best is not None else "待实测",
                    "验证 val_loss": f"{float(row_best['val_loss']):.4f}" if row_best is not None else "待实测",
                    "验证 Accuracy": format_percent(row_best.get("val_acc")) if row_best is not None else "待实测",
                    "验证 Macro-F1": format_percent(row_best.get("val_macro_f1")) if row_best is not None else "待实测",
                    "累计用时(秒)": f"{item['total_seconds']:.1f}" if item["total_seconds"] is not None else "待实测",
                    "来源": "模拟" if str(cfg.get("is_mock", "")).lower() == "true" or backend_mode_is_mock(item) else "真实",
                }
            )
        st.dataframe(pd.DataFrame(overview_rows) if overview_rows else pd.DataFrame(), hide_index=True, width="stretch")
        st.caption("最佳轮次取自各组 history.csv 的 val_loss 最小值。验证集表现用于选模，不是最终测试成绩。")


def backend_mode_is_mock(item: dict[str, Any]) -> bool:
    """Demo tasks can carry an explicit source marker; normal mock tasks have is_mock."""
    # 这个 helper 在 _render_n3_budget 中用于回退判断；不泄露到契约。
    config = item.get("config") or {}
    return bool(config.get("is_mock")) or str(config.get("preprocess_version", "")).endswith("-sim")


def _render_compare(backend: Any, current_run: str | None = None) -> None:
    _page_header(
        "03 / EVALUATE　·　实验对比",
        "三组模型，一张共享的评估桌面",
        "这里只读取 A 的 <code>runs/&lt;run_id&gt;/eval/</code> 与各组 history.csv："
        "先看统一测试集指标，再展开混淆矩阵、ROC、逐类 P/R/F1 与错分图库。"
        "没有的指标一律显示“待实测”，不用模拟数字补齐。",
    )
    try:
        runs = backend.list_runs()
    except Exception as exc:
        st.error(f"读取任务列表失败：{exc}")
        runs = []
    missing_control = _unregistered_checkpoint_runs(backend, runs)
    # The evaluation and history files are valid read-only evidence even
    # when the original control.db is missing.  Add those runs only when an
    # evaluation file is actually present, and mark them as file-level
    # snapshots (not control-confirmed DONE tasks).
    snapshot_runs: list[str] = []
    for run_id in missing_control:
        try:
            has_eval = isinstance(backend.load_evaluation(run_id), dict)
        except Exception:
            has_eval = False
        if has_eval:
            snapshot_runs.append(run_id)
    display_runs = list(dict.fromkeys([*runs, *snapshot_runs]))
    if not display_runs:
        if missing_control:
            detail = (
                "已发现正式权重 "
                + "、".join(f"runs/{run_id}/best.pt" for run_id in missing_control)
                + "，但没有收到 B 的 control.db 和 A 的 eval/ 结果。"
                "目前只能先做真实单图预测，不能把这三组正式结果冒充为已载入。"
            )
        else:
            detail = (
                "请先到“训练控制”完成至少一次训练，A 的评估脚本生成 eval/ 后，此页会显示指标、"
                "混淆矩阵、ROC 和错分图库。"
            )
        st.html(
            _empty_block(
                "◌",
                "还没有可比较的实验",
                detail,
            )
        )
        return

    overviews = _overviews_for(backend, display_runs)
    file_only_set = set(snapshot_runs)
    for item in overviews:
        if item["run_id"] in file_only_set:
            item["file_only"] = True
            # status() fails because control.db has no row.  That is expected
            # for this read-only snapshot and should not look like a broken run.
            item["state"] = "FILE_ONLY"
            item["status_error"] = None
            item["status"] = {}
    evaluated = [item for item in overviews if item.get("evaluation")]
    st.caption(
        f"当前可见任务 {len(overviews)} 个（控制库 {len(runs)} 个＋文件级快照 {len(snapshot_runs)} 个），"
        f"其中已有评估结果 {len(evaluated)} 个。"
    )
    _section_heading("A / EVALUATION FILES", "统一测试集对比", "每组 eval/ · 只读")
    if evaluated:
        file_only_evaluated = sum(1 for x in evaluated if x.get("file_only"))
        st.html(
            '<div class="source-row">'
            f'<span class="state-chip green">已评估 {len(evaluated)} 组</span>'
            f'<span class="soft-tag amber">模拟评估 {sum(1 for x in evaluated if _eval_is_mock(x["evaluation"]))} 组</span>'
            f'<span class="soft-tag">正式评估 {sum(1 for x in evaluated if not _eval_is_mock(x["evaluation"]))} 组</span>'
            + (
                f'<span class="soft-tag amber">文件级快照 {file_only_evaluated} 组 · control.db 未登记</span>'
                if file_only_evaluated else ""
            )
            + "</div>"
        )
        if file_only_evaluated:
            st.warning(
                f"B 的 control.db 尚未交付：当前 {file_only_evaluated} 组正式评估来自已交付的 "
                "eval/ 与 history.csv 文件，属于文件级快照，不表示 control.list_runs() 已确认 DONE。"
                "单图识别、N2 错分图库和 N3 文件级预算筛选可验收；真实训练/暂停/继续/停止仍保持锁定。"
            )
        _render_evaluation_leaderboard(evaluated)

        options = [item["run_id"] for item in evaluated]
        # 侧栏选中的已评估实验应成为详情默认项。只在外来 current_run
        # 发生变化时同步，避免覆盖用户刚在下方下拉框做的选择。
        seen_preference = st.session_state.get("_compare_preference_seen")
        if current_run in options and current_run != seen_preference:
            st.session_state["compare_run"] = current_run
        st.session_state["_compare_preference_seen"] = current_run
        if st.session_state.get("compare_run") not in options:
            st.session_state["compare_run"] = options[0]
        selected_run = st.selectbox(
            "展开一组实验的完整评估",
            options,
            format_func=lambda rid: (
                f"{rid} · {_model_name((next((x['config'] for x in evaluated if x['run_id'] == rid), {}) or {}).get('model_id'))}"
                + (" · 文件级快照（未登记 control）" if rid in file_only_set else "")
            ),
            key="compare_run",
        )
        selected = next((x for x in evaluated if x["run_id"] == selected_run), evaluated[0])
        _render_eval_detail(backend, selected)
    else:
        st.html(
            _empty_block(
                "∅",
                "还没有 eval/ 结果",
                "训练任务已有，但 A 的评估文件尚未生成。页面会保留空位，不显示模拟指标。"
                "若任务还在训练，请先回到“训练控制”查看状态。",
            )
        )
        if st.button("去训练控制查看任务", key="go_train_from_empty"):
            _goto_page("训练控制")

    st.html('<div class="top-rule"></div>')
    _render_n3_budget(overviews)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    # v0.4.2: the running process may still have the earlier ui.theme module
    # cached (where the whole stToolbar was hidden). This higher-specificity
    # rule restores the toolbar's Expand-sidebar button immediately; a fresh
    # process gets the same rule from ui/theme.py itself.
    st.markdown(
        "<style>"
        '[data-testid="stHeader"] [data-testid="stToolbar"] { display: flex !important; }'
        '[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], '
        '[data-testid="stMainMenu"] { display: none !important; }'
        "</style>",
        unsafe_allow_html=True,
    )
    try:
        backend = get_backend()
    except Exception as exc:
        _page_header("RUNTIME", "后端初始化失败", "页面没有可用的后端适配器。")
        st.error(str(exc))
        st.stop()

    runs_error: str | None = None
    try:
        raw_runs = backend.list_runs()
        runs = [str(item) for item in raw_runs] if isinstance(raw_runs, (list, tuple)) else []
    except Exception as exc:
        runs = []
        runs_error = str(exc)

    _prepare_query_state(runs)
    _show_flash()
    _render_sidebar(backend, runs, runs_error)
    _render_mode_banner(backend)
    page = st.session_state.get("nav_radio", PAGE_CHOICES[0])
    current_run = _selected_run_from_state()

    if isinstance(backend, RealBackend) and backend.connection_error:
        _render_setup_required(backend)
        return

    if page == "训练控制":
        _render_training(backend, current_run, runs)
    elif page == "单图识别":
        _render_prediction(backend, current_run, runs)
    else:
        _render_compare(backend, current_run)


if __name__ == "__main__":
    main()
