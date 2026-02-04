"""数据滞后（D-n）过滤工具。"""
from __future__ import annotations

from typing import Optional

import pandas as pd
from loguru import logger


def apply_latency_cutoff(
    df: pd.DataFrame,
    time_col: str,
    latency_days: Optional[float],
    desc: str = "数据",
) -> pd.DataFrame:
    """
    根据“当天只能拿到 D-latency_days”逻辑，过滤超出可用窗口的数据。

    Args:
        df: 输入数据。
        time_col: 时间列名称，需可被解析为 datetime。
        latency_days: 滞后天数，<=0 或 None 表示不做处理。
        desc: 日志中用于描述数据来源的前缀。
    """
    if df is None or df.empty:
        return df

    if latency_days is None:
        return df

    try:
        latency_value = float(latency_days)
    except (TypeError, ValueError):
        logger.warning(f"{desc}滞后过滤失败：latency_days={latency_days} 无法转换为数字")
        return df

    if latency_value <= 0:
        return df

    if time_col not in df.columns:
        logger.warning(f"{desc}滞后过滤失败：缺少时间列 {time_col}")
        return df

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    max_time = df[time_col].max()
    cutoff_time = max_time - pd.Timedelta(days=latency_value)

    filtered_df = df[df[time_col] <= cutoff_time]
    removed = len(df) - len(filtered_df)

    logger.info(
        f"{desc}按 D-{int(latency_value)} 滞后过滤：最新可用数据截至 {cutoff_time}, "
        f"剔除 {removed} 条，剩余 {len(filtered_df)} 条"
    )

    if filtered_df.empty:
        logger.warning(f"{desc}滞后过滤后无可用数据，请检查配置或原始数据时间范围")

    return filtered_df

