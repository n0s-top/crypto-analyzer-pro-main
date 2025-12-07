"""
Utility functions for Crypto Analyzer Pro
"""
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional


def format_crypto_value(value: float, is_price: bool = False) -> str:
    """Định dạng giá trị crypto theo chuẩn USD"""
    try:
        if is_price:
            if value >= 1:
                return f"${value:,.2f}"
            elif value >= 0.01:
                return f"${value:,.4f}"
            else:
                return f"${value:,.8f}"
        else:
            # Với vốn hóa, volume... hiển thị đầy đủ với dấu phẩy
            if value >= 1_000_000:
                return f"${value:,.0f}"
            elif value >= 1_000:
                return f"${value:,.2f}"
            else:
                return f"${value:,.4f}"
    except Exception:
        return "$0.00"


def calculate_pool_age(pool_created_at: str) -> str:
    """
    Calculate and format pool age from creation timestamp.

    Args:
        pool_created_at: ISO format datetime string

    Returns:
        Human-readable age string or "N/A" if invalid
    """
    if not pool_created_at or pool_created_at.strip() == "":
        return "N/A"

    try:
        # Parse the timestamp
        if pool_created_at.endswith('Z'):
            created_dt = datetime.fromisoformat(pool_created_at[:-1] + "+00:00")
        elif pool_created_at.endswith('+00:00'):
            created_dt = datetime.fromisoformat(pool_created_at)
        elif 'T' in pool_created_at:
            if '+' in pool_created_at or '-' in pool_created_at[-6:]:
                created_dt = datetime.fromisoformat(pool_created_at)
            else:
                created_dt = datetime.fromisoformat(pool_created_at + "+00:00")
        else:
            # Try as Unix timestamp
            try:
                timestamp = float(pool_created_at)
                created_dt = datetime.utcfromtimestamp(timestamp / 1000)
            except (ValueError, TypeError):
                return "N/A"

        # Calculate age
        now = datetime.now(timezone.utc)
        age_hours = (now - created_dt).total_seconds() / 3600

        # Format age
        if age_hours < 1:
            return f"{age_hours*60:.0f} phút"
        elif age_hours < 24:
            return f"{age_hours:.1f} giờ"
        else:
            days = age_hours / 24
            if days < 7:
                return f"{days:.1f} ngày"
            elif days < 30:
                return f"{days/7:.1f} tuần"
            elif days < 365:
                return f"{days/30:.1f} tháng"
            else:
                return f"{days/365:.1f} năm"

    except Exception:
        return "N/A"


def calculate_z_score(data: list, mean: float, std: float) -> float:
    """Tính z-score cho anomaly detection"""
    if std == 0:
        return 0.0
    return float((data[-1] - mean) / std) if len(data) > 0 else 0.0


def normalize_timeframe(timeframe: str) -> str:
    """Normalize timeframe to standard format"""
    timeframe = timeframe.lower().strip()

    # Map descriptive terms to specific timeframes
    timeframe_mapping = {
        "short-term": "15m",
        "short term": "15m",
        "scalp": "5m",
        "scalping": "5m",
        "day trade": "15m",
        "day trading": "15m",
        "mid-term": "1h",
        "mid term": "1h",
        "swing": "4h",
        "swing trade": "4h",
        "long-term": "1d",
        "long term": "1d",
        "position": "1d",
        "hodl": "1w",
    }

    if timeframe in timeframe_mapping:
        return timeframe_mapping[timeframe]

    # Validate specific timeframes
    valid_timeframes = ["5m", "15m", "30m", "1h", "4h", "1d", "1w"]
    if timeframe in valid_timeframes:
        return timeframe

    # Default fallback
    return "15m"


def extract_timeframe_from_text(text: str) -> Optional[str]:
    """Extract timeframe from raw AI response text"""
    import re

    # Look for timeframe patterns
    patterns = [
        r"timeframe\s*[:=]\s*['\"]?(\w+)['\"]?",
        r"(\d+[mhdw])",
        r"(short.term|mid.term|long.term)",
        r"(scalp|swing|position)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return normalize_timeframe(matches[0])

    return None


def parse_timestamp(timestamp_value) -> str:
    """
    Parse various timestamp formats into ISO format string.

    Args:
        timestamp_value: Can be string, int, or float timestamp

    Returns:
        ISO format datetime string or empty string if invalid
    """
    try:
        if isinstance(timestamp_value, (int, float)):
            # Try as seconds first, then milliseconds
            for divisor in [1, 1000]:
                try:
                    dt = datetime.utcfromtimestamp(timestamp_value / divisor)
                    if dt.year >= 2020:  # Reasonable recent date
                        return dt.isoformat() + "Z"
                except (ValueError, OSError):
                    continue

        elif isinstance(timestamp_value, str):
            # Handle string timestamps
            if timestamp_value.endswith('Z'):
                dt = datetime.fromisoformat(timestamp_value[:-1] + "+00:00")
            elif timestamp_value.endswith('+00:00'):
                dt = datetime.fromisoformat(timestamp_value)
            elif 'T' in timestamp_value:
                if '+' in timestamp_value or '-' in timestamp_value[-6:]:
                    dt = datetime.fromisoformat(timestamp_value)
                else:
                    dt = datetime.fromisoformat(timestamp_value + "+00:00")
            else:
                # Try as Unix timestamp string
                try:
                    ts = float(timestamp_value)
                    dt = datetime.utcfromtimestamp(ts)
                    if dt.year < 2020:
                        dt = datetime.utcfromtimestamp(ts / 1000)
                except (ValueError, TypeError):
                    return ""

            if dt.year >= 2020:
                iso_str = dt.isoformat()
                return iso_str if iso_str.endswith(('Z', '+00:00', '-00:00')) else iso_str + "Z"

    except (ValueError, TypeError):
        pass

    return ""


def get_creation_date_from_ohlcv(ohlcv_data: dict) -> str:
    """
    Extract creation date from OHLCV data as final fallback.

    Args:
        ohlcv_data: OHLCV data dictionary

    Returns:
        ISO format datetime string or empty string if not available
    """
    if not ohlcv_data or "data" not in ohlcv_data:
        return ""

    ohlcv_list = ohlcv_data["data"]["attributes"].get("ohlcv_list", [])
    if not ohlcv_list or len(ohlcv_list) == 0 or len(ohlcv_list[0]) == 0:
        return ""

    # Get first timestamp from OHLCV data
    first_timestamp = ohlcv_list[0][0]

    # Try both seconds and milliseconds
    for divisor in [1, 1000]:
        try:
            dt = datetime.utcfromtimestamp(first_timestamp / divisor)
            if dt.year >= 2020:  # Reasonable recent date
                return dt.isoformat() + "Z"
        except (ValueError, OSError, TypeError):
            continue

    return ""


class SuppressStderr:
    """Context manager to suppress stderr output."""

    def __enter__(self):
        self.old_stderr = os.dup(2)
        self.devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.devnull, 2)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        os.dup2(self.old_stderr, 2)
        os.close(self.old_stderr)
        os.close(self.devnull)