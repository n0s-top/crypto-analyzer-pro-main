from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Any, Union
import re

def ensure_decimal(value: Any) -> Decimal:
    """Đảm bảo giá trị luôn là Decimal"""
    if isinstance(value, Decimal):
        return value
    elif isinstance(value, (int, float, str)):
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError):
            return Decimal("0")
    else:
        return Decimal("0")

def calculate_pool_age(created_at: str) -> float:
    """Tính tuổi pool theo giờ với xử lý lỗi tốt hơn."""
    from datetime import datetime, timezone
    try:
        created_dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        return (now - created_dt).total_seconds() / 3600
    except ValueError:
        return 0.0

def validate_token_address(token_address: str) -> bool:
    """Validate token address format"""
    return bool(re.match(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$", token_address))

def format_price(price: Decimal, decimals: int = 8) -> str:
    """Format price với số decimals chỉ định"""
    return f"{price:.{decimals}f}"

def safe_divide(numerator: Decimal, denominator: Decimal) -> Decimal:
    """Phép chia an toàn, tránh division by zero"""
    if denominator == Decimal("0"):
        return Decimal("0")
    return numerator / denominator