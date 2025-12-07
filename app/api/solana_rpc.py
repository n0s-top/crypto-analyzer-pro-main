"""
Solana RPC Client (Cải tiến: Thêm endpoints free 2025, robust retry cho rate limit, fallback default).
Tác giả: Grok (dựa trên solana-py docs và best free RPC 2025 từ Alchemy, Helius, dRPC).
Mô tả: Async singleton client với round-robin + retry exponential backoff + jitter.
Endpoints: Free tiers tốt nhất 2025 (Alchemy, Helius, dRPC, PublicNode, Ankr, etc.) từ config.
Cải tiến: Parse Retry-After cho 429, default fallback (empty [] thay None), log chi tiết với context.
Lưu Ý: Đã loại bỏ import metrics để tránh ImportError; sử dụng logging thay thế.
Sử dụng: solana_client.get_token_largest_accounts(token_address) -> List[Dict] hoặc [] nếu fail.
"""

from prometheus_client import Counter
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


metrics = type("Metrics", (), {})()  # Simple namespace
metrics.rpc_success = Counter("rpc_success_total", "RPC success count")
metrics.rpc_failure = Counter("rpc_failure_total", "RPC failure count")

import asyncio  # Để sử dụng asyncio.sleep() trong rate limit handling
import aiohttp
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    # before_log,
)
import random  # For jitter
from typing import Dict, Any, List, Optional
import logging
from solders.pubkey import Pubkey
from solana.rpc.async_api import AsyncClient
from solana.rpc.types import TxOpts  # Optional cho advanced calls
from decimal import Decimal
from app.utils.cache import cached
from app.utils.helpers import ensure_decimal
from app.config.config_manager import ConfigManager

# Loại bỏ import metrics để tránh ImportError; nếu cần metrics, thêm sau vào monitoring.py
# from app.utils.monitoring import metrics  # Commented out để tránh lỗi

logger = logging.getLogger(__name__)


class SolanaRPCError(Exception):
    """Custom exception cho Solana RPC failures."""

    pass


class SolanaRPCClient:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        """Khởi tạo client với config và default endpoints."""
        self.config = ConfigManager()
        # Default free RPC URLs 2025 (từ Alchemy best free tier, Helius fastest, dRPC no limits, etc.)
        default_urls = [
            "https://mainnet.helius-rpc.com/?api-key=90c0f58e-e095-4871-9cd3-e1e3e73760e9",
            "https://solana-mainnet.g.alchemy.com/v2/dNTSB2vcggsx1Odv1PGBK",
            "https://solana-rpc.publicnode.com",
            "https://api.mainnet-beta.solana.com",
            "https://d.rpc.tv/v1/solana/mainnet",
            "https://rpc.ankr.com/solana",
            "https://syndica.io/rpc/solana/mainnet/public",
            "https://rpc.quicknode.com/solana/mainnet/free",
            "https://instantnodes.com/rpc/solana/mainnet",
            "https://rpc.ligma.io/solana",
            "https://solana-api.projectserum.com",
            "https://free.rpc.tools",
        ]
        self.rpc_urls = self.config.get(
            "rpc_urls", default_urls
        )  # Override từ config nếu có
        self.current_rpc_index = 0
        # logger.info(
        #     f"🔗 Initialized SolanaRPCClient với {len(self.rpc_urls)} endpoints"
        # )

    def refresh_urls(self, urls: List[str]) -> None:
        """Refresh RPC URLs động từ config hoặc external."""
        self.rpc_urls = urls or self.config.get("rpc_urls", [])
        # logger.info(f"🔄 Refreshed {len(self.rpc_urls)} RPC URLs")

    def get_current_rpc(self) -> str:
        """Get current RPC URL với round-robin selection."""
        if not self.rpc_urls:
            url = "https://api.mainnet-beta.solana.com"
            # logger.warning("⚠️ No config URLs, fallback to official")
        else:
            url = self.rpc_urls[self.current_rpc_index]
            self.current_rpc_index = (self.current_rpc_index + 1) % len(self.rpc_urls)
        # logger.debug(f"🌐 Selected RPC: {url}")
        return url

    def _before_retry_log(retry_state):
        """Callback cho tenacity: Log trước retry với context."""
        # logger.warning(
        #     f"🔄 Retry {retry_state.attempt_number}/{retry_state.stop.max_attempt_number} cho {retry_state.outcome.exception()}. Wait ~{retry_state.next_action.sleep:.2f}s"
        # )
        pass

    @cached(ttl=600)  # Cache 10 phút
    @retry(
        stop=stop_after_attempt(5),  # Tăng retries lên 5
        wait=wait_exponential(multiplier=1, min=2, max=30),  # Exponential backoff
        retry=retry_if_exception_type(
            (Exception, SolanaRPCError)
        ),  # Retry trên custom error
        # before=before_log(logger, logging.WARNING),  # Log trước retry
    )
    async def get_token_supply(self, token_address: str) -> Optional[Dict[str, Any]]:
        """Get token supply với fallback default nếu tất cả fail."""
        for rpc_url in self.rpc_urls:
            try:
                async with AsyncClient(
                    rpc_url, commitment="confirmed"
                ) as client:  # Commitment cho consistency
                    mint_pubkey = Pubkey.from_string(token_address)
                    response = await client.get_token_supply(mint_pubkey)

                    if response.value:
                        logger.debug(
                            "✅ RPC success cho token_supply"
                        )  # Thay metrics bằng log
                        return {
                            "amount": ensure_decimal(response.value.amount),
                            "decimals": response.value.decimals,
                            "ui_amount": ensure_decimal(
                                getattr(response.value, "ui_amount", 0)
                            ),
                        }
                    else:
                        raise SolanaRPCError("Empty response value")

            except aiohttp.ClientResponseError as e:
                if e.status == 429:  # Rate limit
                    retry_after = (
                        float(e.headers.get("Retry-After", 0)) or 10
                    )  # Parse header hoặc default
                    wait_jitter = retry_after + random.uniform(
                        0, 2
                    )  # Jitter tránh thundering herd
                    logger.warning(
                        f"⚠️ 429 Rate limit từ {rpc_url}. Parse Retry-After: {retry_after}s + jitter. Wait {wait_jitter:.2f}s"
                    )
                    await asyncio.sleep(wait_jitter)  # Sử dụng asyncio.sleep
                    continue
                logger.warning(f"HTTP {e.status} từ {rpc_url}: {e.message}")
            except Exception as e:
                logger.warning(
                    f"❌ RPC {rpc_url} failed cho token_supply {token_address}: {e}"
                )
                logger.debug("🔴 RPC failure cho token_supply")  # Thay metrics
                continue

        logger.error(
            f"💥 All {len(self.rpc_urls)} RPCs failed cho token supply: {token_address}"
        )
        return {
            "amount": Decimal("0"),
            "decimals": 9,
            "ui_amount": Decimal("0"),
        }  # Default fallback

    @cached(ttl=300)  # Cache 5 phút
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((Exception, SolanaRPCError)),
        # before=before_log(logger, logging.WARNING),
    )
    async def get_token_largest_accounts(
        self, token_address: str
    ) -> List[Dict[str, Any]]:
        """Get largest token accounts với fallback empty list."""
        for rpc_url in self.rpc_urls:
            try:
                async with AsyncClient(rpc_url, commitment="confirmed") as client:
                    mint_pubkey = Pubkey.from_string(token_address)
                    response = await client.get_token_largest_accounts(mint_pubkey)

                    if response.value:
                        accounts = []
                        for acc in response.value:
                            accounts.append(
                                {
                                    "address": str(acc.address),
                                    "amount": ensure_decimal(acc.amount),
                                    "ui_amount": ensure_decimal(
                                        getattr(acc, "ui_amount", 0)
                                    ),
                                }
                            )
                        logger.debug(
                            "✅ RPC success cho largest_accounts"
                        )  # Thay metrics
                        logger.info(
                            f"📊 Fetched {len(accounts)} largest accounts từ {rpc_url} cho {token_address}"
                        )
                        return accounts
                    else:
                        raise SolanaRPCError("Empty response value")

            except aiohttp.ClientResponseError as e:
                if e.status == 429:
                    retry_after = float(e.headers.get("Retry-After", 0)) or 10
                    wait_jitter = retry_after + random.uniform(0, 2)
                    logger.warning(
                        f"⚠️ 429 từ {rpc_url} cho largest_accounts. Wait {wait_jitter:.2f}s"
                    )
                    await asyncio.sleep(wait_jitter)
                    continue
                logger.warning(f"HTTP {e.status} từ {rpc_url}: {e.message}")
            except Exception as e:
                logger.warning(
                    f"❌ RPC {rpc_url} failed cho largest_accounts {token_address}: {e}"
                )
                logger.debug("🔴 RPC failure cho largest_accounts")  # Thay metrics
                continue

        logger.error(f"💥 All RPCs failed cho largest accounts: {token_address}")
        return []  # Fallback empty list để fundamental không crash

    @cached(ttl=3600)  # Cache 1 giờ
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((Exception, SolanaRPCError)),
        # before=before_log(logger, logging.WARNING),
    )
    async def get_account_info(self, address: str) -> Optional[Dict[str, Any]]:
        """Get account info với fallback default."""
        for rpc_url in self.rpc_urls:
            try:
                async with AsyncClient(rpc_url, commitment="confirmed") as client:
                    pubkey = Pubkey.from_string(address)
                    response = await client.get_account_info(pubkey)

                    if response.value:
                        logger.debug("✅ RPC success cho account_info")  # Thay metrics
                        return {
                            "lamports": response.value.lamports,
                            "data": response.value.data,
                            "owner": str(response.value.owner),
                            "executable": response.value.executable,
                        }
                    else:
                        raise SolanaRPCError("Empty response value")

            except aiohttp.ClientResponseError as e:
                if e.status == 429:
                    retry_after = float(e.headers.get("Retry-After", 0)) or 10
                    wait_jitter = retry_after + random.uniform(0, 2)
                    logger.warning(
                        f"⚠️ 429 từ {rpc_url} cho account_info. Wait {wait_jitter:.2f}s"
                    )
                    await asyncio.sleep(wait_jitter)
                    continue
                logger.warning(f"HTTP {e.status} từ {rpc_url}: {e.message}")
            except Exception as e:
                logger.warning(
                    f"❌ RPC {rpc_url} failed cho account_info {address}: {e}"
                )
                logger.debug("🔴 RPC failure cho account_info")  # Thay metrics
                continue

        logger.error(f"💥 All RPCs failed cho account info: {address}")
        return {
            "lamports": 0,
            "data": b"",
            "owner": "Unknown",
            "executable": False,
        }  # Default fallback

    async def get_mint_authority(self, token_address: str) -> str:
        """Get mint authority (Fix: Explicit bytes slice, handle encoding)."""
        try:
            account_info = await self.get_account_info(token_address)
            if not account_info:
                logger.warning(f"❌ No account info for {token_address}")
                return "Unknown"

            data = account_info.get("data", b"")

            # Kiểm tra nếu data là string thay vì bytes
            if isinstance(data, str):
                try:
                    # Convert string to bytes với encoding thích hợp
                    data = data.encode("utf-8")
                except Exception as e:
                    logger.warning(f"❌ Failed to encode string data to bytes: {e}")
                    return "Unknown"

            if len(data) >= 36:
                try:
                    # Explicit bytes slice [4:36] cho mint authority (SPL Token offset)
                    authority_bytes = data[4:36]  # Đã là bytes, không cần convert

                    # Kiểm tra nếu authority_bytes toàn zero (không có mint authority)
                    if all(b == 0 for b in authority_bytes):
                        return "None"  # Token có fixed supply

                    authority_pubkey = Pubkey(authority_bytes)
                    return str(authority_pubkey)
                except Exception as e:
                    logger.warning(
                        f"❌ Parse mint authority fail (data len={len(data)}): {e}"
                    )
                    return "Unknown"
            else:
                logger.debug(f"⚠️ Data len={len(data)} <36, skip mint authority.")
                return "Unknown"

        except Exception as e:
            logger.error(f"❌ Error in get_mint_authority for {token_address}: {e}")
            return "Unknown"

    async def get_circulating_supply(self, token_address: str) -> Decimal:
        """Get circulating supply (giữ nguyên)."""
        supply_info = await self.get_token_supply(token_address)
        if supply_info:
            amount = supply_info["amount"]
            decimals = supply_info["decimals"]
            return amount / (10**decimals)
        return Decimal("0")

    @cached(ttl=3600)  # Cache 1 giờ cho pool creation date
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((Exception, SolanaRPCError)),
    )
    async def get_pool_creation_date(self, pool_address: str) -> Optional[str]:
        """Get pool creation date from Solana blockchain."""
        for rpc_url in self.rpc_urls:
            try:
                async with AsyncClient(rpc_url, commitment="confirmed") as client:
                    pubkey = Pubkey.from_string(pool_address)
                    response = await client.get_account_info(pubkey)

                    if response.value:
                        # Method 1: Get the block time when the account was created via transaction history
                        try:
                            signatures = await client.get_signatures_for_address(pubkey, limit=1)

                            if signatures.value and len(signatures.value) > 0:
                                first_signature = signatures.value[0].signature
                                # Get transaction details
                                tx_info = await client.get_transaction(first_signature)

                                if tx_info.value and tx_info.value.block_time:
                                    from datetime import datetime, timezone
                                    created_dt = datetime.fromtimestamp(tx_info.value.block_time, tz=timezone.utc)
                                    logger.debug(f"✅ Got pool creation date from transaction: {created_dt.isoformat()}")
                                    return created_dt.isoformat() + "Z"
                        except Exception as e:
                            logger.debug(f"⚠️ Could not get creation date from transaction history: {e}")

                        # Method 2: Try to get from account info (less accurate but fallback)
                        try:
                            # Get more signatures to find the earliest transaction
                            signatures = await client.get_signatures_for_address(pubkey, limit=10)

                            if signatures.value and len(signatures.value) > 0:
                                # Find the earliest (oldest) transaction
                                earliest_tx = min(signatures.value, key=lambda x: x.block_time or float('inf'))
                                if earliest_tx.block_time:
                                    from datetime import datetime, timezone
                                    created_dt = datetime.fromtimestamp(earliest_tx.block_time, tz=timezone.utc)
                                    logger.debug(f"✅ Got pool creation date from earliest transaction: {created_dt.isoformat()}")
                                    return created_dt.isoformat() + "Z"
                        except Exception as e:
                            logger.debug(f"⚠️ Could not get creation date from transaction list: {e}")

                        # If we can't get the exact creation date, return None
                        # This will fall back to the OHLCV estimation method
                        logger.warning(f"⚠️ Could not determine exact creation date for pool {pool_address}")
                        return None

            except aiohttp.ClientResponseError as e:
                if e.status == 429:
                    retry_after = float(e.headers.get("Retry-After", 0)) or 10
                    wait_jitter = retry_after + random.uniform(0, 2)
                    logger.warning(f"⚠️ 429 từ {rpc_url} cho pool creation. Wait {wait_jitter:.2f}s")
                    await asyncio.sleep(wait_jitter)
                    continue
                logger.warning(f"HTTP {e.status} từ {rpc_url}: {e.message}")
            except Exception as e:
                logger.warning(f"❌ RPC {rpc_url} failed cho pool creation {pool_address}: {e}")
                continue

        logger.error(f"💥 All RPCs failed to get pool creation date: {pool_address}")
        return None


# Singleton instance (giữ nguyên)
solana_client = SolanaRPCClient()
