"""
DexScreener API Client - Enhanced on-chain data integration
Provides holder analysis, liquidity data, and token metrics for better trading decisions.
"""

import asyncio
from typing import Dict, Any, Optional, List
import aiohttp
from aiohttp import ClientSession, ClientTimeout, ClientError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging
import json
from datetime import datetime, timezone

from app.utils.cache import cached
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class DexScreenerClient:
    _instance = None
    _session: Optional[ClientSession] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    async def init_session(self):
        """Initialize global session for DexScreener API."""
        if self._session is None or self._session.closed:
            timeout = ClientTimeout(total=30, connect=10, sock_read=20)
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json"
            }

            self._session = ClientSession(
                base_url="https://api.dexscreener.com/latest/dex/",
                timeout=timeout,
                headers=headers,
                connector=aiohttp.TCPConnector(limit=50, limit_per_host=10, ttl_dns_cache=300)
            )
            logger.info("🔗 Global DexScreener session created")

    async def close(self):
        """Close session when app shutdown."""
        if self._session and not self._session.closed:
            await self._session.close()
            logger.info("🔒 Global DexScreener session closed")

    @cached(ttl=300)  # Cache for 5 minutes
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ClientError, asyncio.TimeoutError))
    )
    async def get_token_data(self, token_address: str) -> Optional[Dict[str, Any]]:
        """Get comprehensive token data from DexScreener."""
        if not self._session or self._session.closed:
            await self.init_session()

        try:
            endpoint = f"tokens/{token_address}"
            async with self._session.get(endpoint) as response:
                if response.status == 429:
                    logger.warning(f"Rate limit for token data {token_address}")
                    raise ClientError(f"Rate limit for {token_address}")

                response.raise_for_status()
                data = await response.json()

                if not data or "pairs" not in data:
                    logger.warning(f"No pairs data for token {token_address}")
                    return None

                logger.info(f"📊 Fetched DexScreener data for {token_address}")
                return data

        except ClientError as e:
            logger.error(f"Client error for token data: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error for token data: {e}")
            return None

    @cached(ttl=300)
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ClientError, asyncio.TimeoutError))
    )
    async def get_pair_data(self, pair_address: str) -> Optional[Dict[str, Any]]:
        """Get specific pair data from DexScreener."""
        if not self._session or self._session.closed:
            await self.init_session()

        try:
            endpoint = f"pairs/solana/{pair_address}"
            async with self._session.get(endpoint) as response:
                if response.status == 429:
                    logger.warning(f"Rate limit for pair data {pair_address}")
                    raise ClientError(f"Rate limit for {pair_address}")

                response.raise_for_status()
                data = await response.json()

                if not data or "pair" not in data:
                    logger.warning(f"No pair data for {pair_address}")
                    return None

                logger.info(f"📊 Fetched pair data for {pair_address}")
                return data

        except ClientError as e:
            logger.error(f"Client error for pair data: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error for pair data: {e}")
            return None

    async def analyze_holder_distribution(self, token_address: str) -> Dict[str, Any]:
        """
        Analyze holder distribution to detect potential rug pulls and assess token health.
        Returns analysis of holder concentration and distribution patterns.
        """
        try:
            token_data = await self.get_token_data(token_address)
            if not token_data or "pairs" not in token_data:
                return {
                    'holder_analysis_complete': False,
                    'error': 'No token data available',
                    'top_holder_concentration': 0.0,
                    'holder_count': 0,
                    'rug_pull_risk': 'unknown'
                }

            # Get largest accounts from Solana RPC as fallback
            from app.api.solana_rpc import solana_client
            largest_accounts = await solana_client.get_token_largest_accounts(token_address)

            if not largest_accounts:
                return {
                    'holder_analysis_complete': False,
                    'error': 'No holder data available',
                    'top_holder_concentration': 0.0,
                    'holder_count': 0,
                    'rug_pull_risk': 'unknown'
                }

            # Calculate holder concentration
            total_supply = sum(float(acc['ui_amount']) for acc in largest_accounts)
            if total_supply == 0:
                return {
                    'holder_analysis_complete': False,
                    'error': 'Zero total supply',
                    'top_holder_concentration': 0.0,
                    'holder_count': len(largest_accounts),
                    'rug_pull_risk': 'unknown'
                }

            # Analyze top 10 holders
            top_10_accounts = largest_accounts[:10]
            top_10_supply = sum(float(acc['ui_amount']) for acc in top_10_accounts)
            top_holder_concentration = (top_10_supply / total_supply) * 100

            # Assess rug pull risk
            if top_holder_concentration > 50:
                rug_pull_risk = 'high'
            elif top_holder_concentration > 35:
                rug_pull_risk = 'medium'
            elif top_holder_concentration > 20:
                rug_pull_risk = 'low'
            else:
                rug_pull_risk = 'very_low'

            # Additional analysis
            holder_count = len(largest_accounts)
            avg_holding = total_supply / holder_count if holder_count > 0 else 0

            # Check for whale concentration (holders with >5% supply)
            whale_count = sum(1 for acc in largest_accounts if float(acc['ui_amount']) / total_supply > 0.05)

            return {
                'holder_analysis_complete': True,
                'top_holder_concentration': round(top_holder_concentration, 2),
                'holder_count': holder_count,
                'rug_pull_risk': rug_pull_risk,
                'whale_count': whale_count,
                'avg_holding_pct': round((avg_holding / total_supply) * 100, 4) if total_supply > 0 else 0,
                'top_10_holders': [
                    {
                        'address': acc['address'],
                        'amount': float(acc['ui_amount']),
                        'percentage': round((float(acc['ui_amount']) / total_supply) * 100, 4)
                    }
                    for acc in top_10_accounts
                ],
                'analysis_timestamp': datetime.now(timezone.utc).isoformat()
            }

        except Exception as e:
            logger.error(f"Error in holder analysis for {token_address}: {e}")
            return {
                'holder_analysis_complete': False,
                'error': str(e),
                'top_holder_concentration': 0.0,
                'holder_count': 0,
                'rug_pull_risk': 'error'
            }

    async def get_liquidity_analysis(self, token_address: str) -> Dict[str, Any]:
        """
        Analyze liquidity across different DEXes and pools.
        """
        try:
            token_data = await self.get_token_data(token_address)
            if not token_data or "pairs" not in token_data:
                return {
                    'liquidity_analysis_complete': False,
                    'error': 'No liquidity data available',
                    'total_liquidity_usd': 0.0,
                    'pool_count': 0
                }

            pairs = token_data["pairs"]
            total_liquidity = 0.0
            pool_count = 0
            liquidity_by_dex = {}

            for pair in pairs:
                if pair.get("liquidity", {}).get("usd"):
                    liquidity_usd = float(pair["liquidity"]["usd"])
                    total_liquidity += liquidity_usd
                    pool_count += 1

                    dex_name = pair.get("dexId", "unknown")
                    if dex_name not in liquidity_by_dex:
                        liquidity_by_dex[dex_name] = 0.0
                    liquidity_by_dex[dex_name] += liquidity_usd

            # Calculate liquidity concentration
            max_dex_liquidity = max(liquidity_by_dex.values()) if liquidity_by_dex else 0
            liquidity_concentration = (max_dex_liquidity / total_liquidity * 100) if total_liquidity > 0 else 0

            return {
                'liquidity_analysis_complete': True,
                'total_liquidity_usd': round(total_liquidity, 2),
                'pool_count': pool_count,
                'liquidity_by_dex': liquidity_by_dex,
                'liquidity_concentration_pct': round(liquidity_concentration, 2),
                'analysis_timestamp': datetime.now(timezone.utc).isoformat()
            }

        except Exception as e:
            logger.error(f"Error in liquidity analysis for {token_address}: {e}")
            return {
                'liquidity_analysis_complete': False,
                'error': str(e),
                'total_liquidity_usd': 0.0,
                'pool_count': 0
            }

    async def get_comprehensive_token_analysis(self, token_address: str) -> Dict[str, Any]:
        """
        Get comprehensive token analysis combining holder and liquidity data.
        """
        try:
            # Run both analyses concurrently
            holder_task = self.analyze_holder_distribution(token_address)
            liquidity_task = self.get_liquidity_analysis(token_address)

            holder_analysis = await holder_task
            liquidity_analysis = await liquidity_task

            # Combine results
            combined_analysis = {
                'comprehensive_analysis_complete': True,
                'token_address': token_address,
                'analysis_timestamp': datetime.now(timezone.utc).isoformat()
            }

            # Merge holder analysis
            if holder_analysis.get('holder_analysis_complete', False):
                combined_analysis.update({
                    'holder_analysis': holder_analysis,
                    'rug_pull_risk': holder_analysis.get('rug_pull_risk', 'unknown'),
                    'top_holder_concentration': holder_analysis.get('top_holder_concentration', 0.0)
                })
            else:
                combined_analysis.update({
                    'holder_analysis': {'error': holder_analysis.get('error', 'Analysis failed')},
                    'rug_pull_risk': 'unknown',
                    'top_holder_concentration': 0.0
                })

            # Merge liquidity analysis
            if liquidity_analysis.get('liquidity_analysis_complete', False):
                combined_analysis.update({
                    'liquidity_analysis': liquidity_analysis,
                    'total_liquidity_usd': liquidity_analysis.get('total_liquidity_usd', 0.0),
                    'pool_count': liquidity_analysis.get('pool_count', 0)
                })
            else:
                combined_analysis.update({
                    'liquidity_analysis': {'error': liquidity_analysis.get('error', 'Analysis failed')},
                    'total_liquidity_usd': 0.0,
                    'pool_count': 0
                })

            # Generate overall assessment
            combined_analysis['overall_assessment'] = self._generate_overall_assessment(
                holder_analysis, liquidity_analysis
            )

            return combined_analysis

        except Exception as e:
            logger.error(f"Error in comprehensive analysis for {token_address}: {e}")
            return {
                'comprehensive_analysis_complete': False,
                'error': str(e),
                'token_address': token_address
            }

    def _generate_overall_assessment(self, holder_analysis: Dict, liquidity_analysis: Dict) -> Dict[str, Any]:
        """Generate overall assessment based on holder and liquidity analysis."""
        assessment = {
            'risk_level': 'unknown',
            'recommendation': 'insufficient_data',
            'confidence': 0.0
        }

        try:
            # Assess risk based on holder concentration
            holder_risk = holder_analysis.get('rug_pull_risk', 'unknown')
            top_concentration = holder_analysis.get('top_holder_concentration', 0.0)

            # Assess liquidity risk
            total_liquidity = liquidity_analysis.get('total_liquidity_usd', 0.0)
            pool_count = liquidity_analysis.get('pool_count', 0)

            # Calculate overall risk score
            risk_score = 0.0
            confidence_factors = []

            if holder_risk == 'high':
                risk_score += 0.7
                confidence_factors.append(0.8)
            elif holder_risk == 'medium':
                risk_score += 0.5
                confidence_factors.append(0.7)
            elif holder_risk == 'low':
                risk_score += 0.2
                confidence_factors.append(0.6)
            elif holder_risk == 'very_low':
                risk_score += 0.0
                confidence_factors.append(0.5)

            # Liquidity risk assessment
            if total_liquidity < 50000:
                risk_score += 0.3
                confidence_factors.append(0.7)
            elif total_liquidity < 100000:
                risk_score += 0.2
                confidence_factors.append(0.6)
            else:
                risk_score += 0.0
                confidence_factors.append(0.5)

            # Pool diversity risk
            if pool_count < 2:
                risk_score += 0.2
                confidence_factors.append(0.6)
            elif pool_count < 5:
                risk_score += 0.1
                confidence_factors.append(0.5)

            # Calculate final risk level
            avg_confidence = sum(confidence_factors) / len(confidence_factors) if confidence_factors else 0.5

            if risk_score > 0.7:
                assessment['risk_level'] = 'high'
                assessment['recommendation'] = 'avoid'
            elif risk_score > 0.5:
                assessment['risk_level'] = 'medium'
                assessment['recommendation'] = 'caution'
            elif risk_score > 0.3:
                assessment['risk_level'] = 'low'
                assessment['recommendation'] = 'monitor'
            else:
                assessment['risk_level'] = 'very_low'
                assessment['recommendation'] = 'good'

            assessment['confidence'] = round(avg_confidence, 2)
            assessment['risk_score'] = round(risk_score, 2)

        except Exception as e:
            logger.error(f"Error generating overall assessment: {e}")
            assessment['error'] = str(e)

        return assessment


# Singleton instance
dexscreener_client = DexScreenerClient()