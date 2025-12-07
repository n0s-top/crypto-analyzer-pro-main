from decimal import Decimal
from typing import Dict, Any
import logging
from app.config.config_manager import ConfigManager
from app.api.solana_rpc import solana_client

logger = logging.getLogger(__name__)

class FundamentalAnalyzer:
    def __init__(self):
        self.config = ConfigManager()
    
    async def analyze_fundamentals(self, pool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform fundamental analysis on a pool"""
        try:
            token_address = pool_data.get('token_0_address')
            if not token_address:
                return {'error': 'No token address provided'}
            
            # Get holders information
            holders_info = await self._get_holders_info(token_address)
            
            # Get tokenomics information
            tokenomics_info = await self._get_tokenomics_info(token_address)
            
            # Get developer activity (fallback)
            dev_activity = await self._get_developer_activity(token_address)
            
            # Calculate fundamental score
            fundamental_score = self._calculate_fundamental_score(
                holders_info, tokenomics_info, dev_activity
            )
            
            return {
                'fundamental_score': fundamental_score,
                'holders_info': holders_info,
                'tokenomics_info': tokenomics_info,
                'dev_activity': dev_activity,
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Error in fundamental analysis: {e}")
            return {
                'fundamental_score': 0,
                'error': str(e),
                'success': False
            }
    
    async def _get_holders_info(self, token_address: str) -> Dict[str, Any]:
        """Get token holders information"""
        try:
            # Get largest accounts
            largest_accounts = await solana_client.get_token_largest_accounts(token_address)
            
            if not largest_accounts:
                return {'total_holders': 0, 'top_holders': [], 'top_10_percent': 0.0}
            
            # Calculate concentration metrics
            total_supply_info = await solana_client.get_token_supply(token_address)
            total_supply = total_supply_info.get('amount', Decimal('0'))
            
            if total_supply == 0:
                logger.warning(f"Total supply is 0 for token {token_address}")
                return {
                    'total_holders': len(largest_accounts),
                    'top_holders': largest_accounts[:10],
                    'top_10_percent': 0.0
                }
            
            # Calculate top 10 holdings
            top_10_balance = sum(Decimal(str(acc.get('amount', 0))) for acc in largest_accounts[:10])
            top_10_pct = (top_10_balance / total_supply * 100)
            
            # Calculate top 1 holding
            top_1_balance = Decimal(str(largest_accounts[0].get('amount', 0)))
            top_1_pct = (top_1_balance / total_supply * 100)
            
            return {
                'total_holders': len(largest_accounts),
                'top_holders': largest_accounts[:10],
                'top_1_percent': float(top_1_pct),
                'top_10_percent': float(top_10_pct),
                'concentration_risk': top_10_pct > 50  # High risk if top 10 hold >50%
            }
            
        except Exception as e:
            logger.error(f"Error getting holders info: {e}")
            return {
                'total_holders': 0,
                'top_holders': [],
                'top_10_percent': 0.0,
                'error': str(e)
            }

    async def _get_tokenomics_info(self, token_address: str) -> Dict[str, Any]:
        """Get tokenomics information"""
        try:
            supply_info = await solana_client.get_token_supply(token_address)
            mint_authority = await solana_client.get_mint_authority(token_address)
            circulating_supply = await solana_client.get_circulating_supply(token_address)
            
            return {
                'total_supply': float(supply_info['ui_amount']) if supply_info and 'ui_amount' in supply_info else 0,
                'circulating_supply': float(circulating_supply),
                'mint_authority': mint_authority,
                'mint_revoked': mint_authority == "Unknown",
                'decimals': supply_info['decimals'] if supply_info else 9
            }
            
        except Exception as e:
            logger.error(f"Error getting tokenomics info: {e}")
            return {'total_supply': 0, 'circulating_supply': 0, 'error': str(e)}

    async def _get_developer_activity(self, token_address: str) -> Dict[str, Any]:
        """
        Fallback: Developer activity analysis chưa implement.
        Trả về dữ liệu mặc định để tránh crash.
        """
        try:
            return {
                "dev_percentage": 0.0,         # % token dev nắm
                "commits_30d": 0,
                "stars": 0,
                "forks": 0,
                "dev_score": 0.0,
                "note": "Developer activity analysis not implemented"
            }
        except Exception as e:
            logger.error(f"Error getting developer activity: {e}")
            return {"dev_percentage": 0.0, "dev_score": 0.0, "error": str(e)}
    
    def _calculate_fundamental_score(
        self,
        holders_info: Dict[str, Any], 
        tokenomics_info: Dict[str, Any], 
        dev_activity: Dict[str, Any]
    ) -> float:
        """Calculate fundamental score (0-10)"""
        score = 5.0  # Base score
        
        # Holders distribution (max +2 points)
        top_10_pct = holders_info.get('top_10_percent', 100)
        if top_10_pct < 30:
            score += 2.0
        elif top_10_pct < 50:
            score += 1.0
        elif top_10_pct > 80:
            score -= 2.0
        
        # Number of holders (max +1 point)
        total_holders = holders_info.get('total_holders', 0)
        if total_holders > 1000:
            score += 1.0
        elif total_holders < 10:
            score -= 1.0
        
        # Dev holdings (max +1 point)
        dev_pct = dev_activity.get('dev_percentage', 0)
        if dev_pct < 5:
            score += 1.0
        elif dev_pct > 20:
            score -= 1.0
        
        # Mint authority (max +1 point) → lấy từ tokenomics_info
        if tokenomics_info.get('mint_revoked', False):
            score += 1.0
        elif tokenomics_info.get('mint_authority', 'Unknown') != 'Unknown':
            score -= 1.0
        
        # Clamp score between 0 and 10
        return max(0.0, min(10.0, round(score, 1)))

# Singleton instance
fundamental_analyzer = FundamentalAnalyzer()


