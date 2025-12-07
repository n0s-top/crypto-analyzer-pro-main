import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import Dict, Any, Optional
import logging
import os
import re
from app.utils.cache import cached
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class OpenRouterClient:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        self.config = ConfigManager()
        self.api_key = os.getenv('OPENROUTER_API_KEY')
        self.base_url = "https://openrouter.ai/api/v1"
        self.session = None
    
    async def ensure_session(self):
        """Ensure we have a valid session"""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()
        return self.session
    
    async def close(self):
        """Close the session properly"""
        if self.session and not self.session.closed:
            await self.session.close()
            self.session = None
    
    @cached(ttl=3600)  # Cache 1 hour for similar analysis
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    async def get_ai_analysis(self, prompt: str, model: str = "x-ai/grok-4-fast:free") -> Optional[str]:
        """Get AI analysis from OpenRouter"""
        if not self.api_key:
            logger.error("OpenRouter API key not set")
            return None
        
        try:
            await self.ensure_session()
            
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 300,
                "temperature": 0.7,
                "top_p": 0.9
            }
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/crypto-analyzer-pro",
                "X-Title": "Crypto Analyzer Pro"
            }
            
            async with self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=60
            ) as response:
                
                if response.status == 429:
                    logger.warning("OpenRouter rate limit hit")
                    raise Exception("Rate limit")
                
                response.raise_for_status()
                data = await response.json()
                
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0]["message"]["content"]
                    # Format prices to 8 decimals
                    content = self._format_prices(content)
                    return content
                else:
                    logger.error("Invalid response format from OpenRouter")
                    return None
                    
        except aiohttp.ClientError as e:
            logger.error(f"HTTP error from OpenRouter: {e}")
            return None
        except Exception as e:
            logger.error(f"Error calling OpenRouter: {e}")
            return None
    
    def _format_prices(self, text: str) -> str:
        """Format all prices in text to 8 decimal places"""
        price_pattern = r"\$\s*([0-9]*\.?[0-9]+)"
        
        def format_match(match):
            try:
                value = float(match.group(1))
                return f"${value:.8f}"
            except:
                return match.group(0)
        
        return re.sub(price_pattern, format_match, text)
    
    async def analyze_token(self, token_data: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[str]:
        """Generate AI analysis for a token"""
        prompt = self._build_analysis_prompt(token_data, market_data)
        return await self.get_ai_analysis(prompt)
    
    def _build_analysis_prompt(self, token_data: Dict[str, Any], market_data: Dict[str, Any]) -> str:
        """Build analysis prompt for AI"""
        return f"""
Phân tích kỹ thuật chuyên sâu cho {token_data.get('name', 'Unknown')}:

THÔNG TIN CƠ BẢN:
- Market Cap: ${market_data.get('market_cap', 0):,.0f}
- FDV: ${market_data.get('fdv', 0):,.0f}
- Volume 24h: ${market_data.get('volume_24h', 0):,.0f}
- Liquidity: ${market_data.get('liquidity', 0):,.0f}
- Price Change 24h: {market_data.get('price_change_24h', 0):.2f}%

CHỈ BÁO KỸ THUẬT:
{token_data.get('indicators', 'No indicators')}

THÔNG TIN HOLDERS:
{token_data.get('holders_info', 'No holders data')}

YÊU CẦU:
1. Phân tích xu hướng ngắn hạn và dài hạn
2. Đánh giá điểm vào lệnh (entry), chốt lời (targets), cắt lỗ (stop-loss)
3. Risk assessment và khuyến nghị position sizing
4. Tỷ lệ risk/reward tối thiểu 2:1

FORMAT:
• Entry: $X.XXXXXXXX
• Target 1: $X.XXXXXXXX (50%)
• Target 2: $X.XXXXXXXX (50%) 
• Stop-loss: $X.XXXXXXXX
• Risk/Reward: X.XX
"""

# Singleton instance
openrouter_client = OpenRouterClient()