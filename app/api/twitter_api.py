"""
X (Twitter) API Client - Community Sentiment Analysis
Analyzes social media sentiment, trending hashtags, and community engagement for meme coins.
"""

import asyncio
from typing import Dict, Any, Optional, List
import aiohttp
from aiohttp import ClientSession, ClientTimeout, ClientError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging
import json
import re
from datetime import datetime, timezone, timedelta
import base64
import hashlib
import hmac
import time
import urllib.parse

from app.utils.cache import cached
from app.config.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class TwitterAPIClient:
    _instance = None
    _session: Optional[ClientSession] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        self.config = ConfigManager()
        self.api_key = self.config.get("twitter_api_key", "")
        self.api_secret = self.config.get("twitter_api_secret", "")
        self.access_token = self.config.get("twitter_access_token", "")
        self.access_token_secret = self.config.get("twitter_access_token_secret", "")
        self.bearer_token = self.config.get("twitter_bearer_token", "")

    async def init_session(self):
        """Initialize global session for Twitter API."""
        if self._session is None or self._session.closed:
            timeout = ClientTimeout(total=30, connect=10, sock_read=20)
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json"
            }

            self._session = ClientSession(
                base_url="https://api.twitter.com/2/",
                timeout=timeout,
                headers=headers,
                connector=aiohttp.TCPConnector(limit=50, limit_per_host=10, ttl_dns_cache=300)
            )
            logger.info("🔗 Global Twitter API session created")

    async def close(self):
        """Close session when app shutdown."""
        if self._session and not self._session.closed:
            await self._session.close()
            logger.info("🔒 Global Twitter API session closed")

    def _get_bearer_token(self) -> Optional[str]:
        """Get bearer token for Twitter API v2."""
        if self.bearer_token:
            return self.bearer_token

        if self.api_key and self.api_secret:
            try:
                # Generate bearer token from API key and secret
                credentials = f"{self.api_key}:{self.api_secret}"
                encoded_credentials = base64.b64encode(credentials.encode()).decode()

                async def get_token():
                    if not self._session or self._session.closed:
                        await self.init_session()

                    headers = {
                        "Authorization": f"Basic {encoded_credentials}",
                        "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"
                    }

                    data = "grant_type=client_credentials"

                    async with self._session.post(
                        "https://api.twitter.com/oauth2/token",
                        headers=headers,
                        data=data
                    ) as response:
                        if response.status == 200:
                            token_data = await response.json()
                            return token_data.get("access_token")
                        else:
                            logger.error(f"Failed to get Twitter bearer token: {response.status}")
                            return None

                # Cache the token for 2 hours
                import asyncio
                if not hasattr(self, '_cached_bearer_token'):
                    self._cached_bearer_token = None
                    self._token_expiry = None

                if not self._cached_bearer_token or (self._token_expiry and datetime.now(timezone.utc) > self._token_expiry):
                    self._cached_bearer_token = asyncio.run(get_token())
                    if self._cached_bearer_token:
                        self._token_expiry = datetime.now(timezone.utc) + timedelta(hours=2)

                return self._cached_bearer_token
            except Exception as e:
                logger.error(f"Error getting Twitter bearer token: {e}")
                return None

        return None

    @cached(ttl=300)  # Cache for 5 minutes
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ClientError, asyncio.TimeoutError))
    )
    async def search_tweets(self, query: str, max_results: int = 100, days_back: int = 7) -> Optional[Dict[str, Any]]:
        """Search tweets using Twitter API v2."""
        if not self._session or self._session.closed:
            await self.init_session()

        bearer_token = self._get_bearer_token()
        if not bearer_token:
            logger.error("No Twitter bearer token available")
            return None

        try:
            # Calculate start time (days back from now)
            start_time = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

            headers = {
                "Authorization": f"Bearer {bearer_token}",
                "Content-Type": "application/json"
            }

            params = {
                "query": query,
                "max_results": min(max_results, 100),  # API limit is 100 per request
                "start_time": start_time,
                "tweet.fields": "created_at,public_metrics,lang,context_annotations",
                "user.fields": "public_metrics,verified"
            }

            endpoint = "tweets/search/recent"

            async with self._session.get(endpoint, headers=headers, params=params) as response:
                if response.status == 429:
                    logger.warning(f"Twitter API rate limit for search: {query}")
                    raise ClientError(f"Rate limit for {query}")

                if response.status == 401:
                    logger.error("Twitter API authentication failed")
                    return None

                response.raise_for_status()
                data = await response.json()

                logger.info(f"📱 Searched {len(data.get('data', []))} tweets for query: {query}")
                return data

        except ClientError as e:
            logger.error(f"Client error for Twitter search: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error for Twitter search: {e}")
            return None

    async def analyze_token_sentiment(self, token_symbol: str, token_name: str = "") -> Dict[str, Any]:
        """
        Analyze sentiment for a specific token using multiple search strategies.
        """
        try:
            # Create comprehensive search queries
            queries = []

            # Basic symbol search
            if token_symbol.startswith('$'):
                queries.append(f'"{token_symbol}" -is:retweet')
            else:
                queries.append(f'${token_symbol} -is:retweet')

            # Token name search
            if token_name:
                queries.append(f'"{token_name}" crypto -is:retweet')
                queries.append(f'"{token_name}" token -is:retweet')

            # Hashtag searches
            queries.append(f'#{token_symbol.replace("$", "")} -is:retweet')
            if token_name:
                queries.append(f'#{token_name.replace(" ", "")} -is:retweet')

            # Combine with crypto keywords
            queries.extend([
                f'${token_symbol} buy -is:retweet',
                f'${token_symbol} moon -is:retweet',
                f'${token_symbol} pump -is:retweet',
                f'${token_symbol} dump -is:retweet'
            ])

            all_tweets = []
            for query in queries:
                try:
                    tweets_data = await self.search_tweets(query, max_results=50, days_back=3)
                    if tweets_data and "data" in tweets_data:
                        all_tweets.extend(tweets_data["data"])
                except Exception as e:
                    logger.warning(f"Error searching tweets for query '{query}': {e}")
                    continue

            # Remove duplicates based on tweet ID
            seen_ids = set()
            unique_tweets = []
            for tweet in all_tweets:
                if tweet["id"] not in seen_ids:
                    unique_tweets.append(tweet)
                    seen_ids.add(tweet["id"])

            # Analyze sentiment
            sentiment_analysis = self._analyze_tweet_sentiment(unique_tweets)

            # Extract trending hashtags
            trending_hashtags = self._extract_trending_hashtags(unique_tweets)

            # Calculate engagement metrics
            engagement_metrics = self._calculate_engagement_metrics(unique_tweets)

            return {
                'sentiment_analysis_complete': True,
                'token_symbol': token_symbol,
                'token_name': token_name,
                'total_tweets_analyzed': len(unique_tweets),
                'search_queries_used': queries,
                'sentiment_score': sentiment_analysis['overall_sentiment'],
                'sentiment_breakdown': sentiment_analysis['breakdown'],
                'confidence': sentiment_analysis['confidence'],
                'trending_hashtags': trending_hashtags,
                'engagement_metrics': engagement_metrics,
                'top_tweets': sentiment_analysis['top_positive'][:3] + sentiment_analysis['top_negative'][:3],
                'analysis_timestamp': datetime.now(timezone.utc).isoformat()
            }

        except Exception as e:
            logger.error(f"Error in token sentiment analysis for {token_symbol}: {e}")
            return {
                'sentiment_analysis_complete': False,
                'error': str(e),
                'token_symbol': token_symbol,
                'total_tweets_analyzed': 0,
                'sentiment_score': 0.0,
                'confidence': 0.0
            }

    def _analyze_tweet_sentiment(self, tweets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze sentiment of tweets using keyword-based approach."""
        if not tweets:
            return {
                'overall_sentiment': 0.0,
                'breakdown': {'positive': 0, 'negative': 0, 'neutral': 0},
                'confidence': 0.0,
                'top_positive': [],
                'top_negative': []
            }

        positive_keywords = [
            'moon', 'mooning', 'rocket', 'pump', 'bullish', 'buy', 'long', 'hodl', 'diamond hands',
            'lambo', 'to the moon', 'huge', 'massive', 'explosion', 'breakout', 'bull run',
            'gains', 'profit', 'winning', 'success', 'opportunity', 'undervalued', 'gem'
        ]

        negative_keywords = [
            'dump', 'dumping', 'bearish', 'sell', 'short', 'paper hands', 'rug', 'scam',
            'crash', 'drop', 'falling', 'loss', 'red', 'panic', 'fear', 'fud', 'bear market',
            'correction', 'decline', 'down', 'overvalued', 'bubble', 'exit'
        ]

        neutral_keywords = [
            'trading', 'analysis', 'chart', 'technical', 'support', 'resistance', 'volume',
            'price', 'market', 'crypto', 'token', 'coin', 'blockchain', 'defi'
        ]

        positive_count = 0
        negative_count = 0
        neutral_count = 0

        top_positive = []
        top_negative = []

        for tweet in tweets:
            text = tweet.get('text', '').lower()
            metrics = tweet.get('public_metrics', {})

            # Calculate engagement score
            likes = metrics.get('like_count', 0)
            retweets = metrics.get('retweet_count', 0)
            replies = metrics.get('reply_count', 0)
            engagement_score = likes + retweets * 2 + replies

            # Check for positive sentiment
            positive_matches = sum(1 for keyword in positive_keywords if keyword in text)
            negative_matches = sum(1 for keyword in negative_keywords if keyword in text)
            neutral_matches = sum(1 for keyword in neutral_keywords if keyword in text)

            if positive_matches > negative_matches and positive_matches > 0:
                positive_count += 1
                if len(top_positive) < 5:
                    top_positive.append({
                        'text': tweet['text'][:100] + '...' if len(tweet['text']) > 100 else tweet['text'],
                        'engagement': engagement_score,
                        'likes': likes,
                        'retweets': retweets
                    })
            elif negative_matches > positive_matches and negative_matches > 0:
                negative_count += 1
                if len(top_negative) < 5:
                    top_negative.append({
                        'text': tweet['text'][:100] + '...' if len(tweet['text']) > 100 else tweet['text'],
                        'engagement': engagement_score,
                        'likes': likes,
                        'retweets': retweets
                    })
            else:
                neutral_count += 1

        total_sentiment_tweets = positive_count + negative_count + neutral_count
        if total_sentiment_tweets == 0:
            return {
                'overall_sentiment': 0.0,
                'breakdown': {'positive': 0, 'negative': 0, 'neutral': 0},
                'confidence': 0.0,
                'top_positive': [],
                'top_negative': []
            }

        # Calculate overall sentiment score (-1 to 1)
        overall_sentiment = (positive_count - negative_count) / max(total_sentiment_tweets, 1)

        # Calculate confidence based on sample size and consensus
        consensus_ratio = max(positive_count, negative_count, neutral_count) / max(total_sentiment_tweets, 1)
        confidence = min(1.0, total_sentiment_tweets / 50) * (0.5 + 0.5 * consensus_ratio)

        return {
            'overall_sentiment': round(overall_sentiment, 3),
            'breakdown': {
                'positive': positive_count,
                'negative': negative_count,
                'neutral': neutral_count
            },
            'confidence': round(confidence, 2),
            'top_positive': sorted(top_positive, key=lambda x: x['engagement'], reverse=True),
            'top_negative': sorted(top_negative, key=lambda x: x['engagement'], reverse=True)
        }

    def _extract_trending_hashtags(self, tweets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract trending hashtags from tweets."""
        hashtag_counts = {}

        for tweet in tweets:
            text = tweet.get('text', '')
            hashtags = re.findall(r'#(\w+)', text)

            for hashtag in hashtags:
                hashtag_lower = hashtag.lower()
                if hashtag_lower not in hashtag_counts:
                    hashtag_counts[hashtag_lower] = 0
                hashtag_counts[hashtag_lower] += 1

        # Filter and sort hashtags
        trending = [
            {'hashtag': hashtag, 'count': count}
            for hashtag, count in hashtag_counts.items()
            if count >= 2  # Minimum 2 occurrences
        ]

        return sorted(trending, key=lambda x: x['count'], reverse=True)[:10]

    def _calculate_engagement_metrics(self, tweets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate overall engagement metrics from tweets."""
        if not tweets:
            return {
                'total_engagement': 0,
                'average_likes': 0,
                'average_retweets': 0,
                'average_replies': 0,
                'total_likes': 0,
                'total_retweets': 0,
                'total_replies': 0
            }

        total_likes = 0
        total_retweets = 0
        total_replies = 0

        for tweet in tweets:
            metrics = tweet.get('public_metrics', {})
            total_likes += metrics.get('like_count', 0)
            total_retweets += metrics.get('retweet_count', 0)
            total_replies += metrics.get('reply_count', 0)

        tweet_count = len(tweets)
        total_engagement = total_likes + total_retweets * 2 + total_replies

        return {
            'total_engagement': total_engagement,
            'average_likes': round(total_likes / tweet_count, 2),
            'average_retweets': round(total_retweets / tweet_count, 2),
            'average_replies': round(total_replies / tweet_count, 2),
            'total_likes': total_likes,
            'total_retweets': total_retweets,
            'total_replies': total_replies,
            'engagement_rate': round(total_engagement / tweet_count, 2)
        }

    async def get_trending_cryptocurrencies(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get trending cryptocurrencies from Twitter."""
        try:
            # Search for crypto-related tweets
            crypto_queries = [
                'crypto -is:retweet',
                'cryptocurrency -is:retweet',
                'bitcoin -is:retweet',
                'ethereum -is:retweet',
                'defi -is:retweet',
                'nft -is:retweet'
            ]

            all_tweets = []
            for query in crypto_queries:
                tweets_data = await self.search_tweets(query, max_results=30, days_back=1)
                if tweets_data and "data" in tweets_data:
                    all_tweets.extend(tweets_data["data"])

            # Extract token symbols and names
            token_mentions = {}
            for tweet in all_tweets:
                text = tweet.get('text', '').upper()

                # Look for $SYMBOL patterns
                symbol_matches = re.findall(r'\$([A-Z]{2,10})', text)
                for symbol in symbol_matches:
                    if symbol not in token_mentions:
                        token_mentions[symbol] = {'symbol': symbol, 'mentions': 0, 'tweets': []}
                    token_mentions[symbol]['mentions'] += 1
                    if len(token_mentions[symbol]['tweets']) < 3:
                        token_mentions[symbol]['tweets'].append(tweet['text'][:100])

            # Convert to list and sort by mentions
            trending_tokens = [
                {
                    'symbol': data['symbol'],
                    'mentions': data['mentions'],
                    'sample_tweets': data['tweets'],
                    'sentiment': 'neutral'  # Could be enhanced with sentiment analysis
                }
                for data in token_mentions.values()
                if data['mentions'] >= 2  # Minimum 2 mentions
            ]

            return sorted(trending_tokens, key=lambda x: x['mentions'], reverse=True)[:limit]

        except Exception as e:
            logger.error(f"Error getting trending cryptocurrencies: {e}")
            return []


# Singleton instance
twitter_client = TwitterAPIClient()