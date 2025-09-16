import logging
import httpx
import json
from typing import Dict, Optional, List
from dataclasses import dataclass
import asyncio
from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path

from config import settings
from models.schemas import Language

logger = logging.getLogger(__name__)

@dataclass
class TranslationCacheEntry:
    translated_text: str
    created_at: datetime

class TranslationService:
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TranslationService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.api_key = settings.PERPLEXITY_API_KEY
            self.base_url = "https://api.perplexity.ai/chat/completions"
            self.cache: Dict[str, TranslationCacheEntry] = {}
            self.cache_ttl = timedelta(hours=1)
            self.cache_file = Path("./data/translation_cache.json")
            self._load_cache()
            self._initialized = True
    
    def _get_cache_key(self, text: str, target_lang: str) -> str:
        """Génère une clé de cache unique pour une paire texte-langue"""
        return hashlib.md5(f"{text}_{target_lang}".encode()).hexdigest()
    
    def _load_cache(self):
        """Charge le cache depuis le disque"""
        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    now = datetime.now()
                    for key, entry in data.items():
                        created_at = datetime.fromisoformat(entry['created_at'])
                        if now - created_at < self.cache_ttl:
                            self.cache[key] = TranslationCacheEntry(
                                translated_text=entry['translated_text'],
                                created_at=created_at
                            )
                logger.info(f"Cache chargé avec {len(self.cache)} entrées")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du cache: {e}")
    
    def _save_cache(self):
        """Sauvegarde le cache sur le disque"""
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                data = {
                    key: {
                        'translated_text': entry.translated_text,
                        'created_at': entry.created_at.isoformat()
                    }
                    for key, entry in self.cache.items()
                }
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Erreur lors de la sauvegarde du cache: {e}")
    
    def _cleanup_cache(self):
        """Nettoie le cache des entrées expirées"""
        now = datetime.now()
        expired_keys = [
            key for key, entry in self.cache.items()
            if now - entry.created_at > self.cache_ttl
        ]
        for key in expired_keys:
            del self.cache[key]
        
        if expired_keys:
            logger.info(f"Nettoyage du cache: {len(expired_keys)} entrées expirées")
            self._save_cache()
    
    async def translate(
        self,
        text: str,
        source_lang: Language,
        target_lang: Language,
        use_cache: bool = True
    ) -> str:
        """
        Traduit un texte d'une langue source vers une langue cible
        
        Args:
            text: Texte à traduire
            source_lang: Langue source (enum Language)
            target_lang: Langue cible (enum Language)
            use_cache: Utiliser le cache si disponible
            
        Returns:
            str: Texte traduit
        """
        if not text.strip():
            return ""
            
        # Vérification du cache
        cache_key = self._get_cache_key(text, target_lang.value)
        if use_cache and cache_key in self.cache:
            logger.debug(f"Traduction trouvée dans le cache pour: {text[:50]}...")
            return self.cache[cache_key].translated_text
        
        # Nettoyage périodique du cache
        if len(self.cache) % 10 == 0:  # Tous les 10 appels
            self._cleanup_cache()
        
        # Traduction via l'API Perplexity
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # Prompt optimisé pour la traduction
            prompt = (
                f"Traduis le texte suivant du {source_lang.value} vers le {target_lang.value}. "
                f"Ne modifie pas le sens, sois naturel et précis. "
                f"Ne rajoute aucun commentaire, retourne uniquement la traduction.\n\n"
                f"Texte: {text}"
            )
            
            payload = {
                "model": "llama-3-sonar-large-32k-online",
                "messages": [
                    {"role": "system", "content": "Tu es un traducteur expert bilingue."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,  # Moins créatif, plus précis
                "max_tokens": 2000,
                "top_p": 0.9,
            }
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self.base_url,
                    headers=headers,
                    json=payload
                )
                response.raise_for_status()
                
                result = response.json()
                translated_text = result['choices'][0]['message']['content'].strip()
                
                # Mise en cache du résultat
                self.cache[cache_key] = TranslationCacheEntry(
                    translated_text=translated_text,
                    created_at=datetime.now()
                )
                self._save_cache()
                
                return translated_text
                
        except Exception as e:
            logger.error(f"Erreur lors de la traduction: {e}")
            # En cas d'erreur, on retourne le texte original
            return text
    
    async def batch_translate(
        self,
        texts: List[str],
        source_lang: Language,
        target_lang: Language
    ) -> List[str]:
        """
        Traduit une liste de textes de manière optimisée
        """
        # Récupère d'abord les traductions en cache
        results = []
        to_translate = []
        cache_keys = []
        
        for text in texts:
            cache_key = self._get_cache_key(text, target_lang.value)
            cache_keys.append(cache_key)
            
            if cache_key in self.cache:
                results.append(self.cache[cache_key].translated_text)
            else:
                results.append(None)
                to_translate.append((len(results) - 1, text))
        
        # Traduit les textes non trouvés en cache
        if to_translate:
            # On pourrait optimiser en groupant plusieurs textes en une seule requête
            # mais cela dépend des limites de l'API
            for idx, text in to_translate:
                translated = await self.translate(
                    text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    use_cache=False  # On a déjà vérifié le cache
                )
                results[idx] = translated
        
        return results

# Singleton pour le service de traduction
translation_service = TranslationService()
