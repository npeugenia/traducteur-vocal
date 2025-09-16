import logging
import httpx
import json
import base64
import io
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
from datetime import datetime, timedelta
import asyncio

from pydub import AudioSegment
import numpy as np

from config import settings
from models.schemas import Language

logger = logging.getLogger(__name__)

@dataclass
class VoiceSettings:
    stability: float = 0.5
    similarity_boost: float = 0.8
    style: float = 0.0
    speaker_boost: bool = True

@dataclass
class TTSVoice:
    voice_id: str
    name: str
    gender: str
    language: str
    settings: VoiceSettings

class TTSService:
    _instance = None
    _initialized = False
    
    # Mappage des voix par langue et genre
    VOICES = {
        "fr": {
            "male": {
                "voice_id": "pNInz6obpgDQGcFmaJgB",  # Arnold
                "name": "Arnold",
                "gender": "male"
            },
            "female": {
                "voice_id": "MF3mGyEYCl7XYWbV9V6O",  # Bella
                "name": "Bella",
                "gender": "female"
            }
        },
        "de": {
            "male": {
                "voice_id": "pNInz6obpgDQGcFmaJgB",  # Arnold
                "name": "Arnold",
                "gender": "male"
            },
            "female": {
                "voice_id": "MF3mGyEYCl7XYWbV9V6O",  # Bella
                "name": "Bella",
                "gender": "female"
            }
        },
        "en": {
            "male": {
                "voice_id": "pNInz6obpgDQGcFmaJgB",  # Adam
                "name": "Adam",
                "gender": "male"
            },
            "female": {
                "voice_id": "MF3mGyEYCl7XYWbV9V6O",  # Rachel
                "name": "Rachel",
                "gender": "female"
            }
        }
    }
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TTSService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.api_key = settings.ELEVENLABS_API_KEY
            self.base_url = "https://api.elevenlabs.io/v1"
            self.cache_dir = Path("./data/tts_cache")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_ttl = timedelta(days=7)  # Cache plus long pour les fichiers audio
            self._initialized = True
    
    def _get_cache_key(self, text: str, voice_id: str) -> str:
        """Génère une clé de cache unique pour une paire texte-voix"""
        return hashlib.md5(f"{text}_{voice_id}".encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Retourne le chemin du fichier en cache"""
        return self.cache_dir / f"{cache_key}.mp3"
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Vérifie si le cache est toujours valide"""
        if not cache_path.exists():
            return False
            
        file_age = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return (datetime.now() - file_age) < self.cache_ttl
    
    async def text_to_speech(
        self,
        text: str,
        language: str = "fr",
        gender: str = "male",
        use_cache: bool = True
    ) -> Tuple[bytes, str]:
        """
        Convertit un texte en parole avec la voix appropriée
        
        Args:
            text: Texte à synthétiser
            language: Code langue (fr, de, en)
            gender: Genre de la voix (male/female)
            use_cache: Utiliser le cache si disponible
            
        Returns:
            Tuple[bytes, str]: Données audio binaires et format (mp3)
        """
        if not text.strip():
            return b"", "mp3"
        
        # Sélection de la voix
        voice = self._get_voice(language, gender)
        if not voice:
            raise ValueError(f"Aucune voix disponible pour {language}/{gender}")
        
        # Vérification du cache
        cache_key = self._get_cache_key(text, voice.voice_id)
        cache_path = self._get_cache_path(cache_key)
        
        if use_cache and self._is_cache_valid(cache_path):
            logger.debug(f"Audio trouvé dans le cache pour: {text[:50]}...")
            with open(cache_path, "rb") as f:
                return f.read(), "mp3"
        
        # Synthèse vocale via l'API ElevenLabs
        try:
            url = f"{self.base_url}/text-to-speech/{voice.voice_id}"
            
            headers = {
                "xi-api-key": self.api_key,
                "Content-Type": "application/json"
            }
            
            data = {
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {
                    "stability": voice.settings.stability,
                    "similarity_boost": voice.settings.similarity_boost,
                    "style": voice.settings.style,
                    "speaker_boost": voice.settings.speaker_boost
                }
            }
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    url,
                    headers=headers,
                    json=data
                )
                response.raise_for_status()
                
                audio_data = response.content
                
                # Mise en cache du résultat
                with open(cache_path, "wb") as f:
                    f.write(audio_data)
                
                return audio_data, "mp3"
                
        except Exception as e:
            logger.error(f"Erreur lors de la synthèse vocale: {e}")
            raise
    
    def _get_voice(self, language: str, gender: str) -> Optional[TTSVoice]:
        """Récupère la configuration de la voix pour une langue et un genre donnés"""
        # Normalisation des entrées
        lang = language.lower()
        gen = gender.lower()
        
        # Par défaut à l'anglais si la langue n'est pas supportée
        if lang not in self.VOICES:
            lang = "en"
        
        # Par défaut à male si le genre n'est pas reconnu
        if gen not in ["male", "female"]:
            gen = "male"
        
        voice_config = self.VOICES[lang][gen]
        
        return TTSVoice(
            voice_id=voice_config["voice_id"],
            name=voice_config["name"],
            gender=voice_config["gender"],
            language=lang,
            settings=VoiceSettings()
        )
    
    async def text_to_speech_stream(
        self,
        text: str,
        language: str = "fr",
        gender: str = "male",
        stream_chunk_size: int = 1024
    ) -> bytes:
        """
        Convertit un texte en parole avec streaming
        
        Args:
            text: Texte à synthétiser
            language: Code langue (fr, de, en)
            gender: Genre de la voix (male/female)
            stream_chunk_size: Taille des chunks de streaming
            
        Returns:
            bytes: Données audio en streaming
        """
        # Pour le streaming, on utilise une approche similaire mais avec des paramètres optimisés
        # pour une latence réduite
        voice = self._get_voice(language, gender)
        if not voice:
            raise ValueError(f"Aucune voix disponible pour {language}/{gender}")
        
        try:
            url = f"{self.base_url}/text-to-speech/{voice.voice_id}/stream"
            
            headers = {
                "xi-api-key": self.api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg"
            }
            
            # Paramètres optimisés pour une latence réduite
            data = {
                "text": text,
                "model_id": "eleven_turbo_v2",  # Modèle optimisé pour la vitesse
                "voice_settings": {
                    "stability": 0.5,
                    "similarity_boost": 0.7,
                    "style": 0.0,
                    "speaker_boost": False  # Désactivé pour réduire la latence
                },
                "optimize_streaming_latency": 3  # Niveau d'optimisation (1-4, 4 étant le plus rapide)
            }
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                async with client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=data
                ) as response:
                    response.raise_for_status()
                    
                    # Lit le flux et le renvoie par chunks
                    audio_chunks = b""
                    async for chunk in response.aiter_bytes(chunk_size=stream_chunk_size):
                        audio_chunks += chunk
                        
                    return audio_chunks
                    
        except Exception as e:
            logger.error(f"Erreur lors de la synthèse vocale en streaming: {e}")
            raise

# Singleton pour le service TTS
tts_service = TTSService()
