import logging
import numpy as np
import whisper
from typing import Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import asyncio
from dataclasses import dataclass

from config import settings

logger = logging.getLogger(__name__)

@dataclass
class TranscriptionResult:
    text: str
    language: str
    confidence: float
    is_final: bool = False

class STTService:
    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(STTService, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._initialized:
            self.model = None
            self.executor = ThreadPoolExecutor(max_workers=4)
            self._initialized = True
            self.model_lock = asyncio.Lock()
            self._load_model()

    def _load_model(self):
        """Charge le modèle Whisper de manière optimisée"""
        try:
            # Utilisation de fp16 pour accélérer l'inférence sur GPU
            self.model = whisper.load_model(
                "small",  # Bon compromis entre vitesse et précision
                device="cuda" if torch.cuda.is_available() else "cpu",
                download_root=str(Path("./models"))
            )
            logger.info("Modèle Whisper chargé avec succès")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle Whisper: {e}")
            raise

    async def transcribe_audio(
        self, 
        audio_data: bytes,
        sample_rate: int = 16000,
        language: str = "fr",
        task: str = "transcribe"
    ) -> TranscriptionResult:
        """
        Transcrit l'audio en texte de manière asynchrone
        
        Args:
            audio_data: Données audio brutes en bytes
            sample_rate: Taux d'échantillonnage (Hz)
            language: Code langue (fr, de, en, etc.)
            task: 'transcribe' ou 'translate'
            
        Returns:
            TranscriptionResult: Résultat de la transcription
        """
        if not self.model:
            self._load_model()
            
        loop = asyncio.get_event_loop()
        
        try:
            # Délègue le traitement lourd à un thread séparé
            result = await loop.run_in_executor(
                self.executor,
                self._transcribe,
                audio_data,
                sample_rate,
                language,
                task
            )
            return result
            
        except Exception as e:
            logger.error(f"Erreur lors de la transcription: {e}")
            raise

    def _transcribe(
        self,
        audio_data: bytes,
        sample_rate: int,
        language: str,
        task: str
    ) -> TranscriptionResult:
        """Fonction de transcription synchrone exécutée dans un thread séparé"""
        try:
            # Convertit les bytes en numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Options de transcription
            options = {
                "language": language,
                "task": task,
                "fp16": torch.cuda.is_available(),
                "temperature": 0,  # Moins créatif, plus précis
                "best_of": 1,      # Plus rapide
                "beam_size": 5,     # Bon compromis vitesse/précision
            }
            
            # Transcription avec Whisper
            result = self.model.transcribe(
                audio_np,
                **options
            )
            
            return TranscriptionResult(
                text=result["text"].strip(),
                language=result["language"],
                confidence=float(np.mean([s["avg_logprob"] for s in result["segments"]]))
            )
            
        except Exception as e:
            logger.error(f"Erreur dans _transcribe: {e}")
            raise

    async def detect_language(self, audio_data: bytes, sample_rate: int = 16000) -> str:
        """Détecte la langue parlée dans l'audio"""
        if not self.model:
            self._load_model()
            
        try:
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Utilise une fenêtre plus courte pour la détection de langue
            audio_np = audio_np[:sample_rate * 3]  # Premières 3 secondes
            
            # Détection de la langue
            _, probs = self.model.detect_language(audio_np)
            detected_lang = max(probs, key=probs.get)
            
            logger.info(f"Langue détectée: {detected_lang} (confiance: {probs[detected_lang]:.2f})")
            return detected_lang
            
        except Exception as e:
            logger.error(f"Erreur lors de la détection de langue: {e}")
            return "fr"  # Par défaut au français en cas d'erreur

    def __del__(self):
        """Nettoyage des ressources"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)

# Singleton pour le service STT
stt_service = STTService()
