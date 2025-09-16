import logging
import asyncio
import json
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
from pathlib import Path
import numpy as np
from typing import Dict, Optional

from config import settings
from models.schemas import AudioChunk, TranslationRequest, WebSocketMessage, Language
from websocket_manager import ConnectionManager
from services.stt_service import stt_service
from services.translation_service import translation_service
from services.tts_service import tts_service

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="API de traduction vocale en temps réel"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Gestionnaire de connexions WebSocket
manager = ConnectionManager()

# État de l'application
class AppState:
    def __init__(self):
        self.sessions: Dict[str, Dict] = {}
        self.audio_buffers: Dict[str, bytes] = {}
        self.last_activity: Dict[str, float] = {}
        self.lock = asyncio.Lock()

app_state = AppState()

# Tâche de nettoyage des sessions inactives
async def cleanup_inactive_sessions():
    while True:
        try:
            current_time = time.time()
            inactive_timeout = 3600  # 1 heure d'inactivité
            
            async with app_state.lock:
                # Identifier les sessions inactives
                inactive_sessions = [
                    session_id for session_id, last_active in app_state.last_activity.items()
                    if current_time - last_active > inactive_timeout
                ]
                
                # Nettoyer les sessions inactives
                for session_id in inactive_sessions:
                    if session_id in app_state.sessions:
                        del app_state.sessions[session_id]
                    if session_id in app_state.audio_buffers:
                        del app_state.audio_buffers[session_id]
                    if session_id in app_state.last_activity:
                        del app_state.last_activity[session_id]
                    logger.info(f"Session nettoyée: {session_id}")
            
            await asyncio.sleep(300)  # Vérifier toutes les 5 minutes
            
        except Exception as e:
            logger.error(f"Erreur lors du nettoyage des sessions: {e}")
            await asyncio.sleep(60)  # En cas d'erreur, attendre 1 minute avant de réessayer

# Démarrer la tâche de nettoyage au démarrage de l'application
@app.on_event("startup")
async def startup_event():
    asyncio.create_task(cleanup_inactive_sessions())

# Routes API
@app.get("/")
async def root():
    return {
        "message": "Bienvenue sur l'API de traduction vocale",
        "version": settings.VERSION,
        "status": "en cours d'exécution"
    }

# Gestion des WebSockets
@app.websocket("/ws/translate")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = str(id(websocket))
    session_id = None
    
    try:
        # Attendre les informations de session du client
        init_data = await websocket.receive_json()
        
        if "session_id" not in init_data or "source_language" not in init_data or "target_language" not in init_data:
            await websocket.close(code=1008, reason="Données d'initialisation manquantes")
            return
            
        session_id = init_data["session_id"]
        source_lang = init_data["source_language"]
        target_lang = init_data["target_language"]
        
        # Initialiser la session
        async with app_state.lock:
            if session_id not in app_state.sessions:
                app_state.sessions[session_id] = {
                    "clients": {},
                    "source_language": source_lang,
                    "target_language": target_lang,
                    "created_at": time.time()
                }
                app_state.audio_buffers[session_id] = b""
            
            # Ajouter le client à la session
            app_state.sessions[session_id]["clients"][client_id] = {
                "websocket": websocket,
                "source_language": source_lang,
                "target_language": target_lang
            }
            app_state.last_activity[session_id] = time.time()
        
        await manager.join_room(client_id, session_id)
        
        # Boucle principale de traitement des messages
        while True:
            try:
                # Recevoir les données audio du client
                data = await websocket.receive_bytes()
                
                # Mettre à jour le timestamp d'activité
                app_state.last_activity[session_id] = time.time()
                
                # Traiter l'audio
                await process_audio_chunk(
                    session_id=session_id,
                    client_id=client_id,
                    audio_data=data,
                    source_lang=source_lang,
                    target_lang=target_lang
                )
                
            except WebSocketDisconnect:
                logger.info(f"Client déconnecté: {client_id}")
                break
                
            except Exception as e:
                logger.error(f"Erreur de traitement: {e}")
                await websocket.send_json({
                    "type": "error",
                    "message": str(e)
                })
                
    except Exception as e:
        logger.error(f"Erreur de connexion WebSocket: {e}")
        
    finally:
        # Nettoyage lors de la déconnexion
        if session_id:
            await manager.leave_room(client_id, session_id)
            async with app_state.lock:
                if session_id in app_state.sessions and client_id in app_state.sessions[session_id]["clients"]:
                    del app_state.sessions[session_id]["clients"][client_id]
                    
                    # Si plus de clients dans la session, nettoyer
                    if not app_state.sessions[session_id]["clients"]:
                        if session_id in app_state.audio_buffers:
                            del app_state.audio_buffers[session_id]

async def process_audio_chunk(session_id: str, client_id: str, audio_data: bytes, source_lang: str, target_lang: str):
    """Traite un chunk audio et renvoie la traduction"""
    try:
        # Mettre en cache l'audio
        async with app_state.lock:
            if session_id not in app_state.audio_buffers:
                app_state.audio_buffers[session_id] = b""
            app_state.audio_buffers[session_id] += audio_data
            
            # Limiter la taille du buffer audio pour éviter les fuites de mémoire
            if len(app_state.audio_buffers[session_id]) > 10 * 1024 * 1024:  # 10 MB max
                app_state.audio_buffers[session_id] = app_state.audio_buffers[session_id][-5*1024*1024:]  # Garder les derniers 5MB
        
        # Transcription avec Whisper
        transcription = await stt_service.transcribe_audio(
            audio_data=audio_data,
            sample_rate=settings.SAMPLE_RATE,
            language=source_lang
        )
        
        if not transcription.text.strip():
            return  # Ignorer les segments vides
        
        logger.info(f"Transcription: {transcription.text}")
        
        # Envoyer la transcription au client
        await manager.send_personal_message(client_id, {
            "type": "transcription",
            "text": transcription.text,
            "language": source_lang,
            "timestamp": time.time()
        })
        
        # Traduction
        translated_text = await translation_service.translate(
            text=transcription.text,
            source_language=Language(source_lang),
            target_language=Language(target_lang)
        )
        
        logger.info(f"Traduction: {translated_text}")
        
        # Synthèse vocale
        tts_audio, _ = await tts_service.text_to_speech(
            text=translated_text,
            language=target_lang,
            gender="male"  # Ou déterminer le genre en fonction de l'utilisateur
        )
        
        # Envoyer la traduction audio au client
        await manager.send_personal_message(client_id, {
            "type": "translation_audio",
            "audio_data": tts_audio.hex(),  # Convertir en hex pour le JSON
            "format": "mp3",
            "text": translated_text,
            "language": target_lang,
            "timestamp": time.time()
        })
        
    except Exception as e:
        logger.error(f"Erreur lors du traitement audio: {e}")
        raise

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.WS_HOST,
        port=settings.WS_PORT,
        reload=True,
        workers=4
    )
