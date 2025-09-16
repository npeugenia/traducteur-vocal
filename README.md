# Traducteur Vocal Temps Réel

Application de traduction vocale en temps réel pour conversations commerciales entre le français et l'allemand.

## 🚀 Fonctionnalités

- Reconnaissance vocale en temps réel avec Whisper
- Traduction automatique via Perplexity API
- Synthèse vocale avec ElevenLabs
- Communication WebSocket pour une latence minimale
- Gestion des salles de conversation privées
- Support multilingue (FR, DE, EN)

## 🛠 Installation

1. Cloner le dépôt :
   ```bash
   git clone [URL_DU_REPO]
   cd traducteur-vocal
   ```

2. Créer un environnement virtuel :
   ```bash
   python -m venv venv
   source venv/bin/activate  # Sur Windows: .\venv\Scripts\activate
   ```

3. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

4. Configurer les variables d'environnement :
   Créer un fichier `.env` à la racine du projet :
   ```
   PERPLEXITY_API_KEY=votre_cle_api
   ELEVENLABS_API_KEY=votre_cle_api
   ```

## 🚀 Lancement

1. Démarrer le serveur backend :
   ```bash
   cd backend
   uvicorn main:app --reload
   ```

2. Le serveur sera accessible sur `http://localhost:8000`

## 📚 Documentation API

La documentation interactive est disponible à l'adresse :
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 📁 Structure du projet

```
traducteur-vocal/
├── backend/               # Code source du backend
│   ├── services/         # Services métier
│   ├── models/           # Modèles de données
│   ├── utils/            # Utilitaires
│   ├── main.py           # Point d'entrée FastAPI
│   └── config.py         # Configuration
├── frontend/             # Interface utilisateur
└── requirements.txt      # Dépendances Python
```

## 📝 Licence

Ce projet est sous licence MIT.
