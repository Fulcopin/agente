# CopayBot 🏥 — Estimador Agéntico de Copago Médico

Agente conversacional que ayuda al paciente a entender su cobertura **antes** de atenderse.  
El paciente describe sus síntomas, el agente deduce la especialidad, cruza los datos con su plan de seguro y muestra exactamente **cuánto pagar y en qué hospital de la red**.

---

## Arquitectura

```
┌─────────────┐   HTTP POST /chat   ┌──────────────────────────────┐
│  Frontend   │ ─────────────────▶ │        FastAPI (app.py)       │
│ (index.html)│ ◀───────────────── │                               │
└─────────────┘                    │  ┌────────────┐               │
                                   │  │ CopayAgent │               │
                                   │  │ (agent.py) │               │
                                   │  └─────┬──────┘               │
                                   │        │                       │
                              RAG  │  ┌─────▼──────┐               │
                          TF-IDF   │  │ RAGEngine  │◀── datos_seguro│
                          numpy    │  │(rag_engine)│    .json       │
                                   │  └─────┬──────┘               │
                                   │        │ context               │
                           GitHub  │  ┌─────▼──────┐               │
                            Models │  │  OpenAI    │               │
                              API  │  │  SDK       │               │
                                   │  └─────┬──────┘               │
                             Tool  │  ┌─────▼──────┐               │
                           Calls   │  │  tools.py  │               │
                                   │  │calcular_   │               │
                                   │  │copago      │               │
                                   │  └────────────┘               │
                                   └──────────────────────────────┘
```

### Flujo agéntico completo

1. **Usuario** escribe: *"Tengo Plan Oro, me duele el estómago y tengo náuseas"*
2. **RAG** recupera fragmentos relevantes de hospitales, planes y síntomas del JSON
3. El **LLM** (gpt-4o-mini vía GitHub Models) decide llamar `obtener_especialidad_por_sintoma("dolor de estómago, náuseas")`
4. Herramienta responde: `{"especialidad": "Gastroenterologia"}`
5. LLM llama `calcular_copago("Gastroenterologia", "Plan_Oro")`
6. Herramienta recorre hospitales, aplica la cobertura del 80% y devuelve tabla ordenada
7. **LLM** formatea la respuesta final natural para el paciente

---

## Requisitos

- Python 3.11+
- Una cuenta en GitHub (para el token gratuito de GitHub Models)

---

## Configuración local

```bash
# 1. Clonar y entrar al proyecto
git clone https://github.com/TU_USUARIO/copaybot.git
cd copaybot

# 2. Crear entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar el token de GitHub
copy .env.example .env
# Edita .env y pega tu token:
# GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx

# 5. Iniciar el servidor
python app.py
```

Abre **http://localhost:8000** en tu navegador.

### Obtener el GITHUB_TOKEN

1. Ve a [github.com/settings/tokens](https://github.com/settings/tokens)
2. Click **Generate new token (classic)**
3. Nombre: `CopayBot`, sin permisos adicionales necesarios
4. Copia el token y pégalo en tu `.env`

---

## Despliegue público

### Opción A — Railway (recomendado, gratis)

1. Sube tu repo a GitHub (asegúrate de NO subir `.env`)
2. Ve a [railway.app](https://railway.app) → **New Project → Deploy from GitHub**
3. Selecciona el repo, en **Variables** agrega:
   - `GITHUB_TOKEN` = tu token
   - `GITHUB_MODEL` = `gpt-4o-mini`
4. En **Settings** agrega el comando de inicio: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Railway generará una URL pública automáticamente ✅

### Opción B — Render

1. Nuevo **Web Service** desde tu repo en GitHub
2. Runtime: **Python 3**
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Variables de entorno: `GITHUB_TOKEN` y `GITHUB_MODEL`

### Opción C — GitHub Codespaces (demo rápida)

```bash
# Desde el Codespace
pip install -r requirements.txt
cp .env.example .env && nano .env  # pega tu token
python app.py
# Codespaces abrirá un puerto público automáticamente
```

---

## Datos mock (`data/datos_seguro.json`)

| Entidad | Contenido |
|---------|-----------|
| **hospitales** | 4 hospitales con especialidades y costo de consulta |
| **planes** | Plan_Oro (80%), Plan_Plata (60%), Plan_Bronce (40%) |
| **sintomas** | ~35 síntomas mapeados a especialidades |

Para ampliar la red, simplemente edita el JSON — no hace falta tocar el código.

---

## Estructura del proyecto

```
copaybot/
├── app.py                  # FastAPI — punto de entrada
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   └── datos_seguro.json   # Base de datos mock
├── src/
│   ├── agent.py            # Agente LLM con function calling
│   ├── rag_engine.py       # Motor RAG (TF-IDF + coseno, numpy)
│   └── tools.py            # Herramientas: calcular_copago, mapeo síntomas
└── static/
    └── index.html          # Interfaz de chat (HTML/CSS/JS puro)
```

---

## Licencia

MIT — úsalo y adáptalo libremente.
