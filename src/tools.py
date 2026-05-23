"""
Herramientas (Tools) disponibles para el agente LLM.
Implementan la lógica de negocio: cálculo de copago y mapeo de síntomas.
"""

import json
from pathlib import Path
from typing import Any, Dict

_DATA: Dict | None = None


def _get_data() -> Dict:
    global _DATA
    if _DATA is None:
        path = Path(__file__).parent.parent / "data" / "datos_seguro.json"
        with open(path, "r", encoding="utf-8") as f:
            _DATA = json.load(f)
    return _DATA


def _match_key(key: str, mapping: Dict) -> str | None:
    """Búsqueda insensible a mayúsculas/acentos en un diccionario."""
    if key in mapping:
        return key
    for k in mapping:
        if k.lower() == key.lower():
            return k
    return None


# ---------------------------------------------------------------------------
# Tool 1: calcular_copago
# ---------------------------------------------------------------------------

def calcular_copago(especialidad: str, plan: str) -> Dict[str, Any]:
    """
    Calcula el copago exacto por hospital para una especialidad y plan dados.
    Devuelve la lista de hospitales de la red ordenada de menor a mayor copago.
    """
    data = _get_data()

    # Validar plan
    plan_key = _match_key(plan, data["planes"])
    if not plan_key:
        return {
            "error": f"Plan '{plan}' no reconocido.",
            "planes_disponibles": list(data["planes"].keys()),
        }
    plan_info = data["planes"][plan_key]
    cobertura = plan_info["cobertura"]

    # Validar que la especialidad está cubierta
    cubiertas = plan_info["especialidades_cubiertas"]
    esp_key = _match_key(especialidad, {e: e for e in cubiertas})
    if not esp_key:
        return {
            "error": (
                f"La especialidad '{especialidad}' NO está cubierta por el {plan_key}. "
                f"Este plan cubre: {', '.join(cubiertas)}."
            ),
            "sugerencia": "Considera consultar Medicina General (cubierta en todos los planes) o actualizar tu plan.",
        }

    # Buscar hospitales con esa especialidad
    opciones = []
    for hospital, h_info in data["hospitales"].items():
        h_esp_key = _match_key(esp_key, h_info["especialidades"])
        if not h_esp_key:
            continue
        costo_total = h_info["especialidades"][h_esp_key]["costo_consulta"]
        costo_cubierto = round(costo_total * cobertura, 2)
        copago = round(costo_total - costo_cubierto, 2)
        opciones.append({
            "hospital": hospital,
            "direccion": h_info["direccion"],
            "telefono": h_info["telefono"],
            "rating": h_info["rating"],
            "costo_total_consulta": costo_total,
            "cubre_el_seguro": costo_cubierto,
            "tu_copago": copago,
        })

    if not opciones:
        return {
            "error": f"Ningún hospital de la red ofrece {esp_key} actualmente.",
            "mensaje": "Consulta con tu aseguradora para opciones fuera de la red.",
        }

    opciones.sort(key=lambda x: x["tu_copago"])

    return {
        "especialidad": esp_key,
        "plan": plan_key,
        "cobertura_del_seguro": f"{int(cobertura * 100)}%",
        "opciones_hospitales": opciones,
        "hospital_recomendado": opciones[0]["hospital"],
        "copago_minimo": opciones[0]["tu_copago"],
    }


# ---------------------------------------------------------------------------
# Tool 2: obtener_especialidad_por_sintoma
# ---------------------------------------------------------------------------

def obtener_especialidad_por_sintoma(sintoma: str) -> Dict[str, str]:
    """
    Mapea la descripción de síntomas del paciente a la especialidad médica adecuada.
    """
    data = _get_data()
    sintoma_norm = sintoma.lower()

    # Coincidencia directa o por contenido
    for s, esp in data["sintomas"].items():
        if s in sintoma_norm or sintoma_norm in s:
            return {"especialidad": esp, "sintoma_mapeado": s}

    # Coincidencia por palabras clave (intersección de tokens)
    best_esp: str | None = None
    best_score = 0
    words_q = set(sintoma_norm.split())
    for s, esp in data["sintomas"].items():
        score = len(words_q & set(s.split()))
        if score > best_score:
            best_score = score
            best_esp = esp

    if best_esp and best_score > 0:
        return {"especialidad": best_esp, "sintoma_mapeado": sintoma}

    return {
        "especialidad": "Medicina General",
        "sintoma_mapeado": sintoma,
        "nota": "No se identificó especialidad específica; se recomienda Medicina General como primer contacto.",
    }


# ---------------------------------------------------------------------------
# Definiciones OpenAI-compatible para function calling
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calcular_copago",
            "description": (
                "Calcula el copago exacto que pagará el paciente en cada hospital de la red "
                "para una especialidad médica y plan de seguro específicos. "
                "Devuelve las opciones ordenadas de menor a mayor copago y señala la más económica."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "especialidad": {
                        "type": "string",
                        "description": (
                            "Especialidad médica requerida. Ejemplos: "
                            "'Gastroenterologia', 'Cardiologia', 'Neurologia', "
                            "'Pediatria', 'Dermatologia', 'Ortopedia', 'Medicina General'."
                        ),
                    },
                    "plan": {
                        "type": "string",
                        "description": (
                            "Nombre del plan de seguro del paciente. "
                            "Valores posibles: 'Plan_Oro', 'Plan_Plata', 'Plan_Bronce'."
                        ),
                    },
                },
                "required": ["especialidad", "plan"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "obtener_especialidad_por_sintoma",
            "description": (
                "Determina la especialidad médica más apropiada a partir de los síntomas "
                "descritos por el paciente. Útil cuando el paciente no sabe qué especialidad necesita."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sintoma": {
                        "type": "string",
                        "description": "Descripción libre de los síntomas del paciente.",
                    }
                },
                "required": ["sintoma"],
            },
        },
    },
]

# Mapa nombre → función para ejecución dinámica
TOOL_FUNCTIONS = {
    "calcular_copago": calcular_copago,
    "obtener_especialidad_por_sintoma": obtener_especialidad_por_sintoma,
}
