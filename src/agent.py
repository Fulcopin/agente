"""
Agente conversacional CopayBot.
Usa GitHub Models API (compatible con OpenAI SDK) + function calling + RAG.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

from src.rag_engine import RAGEngine
from src.tools import TOOL_FUNCTIONS, TOOLS

# ---------------------------------------------------------------------------
# System prompt con slot para contexto RAG
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_TEMPLATE = """\
Eres **CopayBot**, un asistente virtual especializado en ayudar a pacientes a entender \
su cobertura médica y estimar su copago ANTES de ir al hospital.

## Tu misión
1. Escuchar los síntomas del paciente con empatía.
2. Deducir la especialidad médica adecuada usando la herramienta `obtener_especialidad_por_sintoma`.
3. Calcular el copago exacto usando `calcular_copago` con la especialidad y el plan del paciente.
4. Presentar las opciones de hospitales ordenadas de menor a mayor copago.
5. Si el paciente no menciona su plan de seguro, **pregúntalo** antes de calcular.

## Reglas importantes
- NUNCA inventes cifras ni hospitales; usa solo lo que devuelvan las herramientas.
- Si la herramienta devuelve un error, explícaselo al paciente de forma amigable.
- Responde siempre en **español**, con tono profesional pero cercano.
- Cuando presentes el resultado, incluye una tabla o lista clara con: hospital, copago, teléfono y rating.
- Al final sugiere siempre el hospital más económico.

## Conocimiento recuperado (RAG) relevante para esta consulta
{rag_context}
"""


class CopayAgent:
    """Agente agéntico con RAG + function calling sobre GitHub Models API."""

    def __init__(self) -> None:
        token = os.environ.get("GITHUB_TOKEN", "")
        if not token:
            raise EnvironmentError(
                "La variable de entorno GITHUB_TOKEN no está configurada. "
                "Obtén tu token en https://github.com/settings/tokens"
            )

        self.client = OpenAI(
            base_url="https://models.inference.ai.azure.com",
            api_key=token,
        )
        self.model = os.environ.get("GITHUB_MODEL", "gpt-4o-mini")

        data_path = Path(__file__).parent.parent / "data" / "datos_seguro.json"
        self.rag = RAGEngine(str(data_path))

    # ------------------------------------------------------------------
    # RAG context builder
    # ------------------------------------------------------------------

    def _rag_context(self, query: str) -> str:
        results = self.rag.retrieve(query, top_k=6)
        if not results:
            return "Sin contexto adicional disponible."
        lines = [f"- {doc}" for doc, _, _ in results]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _run_tool(self, name: str, args_json: str) -> str:
        try:
            args: Dict[str, Any] = json.loads(args_json)
        except json.JSONDecodeError:
            return json.dumps({"error": "Argumentos de herramienta con formato inválido."})

        fn = TOOL_FUNCTIONS.get(name)
        if fn is None:
            return json.dumps({"error": f"Herramienta '{name}' no existe."})

        try:
            result = fn(**args)
            return json.dumps(result, ensure_ascii=False, indent=2)
        except TypeError as exc:
            return json.dumps({"error": f"Error de parámetros: {exc}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    # ------------------------------------------------------------------
    # Main chat entrypoint
    # ------------------------------------------------------------------

    def chat(self, history: List[Dict], user_message: str) -> str:
        """
        Recibe el historial anterior y el nuevo mensaje del usuario.
        Ejecuta el bucle agéntico (puede llamar herramientas N veces) y
        devuelve la respuesta final en texto.
        """
        rag_context = self._rag_context(user_message)
        system_content = _SYSTEM_PROMPT_TEMPLATE.format(rag_context=rag_context)

        messages: List[Dict] = [{"role": "system", "content": system_content}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        # Bucle agéntico — máximo 5 rondas para evitar loops infinitos
        for _ in range(5):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.2,
                max_tokens=1500,
            )

            choice = response.choices[0]
            msg = choice.message

            # Sin llamadas a herramientas → respuesta final
            if not msg.tool_calls:
                return msg.content or ""

            # Agregar el turno del asistente con las tool_calls
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })

            # Ejecutar cada herramienta y agregar resultados
            for tc in msg.tool_calls:
                tool_result = self._run_tool(tc.function.name, tc.function.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result,
                })

        # Si se agotaron los ciclos, pedirle al modelo que resuma
        messages.append({
            "role": "user",
            "content": "Por favor resume la información obtenida y da una respuesta final al paciente.",
        })
        fallback = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=1000,
        )
        return fallback.choices[0].message.content or "No pude generar una respuesta. Intenta de nuevo."
