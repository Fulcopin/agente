"""
RAG Engine — TF-IDF sobre numpy (sin dependencias pesadas de ML).
Indexa hospitales, planes y síntomas del JSON de datos y devuelve
los fragmentos más relevantes para enriquecer el prompt del LLM.
"""

import json
import re
import numpy as np
from pathlib import Path
from typing import List, Tuple


Document = Tuple[str, dict, float]  # (texto, metadato, score)


class RAGEngine:
    """Motor RAG basado en TF-IDF + coseno sobre numpy."""

    def __init__(self, data_path: str):
        self.documents: List[str] = []
        self.metadata: List[dict] = []
        self.tfidf_matrix: np.ndarray = None
        self._idf: np.ndarray = None
        self.vocabulary: dict = {}

        self._load_and_index(data_path)

    # ------------------------------------------------------------------
    # Carga e indexación
    # ------------------------------------------------------------------

    def _load_and_index(self, data_path: str) -> None:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 1. Documentos de hospitales/especialidades
        for hospital, info in data["hospitales"].items():
            for especialidad, detalles in info["especialidades"].items():
                text = (
                    f"Hospital {hospital} ofrece {especialidad}. "
                    f"Costo de consulta {detalles['costo_consulta']} pesos. "
                    f"Dirección {info['direccion']}. "
                    f"Teléfono {info['telefono']}. "
                    f"Calificación {info['rating']} de 5."
                )
                self.documents.append(text)
                self.metadata.append({
                    "tipo": "hospital",
                    "hospital": hospital,
                    "especialidad": especialidad,
                    "costo": detalles["costo_consulta"],
                })

        # 2. Documentos de planes
        for plan, info in data["planes"].items():
            text = (
                f"Plan de seguro {plan}. "
                f"Cobertura del {int(info['cobertura'] * 100)} por ciento. "
                f"{info['descripcion']}. "
                f"Especialidades cubiertas: {', '.join(info['especialidades_cubiertas'])}. "
                f"Deducible anual {info['deducible_anual']} pesos."
            )
            self.documents.append(text)
            self.metadata.append({"tipo": "plan", "plan": plan})

        # 3. Documentos de síntomas
        for sintoma, especialidad in data["sintomas"].items():
            text = (
                f"Síntoma {sintoma} corresponde a la especialidad médica {especialidad}. "
                f"El paciente con {sintoma} debe consultar {especialidad}."
            )
            self.documents.append(text)
            self.metadata.append({
                "tipo": "sintoma",
                "sintoma": sintoma,
                "especialidad": especialidad,
            })

        self._build_tfidf()

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Minúsculas + quitar acentos."""
        replacements = str.maketrans(
            "áéíóúüñÁÉÍÓÚÜÑ",
            "aeiouunAEIOUUN",
        )
        return text.lower().translate(replacements)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", self._normalize_text(text))

    def _build_tfidf(self) -> None:
        tokenized = [self._tokenize(d) for d in self.documents]

        # Vocabulario
        vocab_set: set = set()
        for tokens in tokenized:
            vocab_set.update(tokens)
        self.vocabulary = {w: i for i, w in enumerate(sorted(vocab_set))}
        V = len(self.vocabulary)
        N = len(self.documents)

        # Frecuencia de documentos por término
        df = np.zeros(V, dtype=np.float32)
        for tokens in tokenized:
            for t in set(tokens):
                if t in self.vocabulary:
                    df[self.vocabulary[t]] += 1

        # IDF suavizado
        self._idf = np.log((N + 1) / (df + 1)).astype(np.float32) + 1.0

        # Matriz TF-IDF (N × V)
        matrix = np.zeros((N, V), dtype=np.float32)
        for i, tokens in enumerate(tokenized):
            if not tokens:
                continue
            freq: dict = {}
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
            for t, cnt in freq.items():
                if t in self.vocabulary:
                    j = self.vocabulary[t]
                    matrix[i, j] = (cnt / len(tokens)) * self._idf[j]

        # Normalizar filas (coseno)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = matrix / norms

    # ------------------------------------------------------------------
    # Recuperación
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 6) -> List[Document]:
        """Devuelve los documentos más similares a la consulta."""
        tokens = self._tokenize(query)
        V = len(self.vocabulary)
        q_vec = np.zeros(V, dtype=np.float32)

        for t in tokens:
            if t in self.vocabulary:
                q_vec[self.vocabulary[t]] += 1.0

        if q_vec.sum() == 0:
            return []

        q_vec = q_vec * self._idf
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec /= norm

        scores = self.tfidf_matrix @ q_vec
        top_idx = np.argsort(scores)[::-1][:top_k]

        results: List[Document] = []
        for idx in top_idx:
            if scores[idx] > 0.05:
                results.append((self.documents[idx], self.metadata[idx], float(scores[idx])))
        return results
