"""
Fase 3 (Parte 2): Extractor estructurado de señales hawkish/dovish del BCE
mediante la Gemini API (google-genai) con validación anti-alucinaciones y
guardado incremental idempotente en SQLite (data/radar.db).

Controles incorporados (sin cajas negras):
  - Structured Outputs con Pydantic (`response_schema`) y `temperature=0.0`.
  - Validación estricta en Python de `tone_score` (saltos de 0.25 en [-2.0, +2.0])
    y coherencia exacta entre `tone_score` y `tone_label`.
  - Verificación automática anti-alucinaciones: comprueba si cada cita de
    `evidence_quotes` aparece literalmente en el comunicado original (normalizando
    espacios, comillas y guiones tipográficos) y registra `quotes_verified_pct`.
  - Idempotencia y protección de cuota: salta reuniones ya guardadas (salvo
    `--force`), realiza COMMIT inmediato tras cada comunicado, espera entre
    llamadas (`--sleep`) y reintenta con exponential backoff ante errores 429/503.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, model_validator

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "radar.db"
STATEMENTS_DIR = ROOT_DIR / "data" / "raw" / "statements"
MANIFEST_PATH = STATEMENTS_DIR / "manifest.csv"

DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_THINKING_LEVEL = "MEDIUM"
VALID_THINKING_LEVELS = ("MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH")

SYSTEM_PROMPT = """Eres un analista senior de política monetaria y renta fija europea en una mesa institucional de macroeconomía. Tu tarea es analizar un *Monetary Policy Statement* oficial del Banco Central Europeo (en inglés) y extraer señales estructuradas rigurosas, sin relleno periodístico ni suposiciones externas al texto.

#### 1. Lupa de análisis (prioridades)
Evalúa el comunicado poniendo el foco en lo que mueve el mercado de tipos (Euríbor y curva europea):
- ***Forward guidance* y función de reacción:** qué señala el Consejo de Gobierno sobre próximas reuniones, condiciones para endurecer/relajar o grado de compromiso.
- **Inflación subyacente y presiones domésticas:** prioriza menciones a inflación de servicios, salarios, márgenes empresariales y expectativas de inflación por encima del ruido puntual de la inflación general (*headline*).
- **Transmisión monetaria y crédito:** condiciones de financiación bancaria, estándares de crédito y demanda de préstamos de familias y empresas.

#### 2. Regla crítica: separa la decisión del sesgo prospectivo
`tone_score` NO mide simplemente si hoy el BCE subió, mantuvo o recortó tipos; mide el **sesgo de la comunicación hacia futuras reuniones**.
- Un recorte de tipos acompañado de avisos sobre salarios persistentes, resistencia a comprometer más bajadas o insistencia en mantener tipos restrictivos puede ser un **recorte *hawkish*** (puntuación neutral o ligeramente positiva).
- Una pausa o subida acompañada de preocupación explícita por desaceleración o enfriamiento del crédito puede ser **pausa/subida *dovish*** (puntuación neutral o ligeramente negativa).

#### 3. Rúbrica anclada para `tone_score` (escala `-2.0` a `+2.0`, en saltos de `0.25`) y mapeo exacto a `tone_label`
- **`+2.0` (`Muy Hawkish`, rango `+1.25` a `+2.00`):** urgencia explícita por endurecer más la política monetaria; inflación subyacente/salarios claramente preocupantes; riesgos inflacionarios marcadamente al alza; compromiso firme de subir tipos o mantenerlos muy restrictivos durante un periodo prolongado.
- **`+1.0` (`Hawkish`, rango `+0.50` a `+1.00`):** sesgo restrictivo claro o alerta frente a recortes prematuros; riesgos de inflación sesgados al alza o persistencia en servicios/salarios, aunque sin señal de subidas agresivas inmediatas.
- **`0.0` (`Neutral`, rango `-0.25` a `+0.25`):** enfoque estrictamente *data-dependent* y *meeting-by-meeting* sin precompromiso direccional; riesgos de inflación y crecimiento equilibrados o contrapuestos.
- **`-1.0` (`Dovish`, rango `-1.00` a `-0.50`):** apertura clara a relajar condiciones o continuar recortando; confianza creciente en la convergencia al 2 % acompañada de preocupación por debilidad del crecimiento o restricción excesiva del crédito.
- **`-2.0` (`Muy Dovish`, rango `-2.00` a `-1.25`):** compromiso explícito con estímulos monetarios, recortes decididos o compras de activos ante riesgo claro de desinflación por debajo del 2 % o frenazo económico severo.

#### 4. Reglas estrictas para cada campo de salida
- **`tone_label`:** debe coincidir exactamente con el rango numérico de `tone_score` definido arriba.
- **`evidence_quotes`:** exactamente 2 o 3 fragmentos **copiados palabra por palabra en inglés** del texto recibido (sin parafrasear, sin traducir y sin usar puntos suspensivos `[...]` en medio de una cita) que justifiquen `tone_score`.
- **`key_drivers`:** 3 viñetas cortas en español, concretas y sin obviedades (factores de inflación, actividad/salarios o crédito que explican el tono).
- **`executive_summary_es`:** exactamente **3 frases densas y directas en español**, sin frases introductorias vacías tipo *"El Consejo de Gobierno decidió..."*:
  1. **Frase 1:** Postura real y sesgo prospectivo del Consejo (distinguiendo decisión de señal futura si procede).
  2. **Frase 2:** Variable o riesgo dominante que manda hoy en la función de reacción del BCE.
  3. **Frase 3:** Lectura práctica para el mercado monetario (presión esperada sobre el Euríbor y condiciones de financiación/crédito)."""


ToneLabel = Literal["Muy Dovish", "Dovish", "Neutral", "Hawkish", "Muy Hawkish"]
RiskDirection = Literal["Al alza", "Equilibrado", "A la baja"]
CreditTone = Literal["Restrictivo", "Neutral", "Favorable", "No mencionado"]


def expected_tone_label(score: float) -> ToneLabel:
    """Devuelve la etiqueta obligatoria para un `tone_score` según la rúbrica oficial."""
    if score >= 1.25:
        return "Muy Hawkish"
    if score >= 0.50:
        return "Hawkish"
    if score >= -0.25:
        return "Neutral"
    if score >= -1.00:
        return "Dovish"
    return "Muy Dovish"


class EcbSignalExtraction(BaseModel):
    """Esquema estructurado estricto (Structured Output) para Gemini API."""

    tone_score: float = Field(
        ...,
        ge=-2.0,
        le=2.0,
        description="Puntuación numérica entre -2.0 y +2.0 en saltos exactos de 0.25.",
    )
    tone_label: ToneLabel = Field(
        ...,
        description="Etiqueta exactamente coherente con el rango numérico de tone_score.",
    )
    inflation_risk: RiskDirection = Field(
        ...,
        description="Balance de riesgos percibido por el BCE para la inflación.",
    )
    growth_risk: RiskDirection = Field(
        ...,
        description="Balance de riesgos percibido por el BCE para el crecimiento económico.",
    )
    credit_financing_tone: CreditTone = Field(
        ...,
        description="Tono sobre condiciones financieras, transmisión bancaria y crédito.",
    )
    key_drivers: list[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactamente 3 argumentos breves y concretos en español.",
    )
    evidence_quotes: list[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        description=(
            "Exactamente 2 o 3 citas literales copiadas palabra por palabra en inglés "
            "del comunicado original, sin parafrasear ni usar [...]."
        ),
    )
    executive_summary_es: str = Field(
        ...,
        min_length=40,
        description="Resumen ejecutivo de exactamente 3 frases densas en español.",
    )

    @model_validator(mode="after")
    def validate_economic_consistency(self) -> "EcbSignalExtraction":
        # 1. Comprobar salto exacto de 0.25
        if abs(self.tone_score * 4 - round(self.tone_score * 4)) > 1e-9:
            raise ValueError(
                f"tone_score={self.tone_score} no es múltiplo exacto de 0.25."
            )
        # Normalizar precisión decimal exacta (evitar artefactos binarios)
        self.tone_score = round(self.tone_score * 4) / 4.0

        # 2. Comprobar coherencia estricta entre tone_score y tone_label
        exp_label = expected_tone_label(self.tone_score)
        if self.tone_label != exp_label:
            raise ValueError(
                f"Incoherencia entre tone_score={self.tone_score:+.2f} "
                f"(esperaba '{exp_label}') y tone_label='{self.tone_label}'."
            )

        # 3. Verificar que no haya elementos vacíos en listas
        self.key_drivers = [d.strip() for d in self.key_drivers if d.strip()]
        if len(self.key_drivers) != 3:
            raise ValueError(
                f"key_drivers debe contener exactamente 3 elementos no vacíos (recibidos: {len(self.key_drivers)})."
            )

        self.evidence_quotes = [q.strip() for q in self.evidence_quotes if q.strip()]
        if not (2 <= len(self.evidence_quotes) <= 3):
            raise ValueError(
                f"evidence_quotes debe contener 2 o 3 citas no vacías (recibidas: {len(self.evidence_quotes)})."
            )

        self.executive_summary_es = re.sub(r"\s+", " ", self.executive_summary_es).strip()
        return self


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS ecb_statements_signals (
    meeting_date          TEXT PRIMARY KEY,
    year_month            TEXT NOT NULL UNIQUE,
    title                 TEXT NOT NULL,
    url                   TEXT NOT NULL,
    word_count            INTEGER NOT NULL CHECK (word_count > 0),

    tone_score            REAL NOT NULL CHECK (
                              tone_score >= -2.0 AND tone_score <= 2.0
                              AND ABS(tone_score * 4 - ROUND(tone_score * 4)) < 1e-9
                          ),
    tone_label            TEXT NOT NULL CHECK (
                              tone_label IN ('Muy Dovish', 'Dovish', 'Neutral', 'Hawkish', 'Muy Hawkish')
                          ),
    inflation_risk        TEXT NOT NULL CHECK (
                              inflation_risk IN ('Al alza', 'Equilibrado', 'A la baja')
                          ),
    growth_risk           TEXT NOT NULL CHECK (
                              growth_risk IN ('Al alza', 'Equilibrado', 'A la baja')
                          ),
    credit_financing_tone TEXT NOT NULL CHECK (
                              credit_financing_tone IN ('Restrictivo', 'Neutral', 'Favorable', 'No mencionado')
                          ),
    key_drivers_json      TEXT NOT NULL,
    evidence_quotes_json  TEXT NOT NULL,
    executive_summary_es  TEXT NOT NULL,

    quotes_total          INTEGER NOT NULL CHECK (quotes_total >= 0),
    quotes_verified       INTEGER NOT NULL CHECK (quotes_verified >= 0 AND quotes_verified <= quotes_total),
    quotes_verified_pct   REAL NOT NULL CHECK (quotes_verified_pct >= 0.0 AND quotes_verified_pct <= 100.0),
    model_name            TEXT NOT NULL,
    prompt_tokens         INTEGER,
    thoughts_tokens       INTEGER,
    output_tokens         INTEGER,
    total_tokens          INTEGER,
    processed_at          TEXT NOT NULL
);
"""


def normalize_for_quote_match(text: str) -> str:
    """
    Normaliza tipografía y espaciado para comprobar si una cita existe de forma
    literal en el comunicado original sin falsos negativos por comillas curvas.
    """
    norm = unicodedata.normalize("NFKC", text)
    # Comillas simples y dobles tipográficas -> ASCII estándar
    norm = re.sub(r"[‘’‚‛`´]", "'", norm)
    norm = re.sub(r"[“”„‟«»]", '"', norm)
    # Guiones tipográficos -> guion estándar
    norm = re.sub(r"[–—−]", "-", norm)
    # Espacios múltiples y saltos de línea -> un solo espacio
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def verify_quotes(
    quotes: list[str], source_text: str
) -> tuple[int, int, float, list[tuple[str, bool]]]:
    """
    Control anti-alucinaciones: verifica cada cita como subcadena exacta del
    texto oficial normalizado.
    """
    norm_source = normalize_for_quote_match(source_text)
    details: list[tuple[str, bool]] = []
    verified = 0

    for raw_quote in quotes:
        norm_q = normalize_for_quote_match(raw_quote)
        # Si el modelo envolvió la cita en comillas externas, las retiramos
        if len(norm_q) >= 2 and (
            (norm_q[0] == '"' and norm_q[-1] == '"')
            or (norm_q[0] == "'" and norm_q[-1] == "'")
        ):
            norm_q = norm_q[1:-1].strip()

        found = bool(norm_q) and (norm_q in norm_source)
        if found:
            verified += 1
        details.append((raw_quote, found))

    total = len(quotes)
    pct = round(100.0 * verified / total, 2) if total > 0 else 0.0
    return total, verified, pct, details


def load_manifest() -> list[dict[str, str]]:
    """Carga data/raw/statements/manifest.csv generado por fetch_ecb_statements.py."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"No existe {MANIFEST_PATH}. Ejecuta primero src/fetch_ecb_statements.py."
        )
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"El manifiesto {MANIFEST_PATH} está vacío.")
    return rows


class DailyQuotaExceededError(RuntimeError):
    """Error lanzado al detectar un 429 por cuota diaria (PerDay) en la API."""

    def __init__(self, message: str, retry_hint: str | None = None) -> None:
        super().__init__(message)
        self.retry_hint = retry_hint


def is_daily_quota_error(exc: Exception) -> bool:
    """Detecta un 429 RESOURCE_EXHAUSTED por límite diario (PerDay), no reintentable en minutos."""
    msg = str(exc).upper()
    code = getattr(exc, "code", None) if isinstance(exc, genai_errors.APIError) else None
    is_429 = code == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg
    if not is_429:
        return False
    return any(
        marker in msg
        for marker in ("PERDAY", "PER DAY", "REQUESTS PER DAY", "DAILY LIMIT")
    )


def extract_retry_hint(exc: Exception) -> str | None:
    """Extrae el tiempo de espera sugerido por la API si viene en el mensaje 429."""
    raw = str(exc)
    m_human = re.search(r"Please retry in\s+([0-9hms\.]+)", raw, re.IGNORECASE)
    if m_human:
        return m_human.group(1).rstrip(".")
    m_delay = re.search(r"retryDelay['\"]?\s*:\s*['\"]([^'\"]+)['\"]", raw, re.IGNORECASE)
    if m_delay:
        return m_delay.group(1)
    return None


def is_retryable_api_error(exc: Exception) -> bool:
    """Detecta errores 429 por minuto, 503 o fallos transitorios (excluye cuota diaria PerDay)."""
    if is_daily_quota_error(exc):
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "")).upper()
        msg = str(exc).upper()
        return (
            code in {429, 500, 502, 503, 504}
            or "RESOURCE_EXHAUSTED" in status
            or "UNAVAILABLE" in status
            or "429" in msg
            or "RATE" in msg
        )
    msg = str(exc).upper()
    return any(tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "TIMEOUT", "503", "UNAVAILABLE"))


def call_gemini_with_backoff(
    client: genai.Client,
    model_name: str,
    thinking_level: str,
    meeting_date: str,
    statement_text: str,
    max_retries: int,
) -> tuple[EcbSignalExtraction, dict[str, int | None]]:
    """
    Invoca Gemini API con Structured Outputs (Pydantic), temperature=0.0,
    ThinkingConfig explícito y reintentos con espera exponencial ante 429/503.
    """
    user_prompt = (
        f"Fecha de la reunión del Consejo de Gobierno del BCE: {meeting_date}\n"
        "A continuación tienes el texto íntegro del Monetary Policy Statement oficial "
        "(sin Q&A). Analízalo siguiendo estrictamente la rúbrica y las reglas de salida.\n\n"
        "--- INICIO DEL COMUNICADO OFICIAL ---\n"
        f"{statement_text.strip()}\n"
        "--- FIN DEL COMUNICADO OFICIAL ---"
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=EcbSignalExtraction,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[thinking_level]
        ),
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=config,
            )

            # Validar estrictamente con Pydantic (incluye salto 0.25 y coherencia tone_label)
            raw_json = response.text
            if not raw_json:
                raise ValueError("La respuesta de Gemini llegó vacía (response.text=None).")
            extracted = EcbSignalExtraction.model_validate_json(raw_json)

            usage = getattr(response, "usage_metadata", None)
            tokens: dict[str, int | None] = {
                "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
                "thoughts_tokens": getattr(usage, "thoughts_token_count", None) if usage else None,
                "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
                "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
            }
            return extracted, tokens

        except Exception as exc:
            if is_daily_quota_error(exc):
                raise DailyQuotaExceededError(
                    str(exc), retry_hint=extract_retry_hint(exc)
                ) from exc
            last_error = exc
            retryable = is_retryable_api_error(exc) or isinstance(exc, ValueError)
            if not retryable or attempt == max_retries:
                raise
            wait_sec = min(120, 8 * (2 ** (attempt - 1)))
            print(
                f"    [REINTENTO {attempt}/{max_retries}] Error ({type(exc).__name__}): {exc}\n"
                f"    Esperando {wait_sec}s (exponential backoff)...",
                flush=True,
            )
            time.sleep(wait_sec)

    raise RuntimeError(f"Error inesperado procesando {meeting_date}") from last_error


def save_signal_row(
    conn: sqlite3.Connection,
    entry: dict[str, str],
    extracted: EcbSignalExtraction,
    quotes_total: int,
    quotes_verified: int,
    quotes_verified_pct: float,
    model_name: str,
    tokens: dict[str, int | None],
) -> None:
    """Inserta o actualiza (si --force) una reunión y hace COMMIT inmediato."""
    processed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute(
        """
        INSERT INTO ecb_statements_signals (
            meeting_date, year_month, title, url, word_count,
            tone_score, tone_label, inflation_risk, growth_risk, credit_financing_tone,
            key_drivers_json, evidence_quotes_json, executive_summary_es,
            quotes_total, quotes_verified, quotes_verified_pct,
            model_name, prompt_tokens, thoughts_tokens, output_tokens, total_tokens,
            processed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(meeting_date) DO UPDATE SET
            year_month            = excluded.year_month,
            title                 = excluded.title,
            url                   = excluded.url,
            word_count            = excluded.word_count,
            tone_score            = excluded.tone_score,
            tone_label            = excluded.tone_label,
            inflation_risk        = excluded.inflation_risk,
            growth_risk           = excluded.growth_risk,
            credit_financing_tone = excluded.credit_financing_tone,
            key_drivers_json      = excluded.key_drivers_json,
            evidence_quotes_json  = excluded.evidence_quotes_json,
            executive_summary_es  = excluded.executive_summary_es,
            quotes_total          = excluded.quotes_total,
            quotes_verified       = excluded.quotes_verified,
            quotes_verified_pct   = excluded.quotes_verified_pct,
            model_name            = excluded.model_name,
            prompt_tokens         = excluded.prompt_tokens,
            thoughts_tokens       = excluded.thoughts_tokens,
            output_tokens         = excluded.output_tokens,
            total_tokens          = excluded.total_tokens,
            processed_at          = excluded.processed_at
        """,
        (
            entry["meeting_date"],
            entry["year_month"],
            entry["title"],
            entry["url"],
            int(entry["word_count"]),
            extracted.tone_score,
            extracted.tone_label,
            extracted.inflation_risk,
            extracted.growth_risk,
            extracted.credit_financing_tone,
            json.dumps(extracted.key_drivers, ensure_ascii=False),
            json.dumps(extracted.evidence_quotes, ensure_ascii=False),
            extracted.executive_summary_es,
            quotes_total,
            quotes_verified,
            quotes_verified_pct,
            model_name,
            tokens["prompt_tokens"],
            tokens["thoughts_tokens"],
            tokens["output_tokens"],
            tokens["total_tokens"],
            processed_at,
        ),
    )
    conn.commit()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    load_dotenv(ROOT_DIR / ".env")
    env_default_model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL

    parser = argparse.ArgumentParser(
        description="Extrae señales hawkish/dovish de comunicados del BCE con Gemini API."
    )
    parser.add_argument(
        "--model",
        default=env_default_model,
        help=f"Modelo de Gemini a utilizar (por defecto: {env_default_model}).",
    )
    parser.add_argument(
        "--thinking-level",
        default=DEFAULT_THINKING_LEVEL,
        choices=VALID_THINKING_LEVELS,
        help=f"Nivel de razonamiento en ThinkingConfig (por defecto: {DEFAULT_THINKING_LEVEL}).",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        default=None,
        help="Lista opcional de fechas YYYY-MM-DD a procesar (ideal para prueba piloto).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Máximo de reuniones pendientes a procesar en esta ejecución.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=5.0,
        help="Pausa en segundos entre llamadas a Gemini API (por defecto: 5.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Número máximo de intentos ante errores 429/transitorios (por defecto: 5).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocesa reuniones aunque ya existan en ecb_statements_signals.",
    )
    parser.add_argument(
        "--print-full",
        action="store_true",
        help="Imprime el JSON completo y detalle de citas verificadas de cada reunión.",
    )
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "No se encontró GEMINI_API_KEY en .env ni en el entorno del sistema."
        )
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"No existe {DB_PATH}. Ejecuta primero src/load_data.py (Fase 1)."
        )

    manifest = load_manifest()
    if args.dates:
        requested = set(args.dates)
        available = {row["meeting_date"] for row in manifest}
        missing = sorted(requested - available)
        if missing:
            raise ValueError(
                f"Las siguientes fechas solicitadas en --dates no existen en manifest.csv: {missing}"
            )
        candidates = [row for row in manifest if row["meeting_date"] in requested]
    else:
        candidates = list(manifest)

    client = genai.Client(api_key=api_key)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()

        existing_dates = {
            row[0]
            for row in conn.execute("SELECT meeting_date FROM ecb_statements_signals").fetchall()
        }

        to_process: list[dict[str, str]] = []
        skipped_existing: list[str] = []
        for entry in candidates:
            if entry["meeting_date"] in existing_dates and not args.force:
                skipped_existing.append(entry["meeting_date"])
            else:
                to_process.append(entry)

        if args.limit is not None:
            to_process = to_process[: args.limit]

        print("=== 1. PLAN DE EXTRACCIÓN CON GEMINI API ===", flush=True)
        print(
            f"  Modelo: {args.model} | temperature=0.0 | thinking_level={args.thinking_level} | "
            f"Candidatas: {len(candidates)} | Ya en SQLite (saltadas): {len(skipped_existing)} | "
            f"A procesar ahora: {len(to_process)}",
            flush=True,
        )

        if not to_process:
            print("  No hay reuniones pendientes por procesar. Usa --force si deseas recalcular.", flush=True)
            return

        print("\n=== 2. PROCESAMIENTO INCREMENTAL (COMMIT POR REUNIÓN) ===", flush=True)
        totals = {"prompt": 0, "thoughts": 0, "output": 0, "total": 0}
        verified_pcts: list[float] = []
        processed_in_session: list[str] = []
        paused_at_date: str | None = None
        pause_retry_hint: str | None = None

        for idx, entry in enumerate(to_process, start=1):
            mdate = entry["meeting_date"]
            txt_path = STATEMENTS_DIR / f"{mdate}.txt"
            if not txt_path.exists():
                raise FileNotFoundError(f"Falta el archivo de texto limpio: {txt_path}")

            statement_text = txt_path.read_text(encoding="utf-8")
            print(f"\n[{idx}/{len(to_process)}] Procesando {mdate} ({entry['word_count']} palabras)...", flush=True)

            t0 = time.monotonic()
            try:
                extracted, tokens = call_gemini_with_backoff(
                    client=client,
                    model_name=args.model,
                    thinking_level=args.thinking_level,
                    meeting_date=mdate,
                    statement_text=statement_text,
                    max_retries=args.max_retries,
                )
            except DailyQuotaExceededError as exc:
                paused_at_date = mdate
                pause_retry_hint = exc.retry_hint
                print(
                    f"  [PAUSA POR CUOTA DIARIA 429] Límite diario alcanzado al intentar procesar {mdate}. "
                    "Deteniendo el lote al instante sin reintentos innecesarios.",
                    flush=True,
                )
                break
            elapsed = time.monotonic() - t0

            q_total, q_ver, q_pct, q_details = verify_quotes(
                extracted.evidence_quotes, statement_text
            )
            verified_pcts.append(q_pct)

            save_signal_row(
                conn=conn,
                entry=entry,
                extracted=extracted,
                quotes_total=q_total,
                quotes_verified=q_ver,
                quotes_verified_pct=q_pct,
                model_name=args.model,
                tokens=tokens,
            )
            processed_in_session.append(mdate)

            for key, col in [
                ("prompt", "prompt_tokens"),
                ("thoughts", "thoughts_tokens"),
                ("output", "output_tokens"),
                ("total", "total_tokens"),
            ]:
                if tokens[col] is not None:
                    totals[key] += int(tokens[col])

            print(
                f"  -> tone_score={extracted.tone_score:+.2f} ({extracted.tone_label}) | "
                f"inflación={extracted.inflation_risk} | crecimiento={extracted.growth_risk} | "
                f"crédito={extracted.credit_financing_tone}",
                flush=True,
            )
            print(
                f"  -> Citas verificadas: {q_ver}/{q_total} ({q_pct:.1f}%) | "
                f"Tokens: prompt={tokens['prompt_tokens']}, thoughts={tokens['thoughts_tokens']}, "
                f"output={tokens['output_tokens']}, total={tokens['total_tokens']} | "
                f"Tiempo: {elapsed:.1f}s",
                flush=True,
            )

            if args.print_full:
                print("  -> JSON estructurado:", flush=True)
                print(
                    json.dumps(
                        extracted.model_dump(), ensure_ascii=False, indent=2
                    ),
                    flush=True,
                )
                print("  -> Auditoría literal de citas:", flush=True)
                for q_idx, (quote_txt, ok) in enumerate(q_details, start=1):
                    mark = "OK" if ok else "NO ENCONTRADA"
                    print(f"     [{q_idx}] [{mark}] {quote_txt}", flush=True)

            if idx < len(to_process) and args.sleep > 0:
                time.sleep(args.sleep)

        total_in_db, min_dt, max_dt, dup_ym = conn.execute(
            """
            SELECT
                COUNT(*),
                MIN(meeting_date),
                MAX(meeting_date),
                COUNT(*) - COUNT(DISTINCT year_month)
            FROM ecb_statements_signals
            """
        ).fetchone()
        last_saved_row = conn.execute(
            "SELECT meeting_date FROM ecb_statements_signals ORDER BY processed_at DESC, meeting_date DESC LIMIT 1"
        ).fetchone()
        last_saved_db = last_saved_row[0] if last_saved_row else "ninguna"
        remaining_total = max(0, len(manifest) - int(total_in_db))

        avg_ver = sum(verified_pcts) / len(verified_pcts) if verified_pcts else 0.0
        print("\n=== 3. AUDITORÍA DE SESIÓN Y ESTADO DE SQLITE ===", flush=True)
        print(
            f"  Procesadas en esta sesión: {len(processed_in_session)} | "
            f"Media citas verificadas: {avg_ver:.1f}%",
            flush=True,
        )
        print(
            f"  Tokens acumulados sesión: prompt={totals['prompt']} | "
            f"thoughts={totals['thoughts']} | output={totals['output']} | total={totals['total']}",
            flush=True,
        )
        print(
            f"  Total en tabla ecb_statements_signals: {total_in_db}/{len(manifest)} filas "
            f"({min_dt} a {max_dt}) | Duplicados year_month: {dup_ym}",
            flush=True,
        )
        if paused_at_date is not None:
            last_saved_msg = (
                processed_in_session[-1]
                if processed_in_session
                else f"ninguna en esta sesión (última en SQLite: {last_saved_db})"
            )
            hint_txt = f" | Reinicio estimado por API: {pause_retry_hint}" if pause_retry_hint else ""
            print(
                f"  [RESUMEN PAUSA 429] Última fecha guardada: {last_saved_msg} | "
                f"Pausado en: {paused_at_date} | Faltan: {remaining_total} reuniones{hint_txt}",
                flush=True,
            )
            print(
                f"  Para reanudar cuando se reinicie la cuota: "
                f".\\.venv\\Scripts\\python.exe -u src/extract_ecb_signals.py "
                f"--model {args.model} --thinking-level {args.thinking_level} --sleep {args.sleep:g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
