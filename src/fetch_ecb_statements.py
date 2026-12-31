"""
Fase 3 (Parte 1): Descarga y limpieza idempotente de los Monetary Policy
Statements oficiales del Banco Central Europeo (BCE).

Qué hace este script:
  1. Consulta el índice oficial de Monetary Policy Statements del BCE y sus
     fragmentos anuales (`index_include.en.html`) para localizar únicamente los
     comunicados de rueda de prensa ordinaria (`ecb.isYYMMDD~...en.html`).
     Excluye automáticamente notas cortas de decisiones (`ecb.mp...`),
     podcasts (`ecb.pod...`), PDFs combinados y comparecencias extraordinarias
     (como la Strategy Review del 8 de julio de 2021, `ecb.sp210708`).
  2. Limpia el HTML usando únicamente la librería estándar `html.parser`
     (enfoque Python mínimo), eliminando menús, notas al pie y enlaces de
     navegación, y cortando estrictamente antes del bloque de Q&A / Transcript.
  3. Guarda cada comunicado en `data/raw/statements/YYYY-MM-DD.txt` (solo si no
     existe todavía, salvo `--force`) y genera `data/raw/statements/manifest.csv`.
  4. Imprime una auditoría completa: conteos, rango de fechas, 0 duplicados por
     `year_month`, método de corte del Q&A y alertas automáticas si algún texto
     tiene < 400 palabras o > 3.000 palabras.
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import time
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
STATEMENTS_DIR = ROOT_DIR / "data" / "raw" / "statements"
MANIFEST_PATH = STATEMENTS_DIR / "manifest.csv"

ECB_INDEX_URL = (
    "https://www.ecb.europa.eu/press/press_conference/"
    "monetary-policy-statement/html/index.en.html"
)
HTTP_HEADERS = {
    "User-Agent": "eurozone-monetary-radar/0.3 (academic macroeconomics research)"
}

# Solo comunicados ordinarios de rueda de prensa (ecb.isYYMMDD... o isYYMMDD...)
REGULAR_STATEMENT_URL_RE = re.compile(
    r"/press/press_conference/monetary-policy-statement/\d{4}/html/"
    r"(?:ecb\.)?is\d{6}(?:~[a-z0-9]+)?\.en\.html$",
    re.IGNORECASE,
)

# Patrones de corte estricto antes del turno de preguntas y respuestas (Q&A)
ASTERISK_DIVIDER_RE = re.compile(r"^\*\s*\*\s*\*$")
TRANSCRIPT_HEADER_RE = re.compile(r"^transcript of the questions\b", re.IGNORECASE)
READY_FOR_QUESTIONS_RE = re.compile(
    r"^we are now (?:ready to take|ready to answer|at your disposal for) (?:your )?questions\.?$",
    re.IGNORECASE,
)
EDITORIAL_TRANSCRIPT_NOTE_RE = re.compile(
    r"(?:transcript|transcription|question|statement).*?(?:updated|corrected)|was updated on \d+",
    re.IGNORECASE,
)

MIN_WORDS_WARN = 400
MAX_WORDS_WARN = 3000


@dataclass(frozen=True)
class StatementEntry:
    meeting_date: str  # YYYY-MM-DD
    year_month: str    # YYYY-MM
    title: str
    url: str


@dataclass
class TextBlock:
    tag: str
    classes: set[str]
    text: str
    has_qa_anchor: bool = False


class _EcbMainSectionParser(HTMLParser):
    """
    Extrae bloques textuales (h2-h4, p, li) exclusivamente dentro de
    `<main>` -> `<div class="section">`, ignorando menús, notas al pie,
    llamadas `<sup>`, `<div class="footnotes">` y el enlace "Jump to Q&A".
    """

    BLOCK_TAGS = {"h2", "h3", "h4", "p", "li"}
    SKIP_CONTAINER_CLASSES = {
        "footnotes",
        "related-topics",
        "disclaimer",
        "address-box",
        "ecb-langSelector",
        "in-this-section",
        "title",
    }
    SKIP_INLINE_TAGS = {"script", "style", "sup", "nav", "aside", "footer", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[TextBlock] = []
        self._in_main = False
        self._section_depth = 0
        self._skip_depth = 0
        self._current_block_tag: str | None = None
        self._current_block_classes: set[str] = set()
        self._current_chunks: list[str] = []
        self._current_has_qa_anchor = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        elem_id = attr_map.get("id", "").strip().lower()
        href = attr_map.get("href", "").strip().lower()

        if tag == "main":
            self._in_main = True
            return
        if not self._in_main:
            return

        # Si ya estamos dentro de un subárbol excluido, incrementamos profundidad
        if self._skip_depth > 0:
            self._skip_depth += 1
            return

        # Excluir contenedores no textuales o auxiliares y enlace "Jump to transcript"
        if tag in self.SKIP_INLINE_TAGS:
            self._skip_depth = 1
            return
        if tag == "div" and (classes & self.SKIP_CONTAINER_CLASSES):
            self._skip_depth = 1
            return
        if tag == "a" and href == "#qa":
            self._skip_depth = 1
            return

        # Detectar entrada a <div class="section">
        if tag == "div":
            if self._section_depth > 0:
                self._section_depth += 1
            elif "section" in classes:
                self._section_depth = 1
            return

        if self._section_depth == 0:
            return

        if tag in self.BLOCK_TAGS and self._current_block_tag is None:
            self._current_block_tag = tag
            self._current_block_classes = classes
            self._current_chunks = []
            self._current_has_qa_anchor = elem_id == "qa"
            return

        if self._current_block_tag is not None:
            if elem_id == "qa":
                self._current_has_qa_anchor = True
            if tag == "br":
                self._current_chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "main":
            self._in_main = False
            return
        if not self._in_main:
            return

        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag == "div" and self._section_depth > 0:
            self._section_depth -= 1
            return

        if self._current_block_tag is not None and tag == self._current_block_tag:
            raw_text = "".join(self._current_chunks).replace("\xa0", " ")
            clean_text = re.sub(r"\s+", " ", raw_text).strip()
            if clean_text or self._current_has_qa_anchor:
                self.blocks.append(
                    TextBlock(
                        tag=self._current_block_tag,
                        classes=set(self._current_block_classes),
                        text=clean_text,
                        has_qa_anchor=self._current_has_qa_anchor,
                    )
                )
            self._current_block_tag = None
            self._current_block_classes = set()
            self._current_chunks = []
            self._current_has_qa_anchor = False

    def handle_data(self, data: str) -> None:
        if (
            self._in_main
            and self._section_depth > 0
            and self._skip_depth == 0
            and self._current_block_tag is not None
        ):
            self._current_chunks.append(data)


def parse_iso_date(value: str) -> date:
    """Valida y convierte una fecha YYYY-MM-DD (equiv. a as.Date() en R)."""
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Fecha inválida '{value}'. Usa formato ISO YYYY-MM-DD."
        ) from exc


def fetch_text(session: requests.Session, url: str, timeout: int = 25) -> str:
    """Descarga una página HTML del BCE asegurando codificación UTF-8."""
    resp = session.get(url, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.encoding or "utf-8"
    return resp.text


def discover_statement_entries(
    session: requests.Session,
    start_date: date,
    end_date: date,
) -> tuple[list[StatementEntry], dict[str, int]]:
    """
    Lee el índice oficial del BCE y sus snippets anuales para construir la lista
    ordenada de comunicados regulares (`ecb.is*`) dentro de [start_date, end_date].
    """
    index_html = fetch_text(session, ECB_INDEX_URL)
    match = re.search(r"data-snippets=['\"]([^'\"]+)['\"]", index_html, re.IGNORECASE)
    if not match:
        raise RuntimeError(
            "No se encontró el atributo `data-snippets` en el índice oficial del BCE."
        )

    snippet_rel_paths = [p.strip() for p in match.group(1).split(",") if p.strip()]
    target_years = set(range(start_date.year, end_date.year + 1))

    # Filtrar solo los snippets anuales del rango solicitado
    year_snippets: list[tuple[int, str]] = []
    for rel_path in snippet_rel_paths:
        ymatch = re.search(r"/(\d{4})/html/index_include\.en\.html$", rel_path)
        if ymatch:
            year_val = int(ymatch.group(1))
            if year_val in target_years:
                year_snippets.append((year_val, urljoin(ECB_INDEX_URL, rel_path)))

    year_snippets.sort(key=lambda item: item[0])
    if not year_snippets:
        raise RuntimeError(
            f"No se encontraron snippets anuales en el BCE para {start_date.year}-{end_date.year}."
        )

    stats = {
        "snippets_fetched": len(year_snippets),
        "raw_entries_seen": 0,
        "excluded_non_regular": 0,
        "excluded_out_of_range": 0,
        "kept_regular": 0,
    }
    by_date: dict[str, StatementEntry] = {}

    dt_dd_re = re.compile(
        r'<dt[^>]*isoDate="(\d{4}-\d{2}-\d{2})"[^>]*>.*?</dt>\s*<dd[^>]*>(.*?)</dd>',
        re.IGNORECASE | re.DOTALL,
    )
    title_link_re = re.compile(
        r'<div class="title">\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )

    for year_val, snippet_url in year_snippets:
        snippet_html = fetch_text(session, snippet_url)
        for iso_str, dd_html in dt_dd_re.findall(snippet_html):
            stats["raw_entries_seen"] += 1
            m_link = title_link_re.search(dd_html)
            if not m_link:
                stats["excluded_non_regular"] += 1
                continue

            href, raw_title = m_link.group(1), m_link.group(2)
            full_url = urljoin(snippet_url, href)

            # Conservar estrictamente Monetary Policy / Introductory Statements (ecb.is*)
            if not REGULAR_STATEMENT_URL_RE.search(full_url):
                stats["excluded_non_regular"] += 1
                continue

            meeting_dt = date.fromisoformat(iso_str)
            if meeting_dt < start_date or meeting_dt > end_date:
                stats["excluded_out_of_range"] += 1
                continue

            clean_title = html.unescape(re.sub(r"<[^>]+>", " ", raw_title))
            clean_title = re.sub(r"\s+", " ", clean_title.replace("\xa0", " ")).strip()

            by_date[iso_str] = StatementEntry(
                meeting_date=iso_str,
                year_month=iso_str[:7],
                title=clean_title,
                url=full_url,
            )

        time.sleep(0.2)

    entries = sorted(by_date.values(), key=lambda e: e.meeting_date)
    stats["kept_regular"] = len(entries)
    return entries, stats


def clean_statement_html(page_html: str) -> tuple[str, str]:
    """
    Extrae el texto limpio de la declaración oficial del Consejo de Gobierno y
    corta estrictamente antes del bloque de preguntas y respuestas (Q&A).

    Devuelve `(clean_text, cutoff_method)`.
    """
    parser = _EcbMainSectionParser()
    parser.feed(page_html)
    parser.close()

    blocks = parser.blocks
    if not blocks:
        raise ValueError("No se extrajo ningún bloque textual de <div class='section'>.")

    # 1. Localizar el inicio del cuerpo del comunicado (después de fecha y avisos editoriales)
    start_idx = 0
    for idx, blk in enumerate(blocks):
        if "ecb-publicationDate" in blk.classes:
            start_idx = idx + 1
            break

    body_blocks = blocks[start_idx:]

    # Descartar avisos editoriales previos al discurso (ej. correcciones del transcript)
    filtered_start = 0
    while filtered_start < len(body_blocks):
        txt = body_blocks[filtered_start].text
        if not txt or EDITORIAL_TRANSCRIPT_NOTE_RE.search(txt):
            filtered_start += 1
        elif txt.lower().startswith("jump to the transcript"):
            filtered_start += 1
        else:
            break
    body_blocks = body_blocks[filtered_start:]

    # 2. Corte estricto del Q&A (priorizando el separador universal `* * *`)
    cutoff_idx: int | None = None
    cutoff_method = "none_found"

    # Prioridad A: separador `* * *` o cabecera explícita `Transcript of the questions...`
    for idx, blk in enumerate(body_blocks):
        if ASTERISK_DIVIDER_RE.match(blk.text):
            cutoff_idx = idx
            cutoff_method = "asterisk_divider"
            break
        if TRANSCRIPT_HEADER_RE.match(blk.text):
            cutoff_idx = idx
            cutoff_method = "transcript_header"
            break

    # Prioridad B (respaldo): frase de cierre "We are now ready to take your questions."
    if cutoff_idx is None:
        for idx, blk in enumerate(body_blocks):
            if READY_FOR_QUESTIONS_RE.match(blk.text):
                cutoff_idx = idx + 1  # Incluimos frase de cierre o cortamos justo detrás
                cutoff_method = "ready_for_questions"
                break

    # Prioridad C (respaldo final): ancla id="qa" si aparece en bloque propio
    if cutoff_idx is None:
        for idx, blk in enumerate(body_blocks):
            if blk.has_qa_anchor:
                cutoff_idx = idx
                cutoff_method = "qa_anchor"
                break

    statement_blocks = body_blocks[:cutoff_idx] if cutoff_idx is not None else body_blocks

    # Eliminamos la frase protocolaria final "We are now ready to take your questions."
    # si quedó al final tras cortar en `* * *`, dejando solo contenido económico.
    while statement_blocks and (
        not statement_blocks[-1].text
        or READY_FOR_QUESTIONS_RE.match(statement_blocks[-1].text)
    ):
        statement_blocks.pop()

    paragraphs = [blk.text for blk in statement_blocks if blk.text]
    clean_text = "\n\n".join(paragraphs).strip() + "\n"
    return clean_text, cutoff_method


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def write_manifest(rows: list[dict[str, object]]) -> None:
    """Guarda data/raw/statements/manifest.csv en UTF-8 sin BOM."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["meeting_date", "year_month", "title", "url", "word_count"]
    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="Descarga y limpia los Monetary Policy Statements oficiales del BCE."
    )
    arg_parser.add_argument(
        "--start-date",
        type=parse_iso_date,
        default=date(2021, 7, 1),
        help="Fecha inicial inclusiva YYYY-MM-DD (por defecto: 2021-07-01).",
    )
    arg_parser.add_argument(
        "--end-date",
        type=parse_iso_date,
        default=date(2026, 12, 31),
        help="Fecha final inclusiva YYYY-MM-DD (por defecto: 2026-12-31).",
    )
    arg_parser.add_argument(
        "--sleep",
        type=float,
        default=0.35,
        help="Pausa en segundos entre descargas HTTP al BCE (por defecto: 0.35).",
    )
    arg_parser.add_argument(
        "--force",
        action="store_true",
        help="Sobrescribe archivos .txt ya existentes (por defecto es idempotente).",
    )
    args = arg_parser.parse_args()

    if args.start_date > args.end_date:
        raise ValueError("--start-date no puede ser posterior a --end-date.")

    STATEMENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. DESCUBRIMIENTO DE COMUNICADOS EN EL ÍNDICE OFICIAL DEL BCE ===")
    print(f"  Ventana solicitada: {args.start_date.isoformat()} a {args.end_date.isoformat()}")

    session = requests.Session()
    entries, idx_stats = discover_statement_entries(session, args.start_date, args.end_date)

    print(
        f"  Snippets anuales consultados: {idx_stats['snippets_fetched']} | "
        f"Entradas totales en índice: {idx_stats['raw_entries_seen']}"
    )
    print(
        f"  Excluidas (decisiones cortas/podcasts/PDF/especiales): {idx_stats['excluded_non_regular']} | "
        f"Fuera de rango: {idx_stats['excluded_out_of_range']} | "
        f"Comunicados regulares retenidos: {idx_stats['kept_regular']}"
    )

    if not entries:
        raise RuntimeError("No se encontraron comunicados regulares del BCE en la ventana indicada.")

    print("\n=== 2. DESCARGA, LIMPIEZA HTML Y CORTE ESTRICTO DE Q&A ===")
    downloaded_count = 0
    skipped_count = 0
    cutoff_counts: dict[str, int] = {}
    manifest_rows: list[dict[str, object]] = []
    short_alerts: list[tuple[str, int]] = []
    long_alerts: list[tuple[str, int]] = []
    no_cutoff_alerts: list[str] = []

    for i, entry in enumerate(entries, start=1):
        txt_path = STATEMENTS_DIR / f"{entry.meeting_date}.txt"

        if txt_path.exists() and not args.force:
            clean_text = txt_path.read_text(encoding="utf-8")
            skipped_count += 1
            cutoff_method = "existing_file"
            status_tag = "SKIP (ya existe)"
        else:
            page_html = fetch_text(session, entry.url)
            clean_text, cutoff_method = clean_statement_html(page_html)
            txt_path.write_text(clean_text, encoding="utf-8")
            downloaded_count += 1
            status_tag = f"OK ({cutoff_method})"
            if cutoff_method == "none_found":
                no_cutoff_alerts.append(entry.meeting_date)
            if i < len(entries) and args.sleep > 0:
                time.sleep(args.sleep)

        cutoff_counts[cutoff_method] = cutoff_counts.get(cutoff_method, 0) + 1
        words = count_words(clean_text)

        if words < MIN_WORDS_WARN:
            short_alerts.append((entry.meeting_date, words))
        if words > MAX_WORDS_WARN:
            long_alerts.append((entry.meeting_date, words))

        manifest_rows.append(
            {
                "meeting_date": entry.meeting_date,
                "year_month": entry.year_month,
                "title": entry.title,
                "url": entry.url,
                "word_count": words,
            }
        )
        print(f"  [{i:02d}/{len(entries):02d}] {entry.meeting_date} | {words:4d} palabras | {status_tag}")

    write_manifest(manifest_rows)

    # Auditoría final de calidad (auditor-datos-economicos)
    word_counts = [int(r["word_count"]) for r in manifest_rows]
    year_months = [str(r["year_month"]) for r in manifest_rows]
    dup_ym = sorted({ym for ym in year_months if year_months.count(ym) > 1})
    sorted_wc = sorted(word_counts)
    mid = len(sorted_wc) // 2
    median_wc = (
        sorted_wc[mid]
        if len(sorted_wc) % 2 == 1
        else (sorted_wc[mid - 1] + sorted_wc[mid]) / 2
    )

    print("\n=== 3. AUDITORÍA FINAL DE COMUNICADOS ===")
    print(
        f"  Total reuniones en manifiesto: {len(manifest_rows)} "
        f"(nuevas={downloaded_count}, saltadas={skipped_count})"
    )
    print(
        f"  Rango de fechas: {manifest_rows[0]['meeting_date']} a "
        f"{manifest_rows[-1]['meeting_date']}"
    )
    print(
        f"  Palabras por comunicado: min={min(word_counts)} | "
        f"mediana={median_wc:.1f} | media={sum(word_counts) / len(word_counts):.1f} | "
        f"max={max(word_counts)}"
    )
    print(f"  Métodos de corte Q&A: {cutoff_counts}")
    print(f"  Duplicados de year_month: {len(dup_ym)} {dup_ym if dup_ym else '[OK]'}")
    print(f"  Manifiesto guardado en: {MANIFEST_PATH.relative_to(ROOT_DIR)}")

    if short_alerts:
        print(f"  [ALERTA] Comunicados con < {MIN_WORDS_WARN} palabras (posible descarga incompleta): {short_alerts}")
    if long_alerts:
        print(f"  [ALERTA] Comunicados con > {MAX_WORDS_WARN} palabras (posible fuga de Q&A): {long_alerts}")
    if no_cutoff_alerts:
        print(f"  [ALERTA] Comunicados sin marcador explícito de corte Q&A: {no_cutoff_alerts}")
    if not short_alerts and not long_alerts and not no_cutoff_alerts:
        print(
            f"  [OK] Todos los comunicados están entre {MIN_WORDS_WARN} y {MAX_WORDS_WARN} palabras "
            "y sin fugas de Q&A detectadas."
        )


if __name__ == "__main__":
    main()
