"""
Fase 1: Ingesta, alineación mensual y auditoría de series del BCE hacia SQLite.

Lee los 3 CSV originales en data/raw/ (sin modificarlos nunca), aplica controles
automáticos de calidad y construye data/radar.db con:
  - raw_ecb_dfr     : fechas de cambio del tipo de facilidad de depósito (DFR)
  - raw_euro_hicp   : inflación interanual HICP eurozona (solo periodo válido >= 1997-01)
  - raw_euribor     : Euríbor 12 meses, media mensual del periodo
  - ecb_dfr_monthly : DFR alineado a frecuencia mensual (prioridad: media ponderada
                      por días naturales `dfr_avg`; además cierre de mes `dfr_eop`)
"""

from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

# Rutas relativas a la raíz del proyecto (funciona desde cualquier directorio)
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DB_PATH = ROOT_DIR / "data" / "radar.db"

# Cabeceras exactas verificadas en data/raw/ (si el BCE cambia el formato, fallará explícitamente)
EXPECTED_HEADERS = {
    "ecb_dfr.csv": [
        "DATE",
        "TIME PERIOD",
        "Deposit facility - date of changes (raw data) - Level (FM.B.U2.EUR.4F.KR.DFR.LEV)",
    ],
    "euro_hicp.csv": [
        "DATE",
        "TIME PERIOD",
        "HICP Inflation rate - Total - Annual rate of change (HICP.M.U2.N.000000.4D0.ANR)",
    ],
    "euribor.csv": [
        "DATE",
        "TIME PERIOD",
        "Euribor 1-year - Historical close, average of observations through period (FM.M.U2.EUR.RT.MM.EURIBOR1YD_.HSTA)",
    ],
}


def inspect_and_read_csv(
    filename: str,
    value_col: str,
    drop_null_values: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Lee un CSV del BCE línea a línea para detectar anomalías antes de construir
    el DataFrame (equivalente conceptual en R a readr::read_csv() + auditoría manual).
    """
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo original: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    if not rows:
        raise ValueError(f"El archivo {filename} está vacío.")

    header, data_rows = rows[0], rows[1:]
    if header != EXPECTED_HEADERS[filename]:
        raise ValueError(
            f"Cabecera inesperada en {filename}.\n"
            f"Esperada: {EXPECTED_HEADERS[filename]}\n"
            f"Recibida: {header}"
        )

    records: list[dict[str, Any]] = []
    short_rows = 0
    raw_nulls = 0
    sci_notation_count = 0

    for line_no, row in enumerate(data_rows, start=2):
        if len(row) != 3:
            short_rows += 1
        obs_date = row[0].strip()
        time_period = row[1].strip() if len(row) > 1 else ""
        raw_val = row[2].strip() if len(row) > 2 else ""

        if raw_val == "":
            raw_nulls += 1
            parsed_val = None
        else:
            # Comprobación estricta de separador decimal (debe ser punto, nunca coma)
            if "," in raw_val:
                raise ValueError(
                    f"Separador decimal anómalo (coma) en {filename} línea {line_no}: {raw_val!r}"
                )
            if "e" in raw_val.lower():
                sci_notation_count += 1
            parsed_val = float(raw_val)

        records.append(
            {
                "obs_date": obs_date,
                "time_period": time_period,
                value_col: parsed_val,
            }
        )

    df = pd.DataFrame(records)
    # Validación explícita de formato de fecha ISO (equiv. a as.Date(..., format="%Y-%m-%d") en R)
    parsed_dates = pd.to_datetime(df["obs_date"], format="%Y-%m-%d", errors="raise")
    df["obs_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df["year_month"] = parsed_dates.dt.strftime("%Y-%m")

    rows_before = len(df)
    dup_dates = int(df["obs_date"].duplicated().sum())
    if dup_dates > 0:
        raise ValueError(f"Se detectaron {dup_dates} fechas duplicadas en {filename}.")

    # Detección de huecos mensuales en el archivo original (solo informativa para series mensuales)
    raw_missing_months = find_missing_months(df["year_month"])

    dropped_null_rows = 0
    if drop_null_values:
        # Equivalente en R: dplyr::filter(!is.na(value_col))
        null_mask = df[value_col].isna()
        dropped_null_rows = int(null_mask.sum())
        df = df.loc[~null_mask].copy()

    # Orden cronológico garantizado (equiv. a dplyr::arrange(obs_date) en R)
    df = df.sort_values("obs_date").reset_index(drop=True)

    nulls_after = int(df[value_col].isna().sum())
    if nulls_after > 0:
        raise ValueError(
            f"Quedaron {nulls_after} valores nulos inesperados en {filename} "
            "(prohibido rellenar nulos con ceros a ciegas)."
        )

    audit = {
        "filename": filename,
        "rows_csv": rows_before,
        "short_rows_detected": short_rows,
        "raw_nulls": raw_nulls,
        "dropped_null_rows": dropped_null_rows,
        "rows_clean": len(df),
        "sci_notation_values": sci_notation_count,
        "dup_dates": dup_dates,
        "nulls_after": nulls_after,
        "date_min": df["obs_date"].min(),
        "date_max": df["obs_date"].max(),
        "raw_missing_months": raw_missing_months,
        "clean_missing_months": find_missing_months(df["year_month"]),
        "csv_min": float(df[value_col].min()),
        "csv_max": float(df[value_col].max()),
        "csv_mean": float(df[value_col].mean()),
    }
    return df, audit


def find_missing_months(year_month_series: pd.Series) -> list[str]:
    """Devuelve los meses (YYYY-MM) ausentes entre el primer y último mes de una serie."""
    if year_month_series.empty:
        return []
    start = pd.Period(year_month_series.min(), freq="M")
    end = pd.Period(year_month_series.max(), freq="M")
    full_range = {str(p) for p in pd.period_range(start, end, freq="M")}
    observed = set(year_month_series.astype(str))
    return sorted(full_range - observed)


def build_monthly_dfr(df_dfr_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Convierte la serie irregular de fechas de cambio del DFR (función escalón)
    a frecuencia mensual expandiéndola primero a calendario diario natural.

    Equivalente conceptual en R:
      1. tidyr::complete(obs_date = seq(min, end_of_last_month, by = "day"))
      2. tidyr::fill(dfr_rate, .direction = "down")
      3. dplyr::group_by(year_month) |> dplyr::summarise(dfr_avg = mean(...), dfr_eop = last(...))
    """
    dfr_events = df_dfr_raw.copy()
    dfr_events["obs_dt"] = pd.to_datetime(dfr_events["obs_date"])
    dfr_events = dfr_events.sort_values("obs_dt")

    # Expansión diaria hasta el último día del mes de la última observación disponible
    start_dt = dfr_events["obs_dt"].min()
    end_dt = dfr_events["obs_dt"].max() + pd.offsets.MonthEnd(0)
    daily_index = pd.date_range(start=start_dt, end=end_dt, freq="D")

    daily = (
        dfr_events.set_index("obs_dt")[["dfr_rate"]]
        .reindex(daily_index)
        .ffill()  # Cada tipo sigue vigente todos los días hasta la siguiente decisión del BCE
    )

    if daily["dfr_rate"].isna().any():
        raise ValueError("Existen días sin tipo DFR tras el forward-fill diario.")

    # Contamos cambios efectivos del DFR (excluyendo fechas donde solo cambió otro tipo BCE)
    daily["is_effective_change"] = (
        daily["dfr_rate"].diff().notna() & (daily["dfr_rate"].diff() != 0)
    )
    daily["year_month"] = daily.index.strftime("%Y-%m")
    daily["obs_date"] = daily.index.strftime("%Y-%m-%d")

    # Agregación mensual: prioridad media ponderada por días (`dfr_avg`) + cierre (`dfr_eop`)
    monthly = (
        daily.groupby("year_month", as_index=False)
        .agg(
            month_end_date=("obs_date", "last"),
            dfr_avg=("dfr_rate", "mean"),
            dfr_eop=("dfr_rate", "last"),
            changes_in_month=("is_effective_change", "sum"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["changes_in_month"] = monthly["changes_in_month"].astype(int)

    # Control de integridad: total de cambios efectivos en mensual == cambios efectivos en raw
    expected_changes = int(
        (dfr_events["dfr_rate"].diff().notna() & (dfr_events["dfr_rate"].diff() != 0)).sum()
    )
    actual_changes = int(monthly["changes_in_month"].sum())
    if actual_changes != expected_changes:
        raise ValueError(
            f"Descuadre de cambios efectivos DFR: esperados={expected_changes}, "
            f"calculados={actual_changes}"
        )

    audit = {
        "events_raw": len(dfr_events),
        "effective_rate_changes": actual_changes,
        "unchanged_event_dates": len(dfr_events) - 1 - actual_changes,
        "daily_rows_expanded": len(daily),
        "daily_start": daily.index.min().strftime("%Y-%m-%d"),
        "daily_end": daily.index.max().strftime("%Y-%m-%d"),
        "months_generated": len(monthly),
        "missing_months": find_missing_months(monthly["year_month"]),
        "dfr_avg_min": float(monthly["dfr_avg"].min()),
        "dfr_avg_max": float(monthly["dfr_avg"].max()),
        "dfr_avg_mean": float(monthly["dfr_avg"].mean()),
        "dfr_eop_mean": float(monthly["dfr_eop"].mean()),
    }
    return monthly, audit


def create_schema_and_load(
    df_dfr_raw: pd.DataFrame,
    df_hicp: pd.DataFrame,
    df_euribor: pd.DataFrame,
    df_dfr_monthly: pd.DataFrame,
) -> None:
    """
    Crea el esquema SQLite con claves primarias explícitas y carga las 4 tablas
    dentro de una única transacción (equiv. a DBI::dbWriteTable() en R).
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    schema_sql = """
    DROP TABLE IF EXISTS raw_ecb_dfr;
    DROP TABLE IF EXISTS raw_euro_hicp;
    DROP TABLE IF EXISTS raw_euribor;
    DROP TABLE IF EXISTS ecb_dfr_monthly;

    CREATE TABLE raw_ecb_dfr (
        obs_date    TEXT PRIMARY KEY,
        time_period TEXT NOT NULL,
        dfr_rate    REAL NOT NULL
    );

    CREATE TABLE raw_euro_hicp (
        obs_date    TEXT PRIMARY KEY,
        year_month  TEXT NOT NULL UNIQUE,
        time_period TEXT NOT NULL,
        hicp_yoy    REAL NOT NULL
    );

    CREATE TABLE raw_euribor (
        obs_date    TEXT PRIMARY KEY,
        year_month  TEXT NOT NULL UNIQUE,
        time_period TEXT NOT NULL,
        euribor_12m REAL NOT NULL
    );

    CREATE TABLE ecb_dfr_monthly (
        year_month       TEXT PRIMARY KEY,
        month_end_date   TEXT NOT NULL,
        dfr_avg          REAL NOT NULL,  -- Criterio principal: media ponderada por días naturales
        dfr_eop          REAL NOT NULL,  -- Referencia secundaria: cierre de mes (End-of-Period)
        changes_in_month INTEGER NOT NULL
    );
    """

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(schema_sql)

        df_dfr_raw[["obs_date", "time_period", "dfr_rate"]].to_sql(
            "raw_ecb_dfr", conn, if_exists="append", index=False
        )
        df_hicp[["obs_date", "year_month", "time_period", "hicp_yoy"]].to_sql(
            "raw_euro_hicp", conn, if_exists="append", index=False
        )
        df_euribor[["obs_date", "year_month", "time_period", "euribor_12m"]].to_sql(
            "raw_euribor", conn, if_exists="append", index=False
        )
        df_dfr_monthly[
            ["year_month", "month_end_date", "dfr_avg", "dfr_eop", "changes_in_month"]
        ].to_sql("ecb_dfr_monthly", conn, if_exists="append", index=False)


def verify_sqlite_against_source(
    audits: dict[str, dict[str, Any]],
    dfr_monthly_audit: dict[str, Any],
) -> None:
    """
    Consulta directamente data/radar.db en SQL para comprobar que conteos,
    rangos de fechas, nulos y medias cuadran exactamente con el origen CSV.
    """
    checks = [
        ("raw_ecb_dfr", "obs_date", "dfr_rate", audits["ecb_dfr.csv"]),
        ("raw_euro_hicp", "obs_date", "hicp_yoy", audits["euro_hicp.csv"]),
        ("raw_euribor", "obs_date", "euribor_12m", audits["euribor.csv"]),
    ]

    print("\n=== 3. VERIFICACIÓN POST-CARGA DIRECTA EN SQLITE (CSV vs. radar.db) ===")
    with sqlite3.connect(DB_PATH) as conn:
        for table, date_col, val_col, src in checks:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN {val_col} IS NULL THEN 1 ELSE 0 END),
                    MIN({date_col}),
                    MAX({date_col}),
                    MIN({val_col}),
                    MAX({val_col}),
                    AVG({val_col})
                FROM {table}
                """
            ).fetchone()
            db_count, db_nulls, db_min_dt, db_max_dt, db_min, db_max, db_mean = row

            assert db_count == src["rows_clean"], f"Descuadre de filas en {table}"
            assert db_nulls == 0, f"Nulos inesperados en {table}"
            assert db_min_dt == src["date_min"] and db_max_dt == src["date_max"], (
                f"Descuadre de fechas en {table}"
            )
            assert math.isclose(db_min, src["csv_min"], rel_tol=0, abs_tol=1e-9), (
                f"Descuadre de mínimo en {table}"
            )
            assert math.isclose(db_max, src["csv_max"], rel_tol=0, abs_tol=1e-9), (
                f"Descuadre de máximo en {table}"
            )
            assert math.isclose(db_mean, src["csv_mean"], rel_tol=0, abs_tol=1e-9), (
                f"Descuadre de media en {table}"
            )

            print(
                f"  [OK] {table:<15} | filas={db_count:>3} | nulos={db_nulls} | "
                f"{db_min_dt}..{db_max_dt} | min={db_min:>8.4f} | max={db_max:>7.4f} | "
                f"media={db_mean:>8.6f}"
            )

        # Verificación de ecb_dfr_monthly
        row_m = conn.execute(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN dfr_avg IS NULL OR dfr_eop IS NULL THEN 1 ELSE 0 END),
                MIN(year_month),
                MAX(year_month),
                MIN(dfr_avg),
                MAX(dfr_avg),
                AVG(dfr_avg),
                AVG(dfr_eop)
            FROM ecb_dfr_monthly
            """
        ).fetchone()
        m_cnt, m_nulls, m_min_ym, m_max_ym, m_min, m_max, m_avg_mean, m_eop_mean = row_m

        assert m_cnt == dfr_monthly_audit["months_generated"]
        assert m_nulls == 0
        assert math.isclose(m_avg_mean, dfr_monthly_audit["dfr_avg_mean"], abs_tol=1e-9)
        assert math.isclose(m_eop_mean, dfr_monthly_audit["dfr_eop_mean"], abs_tol=1e-9)

        print(
            f"  [OK] {'ecb_dfr_monthly':<15} | meses={m_cnt:>3} | nulos={m_nulls} | "
            f"{m_min_ym}..{m_max_ym}       | min={m_min:>8.4f} | max={m_max:>7.4f} | "
            f"media(avg)={m_avg_mean:.6f} | media(eop)={m_eop_mean:.6f}"
        )

        # Muestra de validación económica en meses con cambios intra-mes
        print("\n=== 4. CONTROL VISUAL DE ALINEACIÓN DFR (meses con cambios intra-mes) ===")
        sample_months = ("1999-01", "2008-10", "2022-09", "2026-12")
        rows_sample = conn.execute(
            """
            SELECT year_month, month_end_date, dfr_avg, dfr_eop, changes_in_month
            FROM ecb_dfr_monthly
            WHERE year_month IN (?, ?, ?, ?)
            ORDER BY year_month
            """,
            sample_months,
        ).fetchall()
        print("  Mes     | Cierre mes | dfr_avg (principal) | dfr_eop (cierre) | Cambios DFR")
        for ym, end_dt, d_avg, d_eop, chg in rows_sample:
            print(f"  {ym} | {end_dt} | {d_avg:>19.6f} | {d_eop:>16.4f} | {chg:>11d}")

        # Ventana común de las 3 series lista para la Fase 2
        overlap = conn.execute(
            """
            SELECT COUNT(*), MIN(d.year_month), MAX(d.year_month)
            FROM ecb_dfr_monthly d
            INNER JOIN raw_euro_hicp h ON d.year_month = h.year_month
            INNER JOIN raw_euribor e   ON d.year_month = e.year_month
            """
        ).fetchone()
        print(
            f"\n=== 5. SOLAPAMIENTO COMÚN DE LAS 3 SERIES ===\n"
            f"  Meses con DFR + HICP + Euríbor simultáneos: {overlap[0]} "
            f"({overlap[1]} a {overlap[2]})"
        )


def print_ingestion_audit(
    audits: dict[str, dict[str, Any]],
    dfr_monthly_audit: dict[str, Any],
) -> None:
    """Imprime el resumen de auditoría de lectura, limpieza y expansión del DFR."""
    print("=== 1. AUDITORÍA DE LECTURA Y LIMPIEZA DE CSV ===")
    for name, a in audits.items():
        print(f"\n[{name}]")
        print(
            f"  Filas CSV: {a['rows_csv']} -> Filas limpias: {a['rows_clean']} "
            f"(descartadas por valor nulo: {a['dropped_null_rows']})"
        )
        print(f"  Rango de fechas limpio: {a['date_min']} a {a['date_max']}")
        print(
            f"  Duplicados: {a['dup_dates']} | Nulos finales: {a['nulls_after']} | "
            f"Filas <3 cols en CSV: {a['short_rows_detected']} | "
            f"Notación científica: {a['sci_notation_values']}"
        )
        if name != "ecb_dfr.csv":
            print(
                f"  Meses faltantes en bruto: {a['raw_missing_months']} | "
                f"Meses faltantes en serie limpia: {a['clean_missing_months']}"
            )
        print(
            f"  Control numérico CSV: min={a['csv_min']:.6f} | "
            f"max={a['csv_max']:.6f} | media={a['csv_mean']:.6f}"
        )

    print("\n=== 2. AUDITORÍA DE ALINEACIÓN MENSUAL DEL DFR ===")
    print(
        f"  Eventos crudos: {dfr_monthly_audit['events_raw']} "
        f"(cambios efectivos de DFR: {dfr_monthly_audit['effective_rate_changes']}, "
        f"fechas sin cambio DFR: {dfr_monthly_audit['unchanged_event_dates']})"
    )
    print(
        f"  Expansión diaria (ffill): {dfr_monthly_audit['daily_rows_expanded']} días "
        f"({dfr_monthly_audit['daily_start']} a {dfr_monthly_audit['daily_end']})"
    )
    print(
        f"  Serie mensual generada: {dfr_monthly_audit['months_generated']} meses "
        f"(huecos: {dfr_monthly_audit['missing_months']})"
    )


def main() -> None:
    df_dfr_raw, audit_dfr = inspect_and_read_csv(
        "ecb_dfr.csv", value_col="dfr_rate", drop_null_values=False
    )
    # En HICP descartamos explícitamente las 71 filas vacías pre-1997 (1991-01..1996-11)
    df_hicp, audit_hicp = inspect_and_read_csv(
        "euro_hicp.csv", value_col="hicp_yoy", drop_null_values=True
    )
    df_euribor, audit_euribor = inspect_and_read_csv(
        "euribor.csv", value_col="euribor_12m", drop_null_values=False
    )

    # Confirmamos que HICP limpio y Euríbor no tienen meses faltantes ni duplicados mensuales
    for label, df_m in [("euro_hicp.csv", df_hicp), ("euribor.csv", df_euribor)]:
        if df_m["year_month"].duplicated().any():
            raise ValueError(f"Meses duplicados detectados en {label}.")
        missing = find_missing_months(df_m["year_month"])
        if missing:
            raise ValueError(f"Meses faltantes en serie limpia {label}: {missing}")

    df_dfr_monthly, audit_dfr_monthly = build_monthly_dfr(df_dfr_raw)

    audits = {
        "ecb_dfr.csv": audit_dfr,
        "euro_hicp.csv": audit_hicp,
        "euribor.csv": audit_euribor,
    }
    print_ingestion_audit(audits, audit_dfr_monthly)
    create_schema_and_load(df_dfr_raw, df_hicp, df_euribor, df_dfr_monthly)
    verify_sqlite_against_source(audits, audit_dfr_monthly)
    print(f"\nBase de datos generada y auditada correctamente en: {DB_PATH}")


if __name__ == "__main__":
    main()
