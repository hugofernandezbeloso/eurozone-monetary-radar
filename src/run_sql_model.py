"""
Fase 2: Ejecución del modelado macro en SQL, auditoría de calidad y exportación.

Aplica sql/queries.sql sobre data/radar.db, valida de forma reutilizable que
no existen duplicados ni saltos de calendario antes de confiar en LAG(), audita
nulos, coherencia de métricas y reglas de negocio, y exporta CSV limpios en
UTF-8 (punto decimal '.') a data/processed/ listos para Power BI y análisis.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "radar.db"
SQL_PATH = ROOT_DIR / "sql" / "queries.sql"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

MONTHLY_CSV = PROCESSED_DIR / "macro_monthly.csv"
ANNUAL_CSV = PROCESSED_DIR / "macro_annual.csv"


def check_calendar_continuity_before_lags(conn: sqlite3.Connection) -> dict[str, object]:
    """
    Audita el INNER JOIN base ANTES de confiar en cualquier función LAG(k).
    Regla reutilizable: no fija un número rígido de filas; comprueba 0 duplicados
    y exactamente +1 mes entre filas consecutivas en todo el rango detectado.
    """
    source_counts = {
        table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("ecb_dfr_monthly", "raw_euro_hicp", "raw_euribor")
    }

    join_stats = conn.execute(
        """
        WITH joined AS (
            SELECT
                d.year_month,
                CAST(SUBSTR(d.year_month, 1, 4) AS INTEGER) * 12
                  + CAST(SUBSTR(d.year_month, 6, 2) AS INTEGER) AS month_idx
            FROM ecb_dfr_monthly AS d
            INNER JOIN raw_euro_hicp AS h ON d.year_month = h.year_month
            INNER JOIN raw_euribor   AS e ON d.year_month = e.year_month
        ),
        transitions AS (
            SELECT
                year_month,
                month_idx,
                month_idx - LAG(month_idx, 1) OVER (ORDER BY year_month) AS month_diff
            FROM joined
        )
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT year_month) AS distinct_months,
            MIN(year_month) AS min_ym,
            MAX(year_month) AS max_ym,
            SUM(CASE WHEN month_diff IS NOT NULL AND month_diff != 1 THEN 1 ELSE 0 END) AS gap_count,
            (MAX(month_idx) - MIN(month_idx) + 1) AS expected_span_months
        FROM transitions
        """
    ).fetchone()

    total_rows, distinct_months, min_ym, max_ym, gap_count, expected_span = join_stats
    dup_count = total_rows - distinct_months

    print("=== 1. AUDITORÍA PREVIA DE CRUCE Y CONTINUIDAD DE CALENDARIO (PRE-LAG) ===")
    print(
        f"  Filas antes del cruce: ecb_dfr_monthly={source_counts['ecb_dfr_monthly']} | "
        f"raw_euro_hicp={source_counts['raw_euro_hicp']} | "
        f"raw_euribor={source_counts['raw_euribor']}"
    )
    print(
        f"  Filas tras INNER JOIN: {total_rows} meses ({min_ym} a {max_ym}) | "
        f"Duplicados: {dup_count} | Saltos de mes (diff != 1): {gap_count}"
    )

    if total_rows == 0:
        raise ValueError("El INNER JOIN entre las 3 series devolvió 0 filas.")
    if dup_count != 0:
        raise ValueError(f"Se detectaron {dup_count} meses duplicados en el INNER JOIN.")
    if gap_count != 0 or total_rows != expected_span:
        raise ValueError(
            f"Serie discontinua antes de LAG(): saltos={gap_count}, "
            f"filas={total_rows}, meses esperados en rango={expected_span}."
        )

    print("  [OK] Continuidad mensual verificada: LAG(1/3/6/12) equivale exactamente a 1/3/6/12 meses.")
    return {
        "total_rows": total_rows,
        "min_ym": min_ym,
        "max_ym": max_ym,
    }


def apply_sql_views(conn: sqlite3.Connection) -> None:
    """Ejecuta sql/queries.sql para recrear las vistas v_macro_monthly y v_macro_annual."""
    if not SQL_PATH.exists():
        raise FileNotFoundError(f"No se encontró el script SQL: {SQL_PATH}")
    sql_text = SQL_PATH.read_text(encoding="utf-8")
    conn.executescript(sql_text)


def audit_monthly_view(
    conn: sqlite3.Connection, pre_check: dict[str, object]
) -> pd.DataFrame:
    """Carga v_macro_monthly y valida nulos, identidades matemáticas y reglas de negocio."""
    # Equivalente en R: DBI::dbReadTable(conn, "v_macro_monthly")
    df = pd.read_sql_query("SELECT * FROM v_macro_monthly", conn)
    n_rows = len(df)
    assert n_rows == pre_check["total_rows"], "Descuadre de filas entre INNER JOIN y v_macro_monthly."

    # 1. Validación exacta de nulos esperados por columna (prohibido ocultar o imputar nulos)
    expected_nulls = {
        "year_month": 0,
        "month_end_date": 0,
        "dfr_avg": 0,
        "dfr_eop": 0,
        "changes_in_month": 0,
        "hicp_yoy": 0,
        "euribor_12m": 0,
        "real_rate_approx": 0,
        "market_spread": 0,
        "real_euribor_approx": 0,
        "hicp_gap_to_target": 0,
        "dfr_action": min(1, n_rows),
        "monetary_stance": 0,
        "dfr_chg_1m_pp": min(1, n_rows),
        "dfr_chg_12m_pp": min(12, n_rows),
        "hicp_chg_1m_pp": min(1, n_rows),
        "hicp_chg_12m_pp": min(12, n_rows),
        "euribor_chg_1m_pp": min(1, n_rows),
        "euribor_chg_12m_pp": min(12, n_rows),
        "dfr_avg_lag3": min(3, n_rows),
        "dfr_avg_lag6": min(6, n_rows),
        "dfr_avg_lag12": min(12, n_rows),
        "euribor_lag3": min(3, n_rows),
        "euribor_lag6": min(6, n_rows),
        "euribor_lag12": min(12, n_rows),
        "hicp_lag3": min(3, n_rows),
        "hicp_lag6": min(6, n_rows),
        "hicp_lag12": min(12, n_rows),
    }

    if list(df.columns) != list(expected_nulls.keys()):
        raise ValueError(
            f"Columnas inesperadas en v_macro_monthly.\n"
            f"Esperadas: {list(expected_nulls.keys())}\n"
            f"Recibidas: {list(df.columns)}"
        )

    for col, exp_n in expected_nulls.items():
        actual_n = int(df[col].isna().sum())
        if actual_n != exp_n:
            raise ValueError(
                f"Conteo de nulos inesperado en {col}: esperados={exp_n}, observados={actual_n}."
            )

    # 2. Comprobación fila a fila de identidades matemáticas (tolerancia por ROUND(..., 4))
    max_err_real = float((df["real_rate_approx"] - (df["dfr_avg"] - df["hicp_yoy"])).abs().max())
    max_err_spread = float((df["market_spread"] - (df["euribor_12m"] - df["dfr_avg"])).abs().max())
    max_err_real_eur = float(
        (df["real_euribor_approx"] - (df["euribor_12m"] - df["hicp_yoy"])).abs().max()
    )
    max_err_gap = float((df["hicp_gap_to_target"] - (df["hicp_yoy"] - 2.0)).abs().max())

    for label, err in [
        ("real_rate_approx", max_err_real),
        ("market_spread", max_err_spread),
        ("real_euribor_approx", max_err_real_eur),
        ("hicp_gap_to_target", max_err_gap),
    ]:
        if err > 5.01e-5:
            raise ValueError(f"Error numérico en identidad de {label}: max_abs_err={err}")

    # 3. Coherencia 100 % entre dfr_action y dfr_chg_1m_pp (ambas basadas en dfr_eop)
    mismatched_actions = conn.execute(
        """
        SELECT COUNT(*) FROM v_macro_monthly
        WHERE NOT (
            (dfr_chg_1m_pp IS NULL AND dfr_action IS NULL)
            OR (dfr_chg_1m_pp > 0 AND dfr_action = 'Subida')
            OR (dfr_chg_1m_pp < 0 AND dfr_action = 'Recorte')
            OR (dfr_chg_1m_pp = 0 AND dfr_action = 'Sin cambios')
        )
        """
    ).fetchone()[0]
    assert mismatched_actions == 0, f"Incoherencias en dfr_action: {mismatched_actions}"

    # 4. Coherencia 100 % de monetary_stance con la regla +-0.50 p.p.
    mismatched_stance = conn.execute(
        """
        SELECT COUNT(*) FROM v_macro_monthly
        WHERE NOT (
            (real_rate_approx > 0.50  AND monetary_stance = 'Restrictiva')
            OR (real_rate_approx < -0.50 AND monetary_stance = 'Expansiva')
            OR (real_rate_approx BETWEEN -0.50 AND 0.50 AND monetary_stance = 'Neutral')
        )
        """
    ).fetchone()[0]
    assert mismatched_stance == 0, f"Incoherencias en monetary_stance: {mismatched_stance}"

    # 5. Cuadre de medias base frente a las tablas de origen dentro de la misma ventana
    src_means = conn.execute(
        """
        SELECT AVG(d.dfr_avg), AVG(h.hicp_yoy), AVG(e.euribor_12m)
        FROM ecb_dfr_monthly d
        INNER JOIN raw_euro_hicp h ON d.year_month = h.year_month
        INNER JOIN raw_euribor   e ON d.year_month = e.year_month
        """
    ).fetchone()
    assert math.isclose(float(df["dfr_avg"].mean()), src_means[0], abs_tol=1e-9)
    assert math.isclose(float(df["hicp_yoy"].mean()), src_means[1], abs_tol=1e-9)
    assert math.isclose(float(df["euribor_12m"].mean()), src_means[2], abs_tol=1e-9)

    print("\n=== 2. AUDITORÍA DE v_macro_monthly ===")
    print(
        f"  [OK] Filas={n_rows} | Columnas={len(df.columns)} | "
        f"Rango={df['year_month'].min()} a {df['year_month'].max()}"
    )
    print(
        "  [OK] Nulos verificados por columna: 0 en base/métricas, "
        "1 en dfr_action/chg_1m, 3 en lag3, 6 en lag6, 12 en lag12/chg_12m."
    )
    print(
        f"  [OK] Identidades fila a fila (error máx. por ROUND 4 dec.): "
        f"real_rate={max_err_real:.6f}, spread={max_err_spread:.6f}, "
        f"real_euribor={max_err_real_eur:.6f}, gap_target={max_err_gap:.6f}"
    )

    stance_counts = df["monetary_stance"].value_counts().to_dict()
    action_counts = df["dfr_action"].value_counts(dropna=False).to_dict()
    print(f"  Distribución monetary_stance (+-0.50 p.p.): {stance_counts}")
    print(f"  Distribución dfr_action (sobre dfr_eop):    {action_counts}")

    print("\n=== 3. MUESTRA DE CONTROL ECONÓMICO (MESES CLAVE) ===")
    key_months = ["1999-01", "2022-09", "2022-10", "2023-10", "2026-11"]
    cols_show = [
        "year_month",
        "dfr_avg",
        "dfr_eop",
        "hicp_yoy",
        "euribor_12m",
        "real_rate_approx",
        "market_spread",
        "hicp_gap_to_target",
        "dfr_chg_1m_pp",
        "dfr_action",
        "monetary_stance",
    ]
    sample = df.loc[df["year_month"].isin(key_months), cols_show]
    print(sample.to_string(index=False))

    return df


def audit_annual_view(conn: sqlite3.Connection, df_monthly: pd.DataFrame) -> pd.DataFrame:
    """Carga y audita v_macro_annual, comprobando cierre explícito e indicador is_full_year."""
    df_ann = pd.read_sql_query("SELECT * FROM v_macro_annual", conn)
    assert int(df_ann["months_count"].sum()) == len(df_monthly), (
        "La suma de meses anuales no coincide con las filas de v_macro_monthly."
    )
    assert int(df_ann.isna().sum().sum()) == 0, "Nulos inesperados en v_macro_annual."

    # Comprobación independiente del cierre anual explícito y de is_full_year
    expected_eop = (
        df_monthly.assign(year=df_monthly["year_month"].str.slice(0, 4))
        .sort_values("year_month")
        .groupby("year", as_index=False)
        .agg(exp_eop=("dfr_eop", "last"), exp_months=("year_month", "count"))
    )
    merged = df_ann.merge(expected_eop, on="year", how="inner")
    assert len(merged) == len(df_ann)
    assert (merged["dfr_eop_year_end"] - merged["exp_eop"].round(4)).abs().max() < 1e-9
    assert ((merged["months_count"] == 12).astype(int) == merged["is_full_year"]).all()

    partial_years = df_ann.loc[df_ann["is_full_year"] == 0, ["year", "months_count"]].to_dict(
        orient="records"
    )

    print("\n=== 4. AUDITORÍA DE v_macro_annual ===")
    print(
        f"  [OK] Años={len(df_ann)} ({df_ann['year'].min()} a {df_ann['year'].max()}) | "
        f"Suma meses={int(df_ann['months_count'].sum())} | Nulos=0 | "
        f"Años parciales (is_full_year=0): {partial_years}"
    )
    print(df_ann.tail(5).to_string(index=False))
    return df_ann


def export_and_verify_csv(df: pd.DataFrame, target_path: Path) -> None:
    """
    Exporta un DataFrame en UTF-8 (sin BOM) con separador ',' y punto decimal '.',
    y verifica el archivo resultante leyendo de vuelta desde disco.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Equivalente en R: readr::write_csv(df, target_path)
    df.to_csv(
        target_path,
        index=False,
        encoding="utf-8",
        sep=",",
        decimal=".",
        lineterminator="\n",
    )

    raw_bytes = target_path.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    if has_bom:
        raise ValueError(f"El CSV exportado contiene BOM inesperado: {target_path}")

    # Validación de lectura limpia y comprobación de que ningún número usa coma decimal
    df_back = pd.read_csv(target_path, encoding="utf-8", sep=",", decimal=".")
    assert len(df_back) == len(df), f"Descuadre de filas al releer {target_path.name}"
    assert list(df_back.columns) == list(df.columns), f"Descuadre de columnas en {target_path.name}"

    print(
        f"  [OK] {target_path.relative_to(ROOT_DIR)} | filas={len(df_back)} | "
        f"cols={len(df_back.columns)} | UTF-8 sin BOM | decimal='.'"
    )


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"No existe {DB_PATH}. Ejecuta primero src/load_data.py (Fase 1)."
        )

    with sqlite3.connect(DB_PATH) as conn:
        pre_check = check_calendar_continuity_before_lags(conn)
        apply_sql_views(conn)
        df_monthly = audit_monthly_view(conn, pre_check)
        df_annual = audit_annual_view(conn, df_monthly)

    print("\n=== 5. EXPORTACIÓN Y VERIFICACIÓN EN data/processed/ ===")
    export_and_verify_csv(df_monthly, MONTHLY_CSV)
    export_and_verify_csv(df_annual, ANNUAL_CSV)
    print("\nFase 2 ejecutada y auditada correctamente.")


if __name__ == "__main__":
    main()
