-- =============================================================================
-- Fases 2 y 3: Modelado macroeconómico mensual, resumen anual y señales del BCE
-- =============================================================================
-- Construye 3 vistas analíticas reproducibles sobre data/radar.db:
--   1. v_macro_monthly         : tabla maestra mensual unificada (INNER JOIN
--                                sin nulos en DFR, HICP y Euríbor 12M).
--   2. v_macro_annual          : resumen anual con cierre explícito del último
--                                mes observado e indicador de año completo.
--   3. v_macro_monthly_signals : tabla mensual cruzada vía LEFT JOIN por
--                                `year_month` con `ecb_statements_signals`
--                                (preserva el 100 % de filas de v_macro_monthly
--                                y deja NULL en meses sin reunión del BCE).
--
-- Notas metodológicas clave (sin cajas negras):
--   * Frecuencia DFR: se usa `dfr_avg` (media mensual ponderada por días
--     naturales) para el tipo real aproximado, el spread frente al Euríbor 12M
--     (también media mensual) y los retardos de transmisión.
--   * Decisiones y cambios del DFR: `dfr_action`, `dfr_chg_1m_pp` y
--     `dfr_chg_12m_pp` se calculan sobre `dfr_eop` (cierre de mes) para evitar
--     efectos arrastre en meses en los que el BCE no modificó los tipos.
--   * Variaciones: siempre en puntos porcentuales (p.p.), nunca en % relativo
--     (por la presencia de tipos cero/negativos y porque HICP ya es YoY).
--   * Postura monetaria (`monetary_stance`): proxy operativa ex-post basada en
--     `real_rate_approx = dfr_avg - hicp_yoy` con banda neutral de +-0.50 p.p.
--     alrededor de 0 % (NO constituye una estimación econométrica de r*).
--   * Redondeo defensivo: ROUND(..., 4) en restas y agregados para evitar
--     residuos binarios de coma flotante en SQLite y en los CSV exportados.
-- =============================================================================

DROP VIEW IF EXISTS v_macro_monthly_signals;
DROP VIEW IF EXISTS v_macro_annual;
DROP VIEW IF EXISTS v_macro_monthly;

-- -----------------------------------------------------------------------------
-- 1. Vista maestra mensual: v_macro_monthly
-- Equivalente en R (dplyr):
--   ecb_dfr_monthly |>
--     inner_join(raw_euro_hicp, by = "year_month") |>
--     inner_join(raw_euribor,   by = "year_month") |>
--     arrange(year_month) |>
--     mutate(...)
-- -----------------------------------------------------------------------------
CREATE VIEW v_macro_monthly AS
WITH joined AS (
    SELECT
        d.year_month,
        d.month_end_date,
        d.dfr_avg,
        d.dfr_eop,
        d.changes_in_month,
        h.hicp_yoy,
        e.euribor_12m
    FROM ecb_dfr_monthly AS d
    INNER JOIN raw_euro_hicp AS h
        ON d.year_month = h.year_month
    INNER JOIN raw_euribor AS e
        ON d.year_month = e.year_month
),
metrics AS (
    SELECT
        year_month,
        month_end_date,
        dfr_avg,
        dfr_eop,
        changes_in_month,
        hicp_yoy,
        euribor_12m,

        -- Métricas macroeconómicas clave (en puntos porcentuales)
        ROUND(dfr_avg - hicp_yoy, 4)     AS real_rate_approx,
        ROUND(euribor_12m - dfr_avg, 4)  AS market_spread,
        ROUND(euribor_12m - hicp_yoy, 4) AS real_euribor_approx,
        ROUND(hicp_yoy - 2.0, 4)         AS hicp_gap_to_target,

        -- Variaciones a 1m y 12m en puntos porcentuales (equiv. a x - dplyr::lag(x, k))
        -- En el DFR se usa dfr_eop para reflejar decisiones efectivas sin arrastre intra-mes
        ROUND(dfr_eop - LAG(dfr_eop, 1)  OVER (ORDER BY year_month), 4) AS dfr_chg_1m_pp,
        ROUND(dfr_eop - LAG(dfr_eop, 12) OVER (ORDER BY year_month), 4) AS dfr_chg_12m_pp,

        ROUND(hicp_yoy - LAG(hicp_yoy, 1)  OVER (ORDER BY year_month), 4) AS hicp_chg_1m_pp,
        ROUND(hicp_yoy - LAG(hicp_yoy, 12) OVER (ORDER BY year_month), 4) AS hicp_chg_12m_pp,

        ROUND(euribor_12m - LAG(euribor_12m, 1)  OVER (ORDER BY year_month), 4) AS euribor_chg_1m_pp,
        ROUND(euribor_12m - LAG(euribor_12m, 12) OVER (ORDER BY year_month), 4) AS euribor_chg_12m_pp,

        -- Retardos (lags) de 3, 6 y 12 meses sobre las 3 series base
        -- para analizar transmisión monetaria (DFR -> Euríbor -> HICP) y reacción del BCE
        LAG(dfr_avg, 3)  OVER (ORDER BY year_month) AS dfr_avg_lag3,
        LAG(dfr_avg, 6)  OVER (ORDER BY year_month) AS dfr_avg_lag6,
        LAG(dfr_avg, 12) OVER (ORDER BY year_month) AS dfr_avg_lag12,

        LAG(euribor_12m, 3)  OVER (ORDER BY year_month) AS euribor_lag3,
        LAG(euribor_12m, 6)  OVER (ORDER BY year_month) AS euribor_lag6,
        LAG(euribor_12m, 12) OVER (ORDER BY year_month) AS euribor_lag12,

        LAG(hicp_yoy, 3)  OVER (ORDER BY year_month) AS hicp_lag3,
        LAG(hicp_yoy, 6)  OVER (ORDER BY year_month) AS hicp_lag6,
        LAG(hicp_yoy, 12) OVER (ORDER BY year_month) AS hicp_lag12
    FROM joined
)
SELECT
    year_month,
    month_end_date,
    dfr_avg,
    dfr_eop,
    changes_in_month,
    hicp_yoy,
    euribor_12m,
    real_rate_approx,
    market_spread,
    real_euribor_approx,
    hicp_gap_to_target,

    -- Decisión mensual del BCE según cambio de cierre de mes (NULL solo en el primer mes)
    CASE
        WHEN dfr_chg_1m_pp IS NULL THEN NULL
        WHEN dfr_chg_1m_pp > 0     THEN 'Subida'
        WHEN dfr_chg_1m_pp < 0     THEN 'Recorte'
        ELSE 'Sin cambios'
    END AS dfr_action,

    -- Postura monetaria: proxy ex-post basada en real_rate_approx (banda neutral +-0.50 p.p.)
    -- Nota: no equivale a una estimación econométrica del tipo natural no observado (r*).
    CASE
        WHEN real_rate_approx > 0.50  THEN 'Restrictiva'
        WHEN real_rate_approx < -0.50 THEN 'Expansiva'
        ELSE 'Neutral'
    END AS monetary_stance,

    dfr_chg_1m_pp,
    dfr_chg_12m_pp,
    hicp_chg_1m_pp,
    hicp_chg_12m_pp,
    euribor_chg_1m_pp,
    euribor_chg_12m_pp,
    dfr_avg_lag3,
    dfr_avg_lag6,
    dfr_avg_lag12,
    euribor_lag3,
    euribor_lag6,
    euribor_lag12,
    hicp_lag3,
    hicp_lag6,
    hicp_lag12
FROM metrics
ORDER BY year_month;

-- -----------------------------------------------------------------------------
-- 2. Vista resumen anual: v_macro_annual
-- Obtiene explícitamente dfr_eop_year_end del último year_month disponible de
-- cada año mediante ROW_NUMBER(), sin depender del orden implícito de GROUP BY.
-- Equivalente en R: group_by(year) |> summarise(..., dfr_eop_year_end = last(dfr_eop, order_by = year_month))
-- -----------------------------------------------------------------------------
CREATE VIEW v_macro_annual AS
WITH ranked_year_end AS (
    SELECT
        SUBSTR(year_month, 1, 4) AS year,
        dfr_eop AS dfr_eop_year_end,
        ROW_NUMBER() OVER (
            PARTITION BY SUBSTR(year_month, 1, 4)
            ORDER BY year_month DESC
        ) AS rn
    FROM v_macro_monthly
),
annual_agg AS (
    SELECT
        SUBSTR(year_month, 1, 4) AS year,
        COUNT(*) AS months_count,
        CASE WHEN COUNT(*) = 12 THEN 1 ELSE 0 END AS is_full_year,
        ROUND(AVG(dfr_avg), 4)             AS dfr_avg_mean,
        SUM(changes_in_month)              AS dfr_changes_total,
        ROUND(AVG(hicp_yoy), 4)            AS hicp_yoy_mean,
        ROUND(AVG(hicp_gap_to_target), 4)  AS hicp_gap_to_target_mean,
        ROUND(AVG(euribor_12m), 4)         AS euribor_12m_mean,
        ROUND(AVG(real_rate_approx), 4)    AS real_rate_approx_mean,
        ROUND(AVG(market_spread), 4)       AS market_spread_mean,
        ROUND(AVG(real_euribor_approx), 4) AS real_euribor_approx_mean
    FROM v_macro_monthly
    GROUP BY SUBSTR(year_month, 1, 4)
)
SELECT
    a.year,
    a.months_count,
    a.is_full_year,
    a.dfr_avg_mean,
    ROUND(y.dfr_eop_year_end, 4) AS dfr_eop_year_end,
    a.dfr_changes_total,
    a.hicp_yoy_mean,
    a.hicp_gap_to_target_mean,
    a.euribor_12m_mean,
    a.real_rate_approx_mean,
    a.market_spread_mean,
    a.real_euribor_approx_mean
FROM annual_agg AS a
INNER JOIN ranked_year_end AS y
    ON a.year = y.year
   AND y.rn = 1
ORDER BY a.year;

-- -----------------------------------------------------------------------------
-- 3. Vista maestra mensual con señales de comunicados BCE: v_macro_monthly_signals
-- Cruce LEFT JOIN por `year_month` (relación 1:0..1 garantizada por UNIQUE en
-- ecb_statements_signals.year_month y auditada con check de 0 duplicados).
-- Los meses sin reunión del BCE conservan NULL en las columnas de señal
-- (nunca se imputa 0.0 porque 0.0 significa tono 'Neutral', no ausencia de dato).
-- Equivalente en R (dplyr):
--   v_macro_monthly |>
--     left_join(ecb_statements_signals, by = "year_month") |>
--     mutate(has_ecb_statement = as.integer(!is.na(meeting_date)))
-- -----------------------------------------------------------------------------
CREATE VIEW v_macro_monthly_signals AS
SELECT
    m.year_month,
    m.month_end_date,
    m.dfr_avg,
    m.dfr_eop,
    m.changes_in_month,
    m.hicp_yoy,
    m.euribor_12m,
    m.real_rate_approx,
    m.market_spread,
    m.real_euribor_approx,
    m.hicp_gap_to_target,
    m.dfr_action,
    m.monetary_stance,
    m.dfr_chg_1m_pp,
    m.dfr_chg_12m_pp,
    m.hicp_chg_1m_pp,
    m.hicp_chg_12m_pp,
    m.euribor_chg_1m_pp,
    m.euribor_chg_12m_pp,
    m.dfr_avg_lag3,
    m.dfr_avg_lag6,
    m.dfr_avg_lag12,
    m.euribor_lag3,
    m.euribor_lag6,
    m.euribor_lag12,
    m.hicp_lag3,
    m.hicp_lag6,
    m.hicp_lag12,

    -- Señales estructuradas del Monetary Policy Statement del BCE (Fase 3)
    CASE WHEN s.meeting_date IS NOT NULL THEN 1 ELSE 0 END AS has_ecb_statement,
    s.meeting_date,
    s.word_count AS statement_word_count,
    s.tone_score,
    s.tone_label,
    s.inflation_risk,
    s.growth_risk,
    s.credit_financing_tone,
    s.quotes_verified_pct,
    s.executive_summary_es
FROM v_macro_monthly AS m
LEFT JOIN ecb_statements_signals AS s
    ON m.year_month = s.year_month
ORDER BY m.year_month;
