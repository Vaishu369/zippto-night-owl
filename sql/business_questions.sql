-- =============================================================================
-- ZIPTTO NIGHT OWL - ALL 12 BUSINESS QUESTIONS (DUCKDB SQL)
-- =============================================================================
-- Source files: data/raw/orders.csv, customers.csv, stores.csv, riders.csv,
--               experiment_assignment.csv, cost_rider_by_hour.csv
-- Definitions (questions.md & cost_sheet.json):
--   - Night order  : created_at_ist hour IN (0, 1, 2, 3) [00:00 - 03:59:59 IST]
--   - Day order    : all other hours
--   - Since launch : created_at_ist >= TIMESTAMP '2026-09-28 00:00:00' (IST)
--   - Clean pop.   : delivered, non-test, deduplicated orders (refunds linked
--                    via stripped '-R' suffix; never counted as orders)
--   - Net Revenue  : 0.22 * (GMV - discount) + delivery_fee
--   - CM           : Net Revenue - rider_cost - 7.0 - allocated_night_store_cost
--   - Store cost   : 2300.0 per night-enabled store-night since launch (even 0-order)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- BASE CTEs (reusable staging layer in DuckDB)
-- -----------------------------------------------------------------------------
-- Note: src/analysis.py loads the raw CSVs into DuckDB views:
--   raw_orders (loaded with types={'created_at': 'VARCHAR'} to preserve literal 'Z'),
--   raw_customers, raw_stores, raw_riders, raw_exp, raw_rider_costs
-- and executes each marked query block (-- @Q1 .. -- @Q12) independently.

-- @CLEAN_SETUP
CREATE OR REPLACE TEMP TABLE stg_orders AS
WITH normalized AS (
    SELECT
        order_id,
        customer_id,
        store_id,
        rider_id,
        CASE LOWER(TRIM(city))
            WHEN 'bengaluru' THEN 'Bengaluru'
            WHEN 'bangalore' THEN 'Bengaluru'
            WHEN 'blr'       THEN 'Bengaluru'
            WHEN 'mumbai'    THEN 'Mumbai'
            WHEN 'bombay'    THEN 'Mumbai'
            WHEN 'gurugram'  THEN 'Gurugram'
            WHEN 'gurgaon'   THEN 'Gurugram'
            WHEN 'hyderabad' THEN 'Hyderabad'
            WHEN 'hyd'       THEN 'Hyderabad'
        END AS city,
        city AS city_raw,
        CASE
            WHEN source_system = 'legacy_pos' OR ENDS_WITH(created_at, 'Z')
                THEN CAST(CAST(created_at AS TIMESTAMPTZ) AT TIME ZONE 'Asia/Kolkata' AS TIMESTAMP)
            ELSE CAST(created_at AS TIMESTAMP)
        END AS created_at_ist,
        (source_system = 'legacy_pos' OR ENDS_WITH(created_at, 'Z')) AS is_utc_raw,
        source_system,
        status,
        CAST(gmv AS DOUBLE) AS gmv,
        CAST(discount AS DOUBLE) AS discount,
        CAST(delivery_fee AS DOUBLE) AS delivery_fee,
        COALESCE(promo_code, 'NONE') AS promo_code,
        CAST(promised_minutes AS INTEGER) AS promised_minutes,
        CAST(delivered_minutes AS INTEGER) AS delivered_minutes,
        CAST(is_test AS BOOLEAN) AS is_test
    FROM raw_orders
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY
                CASE WHEN city = city_raw THEN 0 ELSE 1 END,
                CASE WHEN source_system = 'app' THEN 0 ELSE 1 END
        ) AS rn
    FROM normalized
)
SELECT * EXCLUDE (rn)
FROM ranked
WHERE rn = 1;

CREATE OR REPLACE TEMP TABLE clean_orders AS
WITH delivered AS (
    SELECT *
    FROM stg_orders
    WHERE status = 'DELIVERED' AND NOT is_test
),
refunds_agg AS (
    SELECT
        REGEXP_REPLACE(order_id, '-R$', '') AS parent_order_id,
        SUM(-gmv) AS refund_amount,
        COUNT(*) AS refund_row_count
    FROM stg_orders
    WHERE status = 'REFUNDED' AND NOT is_test
    GROUP BY 1
),
enriched AS (
    SELECT
        d.order_id,
        d.customer_id,
        d.store_id,
        d.rider_id,
        d.city,
        d.created_at_ist,
        CAST(d.created_at_ist AS DATE) AS order_date,
        EXTRACT(HOUR FROM d.created_at_ist)::INTEGER AS order_hour,
        (EXTRACT(HOUR FROM d.created_at_ist) IN (0, 1, 2, 3)) AS is_night,
        (d.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS since_launch,
        d.gmv,
        d.discount,
        d.delivery_fee,
        COALESCE(r.refund_amount, 0.0) AS refund_amount,
        d.gmv - COALESCE(r.refund_amount, 0.0) AS net_gmv,
        d.promo_code,
        d.promised_minutes,
        d.delivered_minutes,
        (d.delivered_minutes <= d.promised_minutes) AS is_on_time,
        s.night_enabled,
        e.experiment_group,
        rc.rider_cost_per_order AS rider_cost,
        7.0 AS packaging_cost,
        0.22 * (d.gmv - d.discount) + d.delivery_fee AS net_revenue
    FROM delivered d
    LEFT JOIN refunds_agg r ON d.order_id = r.parent_order_id
    LEFT JOIN raw_stores s ON d.store_id = s.store_id
    LEFT JOIN raw_exp e ON d.customer_id = e.customer_id
    LEFT JOIN raw_rider_costs rc ON EXTRACT(HOUR FROM d.created_at_ist)::INTEGER = rc.hour
),
store_night_grid AS (
    SELECT
        s.store_id,
        s.city,
        CAST(gs.dt AS DATE) AS order_date,
        2300.0 AS fixed_store_cost
    FROM raw_stores s
    CROSS JOIN generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) AS gs(dt)
    WHERE s.night_enabled = TRUE
),
store_night_counts AS (
    SELECT
        store_id,
        order_date,
        COUNT(*) AS night_orders_in_sn
    FROM enriched
    WHERE since_launch AND is_night
    GROUP BY 1, 2
),
store_night_alloc AS (
    SELECT
        g.store_id,
        g.order_date,
        g.fixed_store_cost,
        COALESCE(c.night_orders_in_sn, 0) AS night_orders_in_sn,
        CASE
            WHEN COALESCE(c.night_orders_in_sn, 0) > 0
                THEN g.fixed_store_cost / c.night_orders_in_sn
            ELSE 0.0
        END AS allocated_store_cost_per_order
    FROM store_night_grid g
    LEFT JOIN store_night_counts c
        ON g.store_id = c.store_id AND g.order_date = c.order_date
)
SELECT
    e.*,
    CASE
        WHEN e.since_launch AND e.is_night THEN COALESCE(sn.allocated_store_cost_per_order, 0.0)
        ELSE 0.0
    END AS allocated_night_store_cost,
    e.net_revenue - e.rider_cost - e.packaging_cost - (
        CASE
            WHEN e.since_launch AND e.is_night THEN COALESCE(sn.allocated_store_cost_per_order, 0.0)
            ELSE 0.0
        END
    ) AS contribution_margin
FROM enriched e
LEFT JOIN store_night_alloc sn
    ON e.store_id = sn.store_id AND e.order_date = sn.order_date;


-- @Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders_16w
FROM clean_orders;


-- @Q2: What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
WITH city_gmv AS (
    SELECT
        city,
        COUNT(*) AS orders,
        ROUND(SUM(gmv), 2) AS gross_gmv,
        ROUND(SUM(refund_amount), 2) AS refunded_gmv,
        ROUND(SUM(net_gmv), 2) AS net_gmv
    FROM clean_orders
    WHERE since_launch
    GROUP BY city
)
SELECT
    RANK() OVER (ORDER BY net_gmv DESC) AS city_rank,
    city,
    orders,
    gross_gmv,
    refunded_gmv,
    net_gmv
FROM city_gmv
ORDER BY city_rank;


-- @Q3: What share of orders since launch are night orders (%)?
SELECT
    COUNT(*) AS total_orders_since_launch,
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    SUM(CASE WHEN NOT is_night THEN 1 ELSE 0 END) AS day_orders,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_order_share_pct
FROM clean_orders
WHERE since_launch;


-- @Q4: What is the average order value (GMV) of night and day orders since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv,
    ROUND(AVG(net_gmv), 2) AS avg_net_gmv
FROM clean_orders
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;


-- @Q5: What is the on-time % (delivered within promised minutes) for night and day since launch?
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) AS on_time_orders,
    ROUND(100.0 * SUM(CASE WHEN is_on_time THEN 1 ELSE 0 END) / COUNT(*), 4) AS on_time_pct
FROM clean_orders
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;


-- @Q6: What is the contribution margin per order for night and day orders since launch?
-- Includes all night-enabled store-nights (even zero-order store-nights) in fixed cost.
WITH store_night_totals AS (
    SELECT
        COUNT(*) * 2300.0 AS total_night_store_cost
    FROM raw_stores s
    CROSS JOIN generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) AS gs(dt)
    WHERE s.night_enabled = TRUE
),
period_agg AS (
    SELECT
        CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
        COUNT(*) AS orders,
        SUM(net_revenue) AS total_net_revenue,
        SUM(rider_cost) AS total_rider_cost,
        SUM(packaging_cost) AS total_packaging_cost,
        SUM(net_revenue - rider_cost - packaging_cost) AS cm_before_store
    FROM clean_orders
    WHERE since_launch
    GROUP BY 1
)
SELECT
    p.period,
    p.orders,
    ROUND(p.total_net_revenue / p.orders, 2) AS net_revenue_per_order,
    ROUND(p.total_rider_cost / p.orders, 2) AS rider_cost_per_order,
    ROUND(p.total_packaging_cost / p.orders, 2) AS packaging_cost_per_order,
    ROUND(
        CASE WHEN p.period = 'Night' THEN st.total_night_store_cost / p.orders ELSE 0.0 END,
        2
    ) AS night_store_cost_per_order,
    ROUND(
        (p.cm_before_store - CASE WHEN p.period = 'Night' THEN st.total_night_store_cost ELSE 0.0 END) / p.orders,
        2
    ) AS cm_per_order
FROM period_agg p
CROSS JOIN store_night_totals st
ORDER BY p.period DESC;


-- @Q7: Which city has the most negative contribution margin per night order?
WITH city_store_nights AS (
    SELECT
        city,
        COUNT(*) * 56 * 2300.0 AS city_total_night_store_cost
    FROM raw_stores
    WHERE night_enabled = TRUE
    GROUP BY city
),
city_night AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(net_revenue - rider_cost - packaging_cost) AS cm_before_store
    FROM clean_orders
    WHERE since_launch AND is_night
    GROUP BY city
)
SELECT
    RANK() OVER (ORDER BY (n.cm_before_store - csn.city_total_night_store_cost) / n.night_orders ASC) AS worst_rank,
    n.city,
    n.night_orders,
    ROUND((n.cm_before_store - csn.city_total_night_store_cost) / n.night_orders, 2) AS cm_per_night_order,
    ROUND(n.cm_before_store - csn.city_total_night_store_cost, 2) AS total_night_cm
FROM city_night n
JOIN city_store_nights csn ON n.city = csn.city
ORDER BY cm_per_night_order ASC;


-- @Q8: Night repeat rate: of customers with >=1 night order since launch, % with >=2.
WITH cust_night AS (
    SELECT
        customer_id,
        COUNT(*) AS night_order_count
    FROM clean_orders
    WHERE since_launch AND is_night
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_order_count >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_order_count >= 2 THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_repeat_rate_pct
FROM cust_night;


-- @Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 4) AS refund_rate_pct
FROM clean_orders
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;


-- @Q10: How many duplicate order rows were removed?
WITH counts AS (
    SELECT
        (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
        (SELECT COUNT(DISTINCT order_id) FROM raw_orders) AS unique_order_ids
)
SELECT
    raw_rows,
    unique_order_ids,
    (raw_rows - unique_order_ids) AS duplicate_order_rows_removed
FROM counts;


-- @Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS total_raw_rows,
    SUM(CASE WHEN source_system = 'legacy_pos' OR ENDS_WITH(created_at, 'Z') THEN 1 ELSE 0 END) AS raw_utc_rows,
    ROUND(
        100.0 * SUM(CASE WHEN source_system = 'legacy_pos' OR ENDS_WITH(created_at, 'Z') THEN 1 ELSE 0 END) / COUNT(*),
        4
    ) AS raw_utc_pct
FROM raw_orders;


-- @Q12: Experiment: night orders per assigned user (free_delivery vs control) & % lift.
WITH user_night AS (
    SELECT
        e.customer_id,
        e.experiment_group,
        COALESCE(COUNT(o.order_id), 0) AS night_orders
    FROM raw_exp e
    LEFT JOIN clean_orders o
        ON e.customer_id = o.customer_id
        AND o.since_launch
        AND o.is_night
    GROUP BY 1, 2
),
grp AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        AVG(night_orders) AS night_orders_per_user
    FROM user_night
    GROUP BY 1
)
SELECT
    experiment_group,
    assigned_users,
    total_night_orders,
    ROUND(night_orders_per_user, 6) AS night_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) OVER ()
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER ()
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER (),
        4
    ) AS pct_lift_free_vs_control
FROM grp
ORDER BY experiment_group DESC;
