
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue
FROM recharges r
JOIN subscribers s ON r.subscriber_id = s.subscriber_id
JOIN plans p ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
WHERE NOT EXISTS (
    SELECT 1
    FROM recharges r
    WHERE r.subscriber_id = s.subscriber_id
      AND LOWER(r.status) = 'success'
)
ORDER BY s.subscriber_id;


-- Q3: City-wise subscriber ranking
SELECT
    city,
    COUNT(*) AS total_subscribers,
    RANK() OVER (
        ORDER BY COUNT(*) DESC
    ) AS city_rank
FROM subscribers
GROUP BY city
ORDER BY city_rank;


-- Q4: Running total for TP00010
SELECT
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
