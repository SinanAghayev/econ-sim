# The economic model (economy v2)

Everything below is configurable in `econsim/config.py` (`EconomyConfig` unless noted).
Money amounts are nominal, in each country's own currency. Every country starts with the same daily wage (`base_wage = 100`).

## One day

1. The currency market updates exchange rates. Firms produce with the workers they have.
2. Each central bank mints its money growth for the day and gives it to its government.
3. Households shop (in random order), then governments buy.
4. Firms and governments pay wages (income tax withheld). Firms pay dividends to their owners.
5. Rule-based firms review prices and plan their workforce, the AI sets its own, and hiring and firing happen.
6. Every `period_days` (30): CPI, inflation, GDP and unemployment are closed for the period, central banks set money growth, and wages adjust.

Each episode starts with a warm-up (`SimConfig.warmup_days`, 180) run by the rule-based economy. Statistics restart afterwards.

## Money: the ledger

Every holder of money has an `Account` in one currency:
- households
- firms
- governments
- the currency dealer

Money is created only by `mint` (starting balances, central-bank money growth) and destroyed only by `burn`. Every payment is a `transfer` between two accounts in the same currency.

`world.audit()` checks that, for every currency, the balances add up exactly to its supply and none is negative.

## Products, firms and competition

- **Products:** there are `product_count` products. Each has a **productivity** (units per worker-day, log-uniform in `productivity_range`) and a consumer type: households only, government only, or both.
- **Firms:** each firm (a `Service`) sells one product. Its productivity is the product's productivity × the country's `productivity_factor` (by prosperity) × a ±20% firm factor.
- **Varied competition:** every product gets one seller, and the rest are spread with Zipf-like popularity. So some products are crowded and several have a single seller.
- **Output and cost:** output = `workers × productivity` per day. **Unit cost** = `wage / productivity`, so there is no free production.
- **Firm cash:** revenue goes to the firm's own account. The firm pays wages from it and keeps `cash_reserve_days` of wages. It pays `dividend_rate` of the excess per day to its owner.
- **Pricing (sticky markup):** each day, with probability `reprice_probability`, a firm looks at its days of stock.
  - Above 1.25 × `target_inventory_days`, the markup falls by `markup_step`. Below 0.75 ×, it rises.
  - The markup stays within [`min_markup`, `max_markup`].
  - Price then moves at most `max_price_step` toward `markup × unit cost`.
- **Workforce:** a firm aims to produce expected demand plus a correction toward its target inventory. It keeps at least one worker unless it is drowning in stock.
  - Hiring and firing move at most `max_hire_rate` of the workforce per day.
  - Hiring needs cash for 3 days of wages.
  - An owner whose firm has run out of workers and cash puts savings back in (`restart_capital_days`).
- **Measured demand:** purchase attempts, including empty-shelf attempts (`unmet_today`).

## Households

- **Jobs:** a person is an **owner** (income = dividends), a **private worker** or a **government worker** (income = wage), or **unemployed** (no income; there are no benefits).
- **Budget (buffer-stock saving):** `c × expected income + c_w × (savings − buffer_days × income)`, limited to what they hold. Expected income is a moving average.
- **Tastes:** each person has a lasting taste for each product, drawn from age and gender affinities plus personal noise.
- **Wanting a product:** the chance of wanting a product on a given day is `taste × exp(−k × price / income)`, with daily noise. Every product therefore has a downward-sloping demand curve.
- **Shopping:** products are visited in random order. People buy at most one unit of each product per day, within their budget.
- **Choosing a seller:** random, weighted by `(price / cheapest)^−β`, using the local price including the tariff. If the shelf is empty, that counts as unmet demand and they try one other seller.

## Government

- **Revenue:** flat `income_tax` on wages and dividends, plus import tariffs (drawn per product in [0, `max_tariff`]; domestic goods are never tariffed), plus new money from the central bank.
- **Government jobs:** it employs about `gov_employment_share` of the labour force at the national wage, if it can afford them. Government workers have no productive role yet; they are simply paid.
- **Purchases:** it keeps a wage reserve and spends `gov_purchase_rate` of the rest each day on products it may buy, taking the cheapest offer. It pays no tariffs, since it would be paying itself.

## Central bank and wages

- **Money growth rule:** `g = target + policy_sensitivity × (target − recent inflation)`, within [0, `max_money_growth`]. Recent inflation is annualised over the last three periods.
- **Wages:** each period, wages change by `wage_indexation × recent inflation + wage_unemployment_sensitivity × (natural rate − unemployment)`. Rises are capped at `max_wage_step` and cuts at `max_wage_cut` (wages are sticky downwards).

## Exchange rates

- **Currency dealer:** holds a stock of every currency (`fx_reserve_share` of each money supply at the start).
- **Cross-border purchases:** a purchase from abroad pays the buyer's currency to the dealer, and the dealer pays the seller in theirs. If the dealer is short of a currency, the purchase fails and counts as unmet demand.
- **Values:** each currency has a `value`. The rate from A to B is `value_A / value_B`, which is consistent in both directions and around any loop.
- **Daily adjustment:** each value moves against yesterday's net selling of that currency (`fx_flow_speed`) and, weakly, against the dealer's stock imbalance (`fx_stock_speed`). Moves are limited to `fx_max_daily_move`, then values are re-centred.
- **Starting point:** values start at purchasing-power parity, so more productive countries have stronger currencies.

## Statistics (per country, per period)

- **CPI:** a chained Paasche index of what residents actually bought (per firm's offer, local price including tariff): `Σ p_t q_t / Σ p_{t−1} q_t`.
- **Inflation:** annualised over the last year (dashboard) and over the last three periods (policy).
- **GDP:** C + G + X − M, per period, in local currency.
  - C: household spending, including imports and tariffs
  - G: government purchases plus government wages
  - X: domestic firms' sales abroad
  - M: purchases from abroad before tariffs
- **Unemployment:** the unemployed share of the labour force (everyone who doesn't own a firm).

## The AI seller

- **Setup:** person 0 owns three firms, each in a product with at least `ai_min_competitors` (2) rule-based rivals. The AI's service IDs are random.
- **Same rules:** it pays wages, hires from the same labour market and faces the same buyers. It only replaces rule-based pricing and workforce planning.
- **Actions (per firm):**
  - Price change of up to ±`max_price_change` (10%) a day, kept within `ai_price_bounds` × unit cost.
  - An output target from 1/3× to 3× expected demand, which sets its target workforce.
- **Observations (12 per firm, real terms, running-normalised):**
  - price ÷ unit cost, and price ÷ rivals' average price
  - days of stock
  - sales and unmet demand, and the share of demand served
  - workers, cash in days of wages
  - market share
  - inflation
  - last price change
  - owner savings in days of wages
- **Reward:** daily profit in days of wages, divided by the running spread of profits and clipped to ±5.
  - The original shaping terms still exist but are off by default (`SimConfig.ai_reward_shaping = 0`). They paid for volume and for holding stock, not for making money.
- **Reward scaling for the critic:** rewards are divided by the running spread of discounted returns and clipped to ±10 (`PPOConfig.normalize_rewards`), so value targets stay small.
- **Exploration:** the policy starts near "change nothing" (small initial mean) with a low action spread (`PPOConfig.init_log_std = −1`, std ≈ 0.37).
- **Bankruptcy:** the episode ends with a penalty (`ai_bankruptcy_penalty`) if the AI's wealth drops below `ai_bankruptcy_days` of wages, or if all its firms sit with no workers and no stock for `ai_idle_days`.
- **Evaluation:** every `eval_every`-th episode (default 5) uses the policy's mean action, with no exploration and no learning. The dashboard's learning panel plots the AI's profit per firm-day (in days of wages) against its rivals', with evaluation episodes as dots. Success means the evaluation dots rising above the rivals' line.

## Rough behaviour

Five seeds (1, 2, 3, 4, 6), with the default world after warm-up:
- **Inflation:** yearly medians of 0.7–2.9%. Individual countries swing between about −10% and +11%.
- **Unemployment:** median about 5–7%, with month-to-month spikes in small countries (about 130 workers each).

The model is a toy. It's calibrated to behave sensibly, not to match a real economy.
