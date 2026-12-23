# Order flow imbalance and short-term price changes on Nasdaq

A test, on real Nasdaq order book data, of the main finding of Cont, Kukanov and Stoikov (2014), "The Price
Impact of Order Book Events": over short intervals, the change in the mid price is close to a straight-line
function of the *order flow imbalance* at the best bid and ask, and the slope of that line is smaller for stocks
with more shares resting at the best prices.

## Key results

{{table: key_results}}

Every number quoted to digits below, and every count, is filled in by code from the files in `results/` (see
[How to reproduce](#how-to-reproduce)). The sentences that sum the numbers up in words are fixed text,
checked against them.
Numbers are printed to a fixed number of digits; the files keep every digit.

## The question

1. Does the order flow imbalance of a 10 second window explain the mid price change of the same window, stock by
   stock, with a positive slope? How much of the variance (R²)?
2. Is the slope smaller where the book is deeper, as the paper's rule slope = c / depth^λ says?
3. Does a line fitted in the first half of the day still fit in the second half?
4. Does the imbalance of one window say anything about the price change of the *next* window?
5. How does the same measurement look on a simulated exchange (QuantLab)?

## Data

| | Main day | Second day |
| --- | --- | --- |
| Date | Wednesday 27 March 2019 | Thursday 21 June 2012 |
| Source | Nasdaq's public TotalView-ITCH 5.0 sample file | LOBSTER's free level 10 sample files |
| What it is | Every message of the exchange for the day; the order books are rebuilt in this repository | Message and order book files already built by LOBSTER |
| Stocks | AAPL, AMZN, GOOG, INTC, MSFT | the same five |

**Main day.** `{{order_books: source / source_url}}`
({{order_books: source / bytes | ,d}} bytes, SHA-256 `{{order_books: source / sha256}}`, downloaded
{{order_books: source / downloaded_at_utc}}). The file holds {{order_books: file / total_messages | ,d}} messages
for every security traded on Nasdaq that day. It is stored compressed, unpacked as a stream while it is read, and
only the messages of the five stocks are kept, so the decompressed file ({{order_books: file / total_bytes | ,d}} bytes) never sits on disk.

**Why this day.** Nasdaq publishes sample files for only some days. `ofi.day_choice` screens every one whose name states its full
date
with a fixed rule: {{day_choice: rule}}. The Federal Reserve's meeting calendar and each company's earnings
filings (Form 8-K, Item 2.02, from the SEC) are downloaded and saved for the screen. {{table: days_passing}}
(`results/day_choice.json` lists each day and why it fails); the earliest of them, {{day_choice: days_that_pass / 0}},
was taken and fixed in `ofi.config` before any result was computed. The screen is a first filter,
not a full news check.

**Second day, and a note on LOBSTER.** The original plan was LOBSTER's free samples alone. The address usually
given for them, `{{lobster_files: pages / present_site_page.html / source_url}}`, no longer serves the samples
page: on {{lobster_files: pages / present_site_page.html / downloaded_at_utc}} it returned a
{{lobster_files: pages / present_site_page.html / bytes}}-byte shell of LOBSTER's new web application with no
download links. The old page is still served at `{{lobster_files: pages / samples_page.html / source_url}}`, and
the sample files it lists still download without a login, so they are used here as a second, independent day.
Both pages are saved, with their fingerprints, by `ofi.lobster`. The samples are a single day from 2012, picked by
LOBSTER; that day could not be screened by the rule above, which is one reason it is the second day and not the
main one. The address, size, download time and SHA-256 of every file are in `data/manifest.json` and
`results/lobster_files.json`:

| Stock | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| AAPL | `{{lobster_files: stocks / AAPL / file / source_url}}` | {{lobster_files: stocks / AAPL / file / bytes | ,d}} | `{{lobster_files: stocks / AAPL / file / sha256}}` |
| AMZN | `{{lobster_files: stocks / AMZN / file / source_url}}` | {{lobster_files: stocks / AMZN / file / bytes | ,d}} | `{{lobster_files: stocks / AMZN / file / sha256}}` |
| GOOG | `{{lobster_files: stocks / GOOG / file / source_url}}` | {{lobster_files: stocks / GOOG / file / bytes | ,d}} | `{{lobster_files: stocks / GOOG / file / sha256}}` |
| INTC | `{{lobster_files: stocks / INTC / file / source_url}}` | {{lobster_files: stocks / INTC / file / bytes | ,d}} | `{{lobster_files: stocks / INTC / file / sha256}}` |
| MSFT | `{{lobster_files: stocks / MSFT / file / source_url}}` | {{lobster_files: stocks / MSFT / file / bytes | ,d}} | `{{lobster_files: stocks / MSFT / file / sha256}}` |

Raw data is never committed. It is downloaded by the code, and every later run checks what it reads against the
recorded fingerprints.

## Method

**Part 0: rebuilding the order books (main day only).** An ITCH file is a list of messages: add an order,
execute part of it, cancel part of it, delete it, replace it. `ofi.book` keeps every live order and `ofi.build` writes, after each
event (a replacement is two), the ten best prices and sizes on each side. Prices are integers in ten-thousandths of a dollar
(one tick, a cent, is 100 units); times are nanoseconds after midnight. The books are then checked without
reference to any outside source (`results/day_checks.json`): in regular hours, {{table: day_check_sentence}}. The last of these checks
looks only at the ten visible levels and cannot check the first row of a LOBSTER file. A check of this kind can show that decoding is wrong; it cannot prove it
right.

**Part 1: the hours kept.** The regular session is 09:30 to 16:00. The first and last 30 minutes are dropped,
leaving 10:00 to 15:30, because the open and the close are different regimes: on the main day the median stock
has a spread {{session_profile: days / 2019-03-27 / median_across_stocks_relative_to_kept / first_part / spread_ticks | .2f}}
times as wide and trades {{session_profile: days / 2019-03-27 / median_across_stocks_relative_to_kept / first_part / shares_executed_per_minute | .2f}}
times as many shares a minute in the first half hour as in the hours kept, and the last half hour runs into
the closing auction ({{session_profile: days / 2019-03-27 / median_across_stocks_relative_to_kept / last_part / shares_executed_per_minute | .2f}}
times the shares a minute; {{session_profile: days / 2012-06-21 / median_across_stocks_relative_to_kept / last_part / shares_executed_per_minute | .2f}}
times on the second day). One line fitted through all three regimes would describe none of them. The cut was
fixed before any regression was run, and the results are also reported for cuts of 0, 15 and 60 minutes.

![The session minute by minute](figures/session_profile.png)

**Part 2: order flow imbalance.** Write the best bid price and size as P^b, q^b and the best ask as P^a, q^a.
The n-th event changes the quotes from state n-1 to state n and contributes

    e_n =   q^b_n     if P^b_n >= P^b_(n-1)        (bid price held or rose: the new bid size counts as demand added)
          - q^b_(n-1) if P^b_n <= P^b_(n-1)        (bid price held or fell: the old bid size counts as demand removed)
          - q^a_n     if P^a_n <= P^a_(n-1)        (ask price held or fell: the new ask size counts as supply added)
          + q^a_(n-1) if P^a_n >= P^a_(n-1)        (ask price held or rose: the old ask size counts as supply removed)

When a price is unchanged both of its lines apply, and the two together give the change in size. The order flow
imbalance of a window is the sum of e_n over its events. It is positive when buying pressure at the best prices
grew (more bids, fewer offers) and negative when selling pressure grew. A worked example with five events is in
the docstring of `ofi.imbalance` and is one of the tests.

Windows are half-open, [start, end). The price change of a window is the mid price in force at its end minus the
mid price in force at its start, in ticks; "in force at t" means after the last event strictly before t. Windows
of 10 seconds are the main case ({{regressions: days / 2019-03-27 / stocks / AAPL / windows / 10s / same_window / windows | ,d}}
per stock and day); 1 and 60 seconds are reported beside them. Depth is the time-weighted average of
(q^b + q^a) / 2.

One difference between the days: in ITCH a *replaced* order is one message that removes an order and adds
another. On the main day the imbalance compares the book after each message with the book after the message
before it, so the instant in the middle of a replacement is not counted as a state of the market. LOBSTER's
files do not mark replacements, so on the second day every row is a state. The main day is therefore also
fitted row by row, like the second day: {{table: row_by_row_sentence}}.

**Parts 3 and 4: the regressions.** For each stock and day:

    price change of window k (ticks) = a + b * imbalance of window k (shares) + error

fitted by least squares. The first interval of b uses Newey-West standard errors (Bartlett weights,
{{regressions: days / 2019-03-27 / stocks / AAPL / windows / 10s / same_window / newey_west_lags}} lags for the
10 second windows), which allow neighbouring windows to have related errors and unequal error sizes. The
interval of R², and a second interval of b, are the middle 95% of a circular block bootstrap
({{regressions: bootstrap / draws | ,d}} draws, blocks of {{regressions: bootstrap / block_seconds}} seconds,
seed {{regressions: bootstrap / seed}}), which does not assume the estimate is spread evenly around the truth.
The statistics are written out in `ofi.stats` and tested against statsmodels and scipy.

* *Out of sample:* the line is fitted on 10:00 to {{regressions: first_half_ends | .5s}} and judged on the rest of the
  hours kept by 1 - (squared error of that line) / (squared error of predicting the first half's average change).
  It is negative when the line does worse than that constant.
* *Prediction:* the same regression with the imbalance of window k-1 on the right.
* *Depth:* slope = c / depth^λ, fitted as a straight line on logarithms, across the stocks of a day and, with
  a separate c for each stock, within stocks across the half hours.

## Results

### 1. The same window: the paper's finding holds

{{table: main_results}}

The slope is positive with a 95% interval wholly above zero for {{table: slope_signs}} stock-days, and it is
positive in {{table: half_hour_signs}} separate half hours. Two intervals are given for each slope because they
rest on different assumptions (see Method); they agree closely except where a few windows dominate.
{{table: leverage_sentence}}. In words: {{table: r_squared_summary}}. The paper
reports an average R² of 65% across 50 stocks in April 2010, but counts differently: it fits a separate line in
each half hour and averages the R² values. Counted that way, the average here is {{table: half_hour_r_squared}}.
The paper also uses the consolidated best quotes of all US exchanges, where this project uses Nasdaq's book alone.

The fit is not equally good everywhere. It is tight for the stocks with narrow spreads and long queues at the
best prices (INTC and MSFT on both days, AAPL in 2019: average spreads of
{{session_profile: days / 2019-03-27 / stocks / INTC / kept / spread_ticks | .2f}},
{{session_profile: days / 2019-03-27 / stocks / MSFT / kept / spread_ticks | .2f}} and
{{session_profile: days / 2019-03-27 / stocks / AAPL / kept / spread_ticks | .2f}} ticks on the main day), and much
looser for AMZN and GOOG (average spreads of
{{session_profile: days / 2019-03-27 / stocks / AMZN / kept / spread_ticks | .1f}} and
{{session_profile: days / 2019-03-27 / stocks / GOOG / kept / spread_ticks | .1f}} ticks, with
{{session_profile: days / 2019-03-27 / stocks / AMZN / kept / depth_shares | .0f}} and
{{session_profile: days / 2019-03-27 / stocks / GOOG / kept / depth_shares | .0f}} shares a side at the best
prices). There, an order placed inside the spread moves
the mid price by many ticks while adding only its own small size to the imbalance, so shares at the best quotes
are a poor measure of pressure. This is a limit of the best-level measure, not a failure of the code: the paper's
model assumes the same number of shares at every price level behind the best quotes.

![Price change against imbalance](figures/price_change_vs_imbalance.png)

**Other window lengths.** (Slopes in ticks per 1,000 shares.)

{{table: window_lengths}}

**Other cuts of the session.** Keeping the whole session (no cut) gives a lower R² than the 30 minute cut for
{{table: whole_session_counts}} stock-days, most for GOOG
on the second day ({{regressions: days / 2012-06-21 / stocks / GOOG / windows / 10s / other_cuts_of_the_session / 0 / r_squared | .3f}}
against {{regressions: days / 2012-06-21 / stocks / GOOG / windows / 10s / other_cuts_of_the_session / 30 / r_squared | .3f}}
with the 30 minute cut). Every cut is in `results/regressions.json` under `other_cuts_of_the_session`.

### 2. Deeper books move less; how steeply depends on what is compared

{{table: depth_law}}

**Across stocks** the slope falls steeply as depth rises. The rank correlation of depth and slope across the five
stocks is {{table: rank_sentence}}. The paper's direction is confirmed. Its simplest form, λ = 1 (slope inversely
proportional to depth), is not settled: the across-stock estimate of λ is above 1 on both days, and the interval leaves 1
out on the main day and holds it on the second. But five stocks are five points, with three degrees of freedom, and these five differ in
more than depth: the shallow books belong to the high-priced stocks with spreads of many ticks, the deep ones to
low-priced stocks with spreads of about one tick. A slope in ticks per share mixes depth with the size of a tick
relative to the price, and five stocks cannot separate the two.

**Within a stock**, comparing its own deeper half hours with its own shallower ones, those differences drop out.
This is also how the paper estimates λ: stock by stock, across half hours.
The exponent is then lower, and its interval holds 1 on both days, so within a stock the paper's
one-over-depth rule is consistent with the data. It is weakly pinned down, because a stock's depth moves by only
about a factor of two at most during a day:

{{table: depth_within_stocks}}

{{table: within_counts}}.

So the honest reading is: depth matters in the direction the paper says; the steep across-stock exponent is
probably inflated by the mix of stocks; and one day of five stocks cannot fix λ. (A third fit, through all the
half hours of all stocks as if they were unrelated points, is kept in `results/regressions.json` but not quoted:
nearly all of its spread in depth is between stocks, so it repeats the five-point comparison with an interval
that is too narrow.)

![Slope against depth](figures/slope_vs_depth.png)

### 3. Fitted in the morning, tested in the afternoon

{{table: out_of_sample}}

A line fitted before {{regressions: first_half_ends | .5s}} keeps most of its fit on the later windows.
{{table: second_half_slopes}}. So the relationship is fairly stable
within a day, though the slope itself drifts. This is still an explanation of a price change by order flow *of
the same window*; it is not a forecast.

### 4. Does the last window predict the next one? Barely, if at all

{{table: next_window}}

{{table: next_window_counts}}; the rest fail at least one. No pattern carries from one day to the other: on the main day the three stocks with the narrowest spreads all
have a slightly *negative* estimate, and for most stock-days the fitted line predicts the second half worse than
a constant does. Even the largest effect explains about one percent of the variance of a 10 second mid price
change, which is small beside the cost of crossing the spread to act on it; no trading cost is modelled here.
The honest summary: order flow imbalance describes the price change of the window it is measured in, and on
these two days it says almost nothing about the next 10 seconds.

### 5. The simulated exchange

QuantLab (`github.com/arvindthandi36/quantlab`, commit `{{quantlab: quantlab / commit}}`) is a simulated exchange:
made-up traders send orders to a matching engine that fills by price, then time, as Nasdaq does. The market
measured is the one of QuantLab's own market-making study (its `docs/learning/phase_05_report.md`): a market
maker that cancels and re-places a bid and an ask every second, noise traders sending limit orders around the
public mid price, liquidity traders sending market orders, and informed traders who see a noisy measurement of a
hidden value and send one-unit orders at the best opposite quote, which trade at once. The settings are the
study's, taken from its own function. The sessions are
{{table: quantlab_sessions}}. QuantLab is only read: nothing in it is edited. Every event is turned into the best
bid and ask after it, and the same imbalance and regression are applied, with the windows of all sessions of a
set in one regression.

{{table: quantlab}}

The simulated book sometimes has no bid or no ask, which the real books never do in the hours kept. "Windows
used" follows the rule of the real data: a window with any such instant is left out. The last three columns
use an extension made for this comparison, in which an empty side counts as a quote of no shares (see
`ofi.quantlab_run`). The first window of every session is left out under both rules.

**The comparison.** At 10 seconds, by the rule used for the real data, {{table: quantlab_comparison}}; the
paper's stylised model gives 0.5. So the simulated market shows the same straight-line relation, with an R²
inside the range of the real stocks and near their average, and a slope times depth that is inside the real
range and, depending on the policy, the rule and the length of the session, from about one to a little over two
times the stylised model's value. For other window lengths in the long sessions, {{table: quantlab_other_lengths}}.

**The gaps.** Five things differ, and each limits the comparison.

* *The simulated book is sometimes one-sided.* {{table: quantlab_one_sided}}. The windows the first rule keeps are
  calmer and give a lower slope than the second rule's; R² differs less. The simulated slope is therefore known
  only to within the difference between the two rules.
* *Part of the relation is built in.* Noise and liquidity traders choose side and size at random, and noise
  traders price their orders around the current public mid price. Informed traders arrive at random times but
  trade towards the hidden value. The mid price measured includes the market maker's own quotes, which it
  re-centres every second. Orders a second in the study's sessions: {{table: quantlab_orders}}. The simulation was
  not run without informed traders, so it does not show how much they add.
* *Scale.* The simulated market rests a few shares at the best prices where the real stocks rest tens to
  thousands, so slopes in ticks per share cannot be compared directly; only the product of slope and depth can.
* *The quoting policy and the length of the session change the answer.* The two policies meet the same arrival
  times, the same hidden value and the same random draws, yet the slope times depth differs between them, and it
  differs again between sessions of 30 and 600 seconds. Price impact in the simulation depends on how the market
  maker quotes and on the length of the session.
* *One market setting.* Both policies have about the same average depth, because the market settings are the
  same, so there is no depth law to test. Window edges fall on the instants at which the market maker re-quotes,
  so the mid price at an edge is the one just before a refresh, when a side is most often empty; that costs
  windows and makes the 1 second figures depend on this alignment.

{{table: quantlab_default}}.

## Limitations

* **Two days, five stocks.** Everything here is one ordinary Wednesday in 2019 and one sample day from 2012.
  The paper used a month and 50 stocks. Intervals describe uncertainty within a day, not across days.
* **The five stocks are large and liquid**, and two of them are unusual in having very wide spreads in ticks.
* **Nasdaq only.** These are Nasdaq's own books. The same stocks trade on a dozen other venues, and the national
  best bid and offer can differ from Nasdaq's best quotes.
* **Displayed orders only.** Hidden orders are not in the book. Trades against them are in the data but do not
  enter the imbalance. In the hours kept on the main day AMZN has
  {{session_profile: days / 2019-03-27 / stocks / AMZN / kept / hidden_executions | ,d}} executions against hidden
  orders beside {{session_profile: days / 2019-03-27 / stocks / AMZN / kept / executions | ,d}} trades with
  displayed ones; INTC has {{session_profile: days / 2019-03-27 / stocks / INTC / kept / hidden_executions | ,d}}
  beside {{session_profile: days / 2019-03-27 / stocks / INTC / kept / executions | ,d}}.
* **Explaining is not predicting.** The same-window regression has the price change and the imbalance measured
  over the same seconds, and partly by construction: an event that moves the best price changes both.
* **The 30 minute cut is a choice.** Whether the published paper cuts the session the same way could not be
  settled from the versions available (the authors' preprint appears to keep the whole session; two later papers describe
  it as dropping the first and last half hour). Results for four cuts are reported for that reason.
* **The depth law rests on five points per day** across stocks that differ in more than depth, and within a
  stock on a narrow range of depth (see above).
* **The two days are measured slightly differently** because LOBSTER's files do not mark replaced orders (see
  Method). The main day is fitted both ways.
* **Standard errors** assume the number of Newey-West lags is enough, and for several stock-days the rule of
  thumb is too short. {{table: lag_sentence}}. R² intervals depend on the block length.
* **Checks without a reference.** The rebuilt books pass the internal checks described under Method, but were not compared with a
  vendor's books for the same day.

## Next steps

* **The top five levels.** Compare the best-level imbalance with a version that adds the imbalance of levels two
  to five (Xu, Gould and Howison (2019) and Cont, Cucuringu and Zhang, both listed under References, study imbalance at
  deeper levels). The level 10 tables are already
  built for both days.
* **A depth law in simulation**: vary the size the market maker quotes, hold everything else fixed, and see
  whether the slope scales as 1 / depth, which five real stocks cannot show cleanly.
* **More days**, to separate depth from tick size and to put honest intervals on λ.
* **Trade imbalance** as a competing explanation, as in the paper.

## How to reproduce

Python 3.12 or later (the results here were produced with 3.14 and the exact versions in `requirements.txt`).

```bash
python -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python -m pip install --no-deps -e .
```

```bash
.venv/bin/python -m ofi.run_all
```

The last command rebuilds everything: it downloads the source files (Nasdaq's is
{{order_books: source / bytes | ,d}} bytes; allow about 6 GB of disk), rebuilds and checks the order books,
recomputes every number in `results/`, redraws the figures in `figures/`, and rewrites this README and
`INTERVIEW_NOTES.md` from `docs/templates/`. The step on the simulated exchange needs QuantLab cloned beside this
folder (`git clone https://github.com/arvindthandi36/quantlab` in the parent folder); it is read, never written. That step takes about a quarter of an hour.

```bash
.venv/bin/python -m pytest
```

runs the tests, which include the hand-worked imbalance example and a check that this README matches what the
templates and the saved results produce.

| Folder | What is in it |
| --- | --- |
| `src/ofi/` | The code, one module per step; each module's docstring explains its part |
| `tests/` | The tests: at least one file per module |
| `results/` | Every number, as JSON, with full precision (and the session minute by minute as CSV) |
| `figures/` | The three figures |
| `data/manifest.json` | Address, time of download and fingerprint of every source file |
| `docs/templates/` | The words of this README and of the interview notes, with placeholders for the numbers |

## References

* R. Cont, A. Kukanov and S. Stoikov (2014). The Price Impact of Order Book Events. *Journal of Financial
  Econometrics* 12(1), 47-88. Preprint: https://arxiv.org/abs/1011.6402
* K. Xu, M. Gould and S. Howison (2019). Multi-Level Order-Flow Imbalance in a Limit Order Book.
  https://arxiv.org/abs/1907.06230
* R. Cont, M. Cucuringu and C. Zhang (2021). Cross-Impact of Order Flow Imbalance in Equity Markets.
  https://arxiv.org/abs/2112.13213
* Nasdaq TotalView-ITCH 5.0 specification.
  https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf
* Nasdaq's sample ITCH files. https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/
* LOBSTER: data structure https://php.lobsterdata.com/info/DataStructure.php and samples
  https://php.lobsterdata.com/info/DataSamples.php
* W. Newey and K. West (1987). A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix. *Econometrica* 55(3), 703-708.

## Licence

The code is released under the MIT licence (see `LICENSE`). The market data is not part of this repository and
remains subject to the terms of Nasdaq and LOBSTER.
