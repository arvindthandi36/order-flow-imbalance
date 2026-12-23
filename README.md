# Order flow imbalance and short-term price changes on Nasdaq

A test, on real Nasdaq order book data, of the main finding of Cont, Kukanov and Stoikov (2014), "The Price
Impact of Order Book Events": over short intervals, the change in the mid price is close to a straight-line
function of the *order flow imbalance* at the best bid and ask, and the slope of that line is smaller for stocks
with more shares resting at the best prices.

## Key results

* **Books.** The order books of 5 stocks were rebuilt from a Nasdaq ITCH file of 422,264,305 messages and checked: on 27 March 2019, 162,759 of the 162,759 executions of displayed orders that can be compared happened at the best bid or ask, 0 of 8,737,925 rows have the bid at or above the ask, and 0 rows show a change in the ten visible levels that their own message does not explain.
* **Same window.** Price change on order flow imbalance in 10 second windows: on 27 March 2019 the average R² of the five stocks is 0.663, from 0.302 (GOOG) to 0.893 (MSFT); on 21 June 2012 the average R² of the five stocks is 0.570, from 0.331 (AMZN) to 0.852 (MSFT). The 95% interval of the slope is wholly above zero for 10 of 10 stock-days.
* **Depth.** The slope falls as depth rises. Fitting slope = c / depth^λ, λ is 1.74 across the five stocks and 0.75 within stocks on 27 March 2019 and 1.26 across the five stocks and 1.07 within stocks on 21 June 2012.
* **Next window.** The imbalance of one window explains at most 0.0118 of the variance of the next window's price change, over 10 stock-days.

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

**Main day.** `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/03272019.NASDAQ_ITCH50.gz`
(5,510,131,732 bytes, SHA-256 `7997025b9e09dd6c2ecb0bfa48a856197e6e800711ab67367ee0f2ab724b9ba8`, downloaded
2026-12-22T19:33:44+00:00). The file holds 422,264,305 messages
for every security traded on Nasdaq that day. It is stored compressed, unpacked as a stream while it is read, and
only the messages of the five stocks are kept, so the decompressed file (12,874,304,981 bytes) never sits on disk.

**Why this day.** Nasdaq publishes sample files for only some days. `ofi.day_choice` screens every one whose name states its full
date
with a fixed rule: Tuesday to Thursday, no FOMC meeting that day, no Item 2.02 (earnings) filing by any of the five companies within one business day. The Federal Reserve's meeting calendar and each company's earnings
filings (Form 8-K, Item 2.02, from the SEC) are downloaded and saved for the screen. 6 of the 20 days screened pass
(`results/day_choice.json` lists each day and why it fails); the earliest of them, 2019-03-27,
was taken and fixed in `ofi.config` before any result was computed. The screen is a first filter,
not a full news check.

**Second day, and a note on LOBSTER.** The original plan was LOBSTER's free samples alone. The address usually
given for them, `https://lobsterdata.com/info/DataSamples.php`, no longer serves the samples
page: on 2026-12-22T22:20:54+00:00 it returned a
457-byte shell of LOBSTER's new web application with no
download links. The old page is still served at `https://php.lobsterdata.com/info/DataSamples.php`, and
the sample files it lists still download without a login, so they are used here as a second, independent day.
Both pages are saved, with their fingerprints, by `ofi.lobster`. The samples are a single day from 2012, picked by
LOBSTER; that day could not be screened by the rule above, which is one reason it is the second day and not the
main one. The address, size, download time and SHA-256 of every file are in `data/manifest.json` and
`results/lobster_files.json`:

| Stock | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| AAPL | `https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_10.zip` | 7,318,779 | `326839316d67d7819ca0541ffdf73cdb044d6ae4105cce0ef9c615e8848e9d43` |
| AMZN | `https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AMZN_2012-06-21_10.zip` | 4,814,504 | `5cff62a609b27aef82285382ad646c4c2facc0a692a60bedda633de64c4aa54f` |
| GOOG | `https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_GOOG_2012-06-21_10.zip` | 2,812,466 | `2fa66b61c7c4d4cd3f19180aaa7f5937a26355f81b2ac8e4a84e36550e8dde4a` |
| INTC | `https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_INTC_2012-06-21_10.zip` | 8,266,754 | `327121717467df0050654ba8a76e490d4dfe5a454a166294ace59b7e0877dff6` |
| MSFT | `https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_MSFT_2012-06-21_10.zip` | 8,956,947 | `0825e00ec83cb8ac8b53fd1efb7f2138b7848659e625c49621ebd9b55757be4c` |

Raw data is never committed. It is downloaded by the code, and every later run checks what it reads against the
recorded fingerprints.

## Method

**Part 0: rebuilding the order books (main day only).** An ITCH file is a list of messages: add an order,
execute part of it, cancel part of it, delete it, replace it. `ofi.book` keeps every live order and `ofi.build` writes, after each
event (a replacement is two), the ten best prices and sizes on each side. Prices are integers in ten-thousandths of a dollar
(one tick, a cent, is 100 units); times are nanoseconds after midnight. The books are then checked without
reference to any outside source (`results/day_checks.json`): in regular hours, on 27 March 2019, 162,759 of the 162,759 executions of displayed orders that can be compared happened at the best bid or ask, 0 of 8,737,925 rows have the bid at or above the ask, and 0 rows show a change in the ten visible levels that their own message does not explain; on 21 June 2012, 99,117 of the 99,117 executions of displayed orders that can be compared happened at the best bid or ask (2 more are the first row of their file, with no book before them), 0 of 2,110,860 rows have the bid at or above the ask, and 0 rows show a change in the ten visible levels that their own message does not explain. The last of these checks
looks only at the ten visible levels and cannot check the first row of a LOBSTER file. A check of this kind can show that decoding is wrong; it cannot prove it
right.

**Part 1: the hours kept.** The regular session is 09:30 to 16:00. The first and last 30 minutes are dropped,
leaving 10:00 to 15:30, because the open and the close are different regimes: on the main day the median stock
has a spread 1.39
times as wide and trades 1.94
times as many shares a minute in the first half hour as in the hours kept, and the last half hour runs into
the closing auction (1.83
times the shares a minute; 4.07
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
of 10 seconds are the main case (1,980
per stock and day); 1 and 60 seconds are reported beside them. Depth is the time-weighted average of
(q^b + q^a) / 2.

One difference between the days: in ITCH a *replaced* order is one message that removes an order and adds
another. On the main day the imbalance compares the book after each message with the book after the message
before it, so the instant in the middle of a replacement is not counted as a state of the market. LOBSTER's
files do not mark replacements, so on the second day every row is a state. The main day is therefore also
fitted row by row, like the second day: R² moves most for AMZN (0.4451 by state, 0.4594 row by row) and least for MSFT (0.8929 and 0.8929).

**Parts 3 and 4: the regressions.** For each stock and day:

    price change of window k (ticks) = a + b * imbalance of window k (shares) + error

fitted by least squares. The first interval of b uses Newey-West standard errors (Bartlett weights,
7 lags for the
10 second windows), which allow neighbouring windows to have related errors and unequal error sizes. The
interval of R², and a second interval of b, are the middle 95% of a circular block bootstrap
(2,000 draws, blocks of 300 seconds,
seed 20190327), which does not assume the estimate is spread evenly around the truth.
The statistics are written out in `ofi.stats` and tested against statsmodels and scipy.

* *Out of sample:* the line is fitted on 10:00 to 12:45 and judged on the rest of the
  hours kept by 1 - (squared error of that line) / (squared error of predicting the first half's average change).
  It is negative when the line does worse than that constant.
* *Prediction:* the same regression with the imbalance of window k-1 on the right.
* *Depth:* slope = c / depth^λ, fitted as a straight line on logarithms, across the stocks of a day and, with
  a separate c for each stock, within stocks across the half hours.

## Results

### 1. The same window: the paper's finding holds

| Day | Stock | Windows | Average depth (shares) | Slope (ticks per 1,000 shares) | 95% interval (Newey-West) | 95% interval (bootstrap) | R² | 95% interval of R² (bootstrap) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27 March 2019 | AAPL | 1,980 | 275.1 | 0.923 | [0.885, 0.961] | [0.880, 0.966] | 0.819 | [0.797, 0.838] |
| 27 March 2019 | AMZN | 1,980 | 48.2 | 40.950 | [36.841, 45.059] | [36.889, 45.985] | 0.445 | [0.407, 0.486] |
| 27 March 2019 | GOOG | 1,980 | 64.0 | 20.193 | [17.743, 22.644] | [17.588, 23.509] | 0.302 | [0.258, 0.351] |
| 27 March 2019 | INTC | 1,980 | 1,683.7 | 0.086 | [0.083, 0.089] | [0.083, 0.090] | 0.855 | [0.841, 0.869] |
| 27 March 2019 | MSFT | 1,980 | 600.5 | 0.379 | [0.363, 0.396] | [0.359, 0.399] | 0.893 | [0.869, 0.914] |
| 21 June 2012 | AAPL | 1,980 | 151.1 | 4.243 | [3.085, 5.402] | [3.303, 5.760] | 0.445 | [0.367, 0.561] |
| 21 June 2012 | AMZN | 1,980 | 178.8 | 2.384 | [1.050, 3.719] | [1.620, 5.393] | 0.331 | [0.265, 0.582] |
| 21 June 2012 | GOOG | 1,980 | 151.6 | 12.170 | [10.466, 13.873] | [10.613, 13.963] | 0.424 | [0.373, 0.482] |
| 21 June 2012 | INTC | 1,980 | 13,625.1 | 0.020 | [0.019, 0.022] | [0.019, 0.022] | 0.796 | [0.730, 0.852] |
| 21 June 2012 | MSFT | 1,980 | 11,190.3 | 0.022 | [0.021, 0.023] | [0.021, 0.023] | 0.852 | [0.781, 0.912] |

The slope is positive with a 95% interval wholly above zero for 10 of 10 stock-days, and it is
positive in 110 of 110 separate half hours. Two intervals are given for each slope because they
rest on different assumptions (see Method); they agree closely except where a few windows dominate.
For AMZN on 21 June 2012 a single window holds 28.6% of the spread of the imbalance (the median stock-day: 2.4%). Its Newey-West interval is [1.050, 3.719] and its bootstrap interval [1.620, 5.393]. In words: on 27 March 2019 the average R² of the five stocks is 0.663, from 0.302 (GOOG) to 0.893 (MSFT); on 21 June 2012 the average R² of the five stocks is 0.570, from 0.331 (AMZN) to 0.852 (MSFT). The paper
reports an average R² of 65% across 50 stocks in April 2010, but counts differently: it fits a separate line in
each half hour and averages the R² values. Counted that way, the average here is 0.686 on 27 March 2019 and 0.647 on 21 June 2012.
The paper also uses the consolidated best quotes of all US exchanges, where this project uses Nasdaq's book alone.

The fit is not equally good everywhere. It is tight for the stocks with narrow spreads and long queues at the
best prices (INTC and MSFT on both days, AAPL in 2019: average spreads of
1.00,
1.11 and
2.11 ticks on the main day), and much
looser for AMZN and GOOG (average spreads of
52.9 and
63.1 ticks, with
48 and
64 shares a side at the best
prices). There, an order placed inside the spread moves
the mid price by many ticks while adding only its own small size to the imbalance, so shares at the best quotes
are a poor measure of pressure. This is a limit of the best-level measure, not a failure of the code: the paper's
model assumes the same number of shares at every price level behind the best quotes.

![Price change against imbalance](figures/price_change_vs_imbalance.png)

**Other window lengths.** (Slopes in ticks per 1,000 shares.)

| Day | Stock | R² 1 s | R² 10 s | R² 60 s | Slope 1 s | Slope 10 s | Slope 60 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27 March 2019 | AAPL | 0.773 | 0.819 | 0.774 | 0.891 | 0.923 | 0.911 |
| 27 March 2019 | AMZN | 0.393 | 0.445 | 0.398 | 44.293 | 40.950 | 29.426 |
| 27 March 2019 | GOOG | 0.295 | 0.302 | 0.349 | 26.886 | 20.193 | 15.052 |
| 27 March 2019 | INTC | 0.779 | 0.855 | 0.782 | 0.083 | 0.086 | 0.084 |
| 27 March 2019 | MSFT | 0.819 | 0.893 | 0.852 | 0.380 | 0.379 | 0.373 |
| 21 June 2012 | AAPL | 0.335 | 0.445 | 0.539 | 4.510 | 4.243 | 3.666 |
| 21 June 2012 | AMZN | 0.167 | 0.331 | 0.485 | 1.384 | 2.384 | 3.488 |
| 21 June 2012 | GOOG | 0.287 | 0.424 | 0.472 | 10.585 | 12.170 | 10.699 |
| 21 June 2012 | INTC | 0.749 | 0.796 | 0.875 | 0.020 | 0.020 | 0.021 |
| 21 June 2012 | MSFT | 0.787 | 0.852 | 0.919 | 0.021 | 0.022 | 0.023 |

**Other cuts of the session.** Keeping the whole session (no cut) gives a lower R² than the 30 minute cut for
10 of the 10 stock-days, most for GOOG
on the second day (0.160
against 0.424
with the 30 minute cut). Every cut is in `results/regressions.json` under `other_cuts_of_the_session`.

### 2. Deeper books move less; how steeply depends on what is compared

| Day | What is compared | Points | λ | 95% interval of λ | c |
| --- | --- | ---: | ---: | ---: | ---: |
| 27 March 2019 | across stocks: one point per stock | 5 | 1.74 | [1.36, 2.13] | 27.63 |
| 27 March 2019 | within stocks: one point per half hour, each stock its own c | 55 | 0.75 | [0.35, 1.16] | one per stock |
| 21 June 2012 | across stocks: one point per stock | 5 | 1.26 | [0.85, 1.67] | 2.98 |
| 21 June 2012 | within stocks: one point per half hour, each stock its own c | 55 | 1.07 | [0.53, 1.62] | one per stock |
| Both days | across stocks: one point per stock | 10 | 1.34 | [1.07, 1.61] | 3.94 |
| Both days | within stocks: one point per half hour, each stock its own c | 110 | 0.96 | [0.61, 1.31] | one per stock |

**Across stocks** the slope falls steeply as depth rises. The rank correlation of depth and slope across the five
stocks is -1.00 on 27 March 2019 (the chance of a ranking at least this strong among 5 unrelated points is 0.017, exact) and -0.90 on 21 June 2012 (the chance of a ranking at least this strong among 5 unrelated points is 0.083, exact). The paper's direction is confirmed. Its simplest form, λ = 1 (slope inversely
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

| Day | Stock | Half hours | Average depth, lowest to highest (shares) | λ | 95% interval of λ | Rank correlation of depth and slope |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 27 March 2019 | AAPL | 11 | 235 to 313 | 0.96 | [0.21, 1.72] | -0.57 |
| 27 March 2019 | AMZN | 11 | 39 to 58 | 0.90 | [-0.32, 2.13] | -0.47 |
| 27 March 2019 | GOOG | 11 | 49 to 76 | 0.41 | [-0.94, 1.75] | 0.09 |
| 27 March 2019 | INTC | 11 | 1,463 to 2,215 | 0.70 | [0.17, 1.24] | -0.79 |
| 27 March 2019 | MSFT | 11 | 551 to 701 | 1.29 | [0.79, 1.78] | -0.78 |
| 21 June 2012 | AAPL | 11 | 120 to 179 | 1.89 | [0.15, 3.63] | -0.70 |
| 21 June 2012 | AMZN | 11 | 137 to 269 | 1.03 | [-1.11, 3.16] | -0.28 |
| 21 June 2012 | GOOG | 11 | 128 to 211 | 0.74 | [0.01, 1.47] | -0.65 |
| 21 June 2012 | INTC | 11 | 9,720 to 19,300 | 1.03 | [0.75, 1.32] | -0.93 |
| 21 June 2012 | MSFT | 11 | 9,846 to 14,664 | 0.79 | [0.06, 1.53] | -0.79 |

Of the 10 single-stock intervals, 10 hold λ = 1 and 3 also hold λ = 0 (no relation at all).

So the honest reading is: depth matters in the direction the paper says; the steep across-stock exponent is
probably inflated by the mix of stocks; and one day of five stocks cannot fix λ. (A third fit, through all the
half hours of all stocks as if they were unrelated points, is kept in `results/regressions.json` but not quoted:
nearly all of its spread in depth is between stocks, so it repeats the five-point comparison with an interval
that is too narrow.)

![Slope against depth](figures/slope_vs_depth.png)

### 3. Fitted in the morning, tested in the afternoon

| Day | Stock | Slope fitted on the first half | Slope if fitted on the second half | R² in the first half | Out-of-sample R² in the second half |
| --- | --- | ---: | ---: | ---: | ---: |
| 27 March 2019 | AAPL | 0.981 | 0.824 | 0.831 | 0.779 |
| 27 March 2019 | AMZN | 39.004 | 46.779 | 0.440 | 0.448 |
| 27 March 2019 | GOOG | 19.577 | 22.785 | 0.301 | 0.293 |
| 27 March 2019 | INTC | 0.091 | 0.078 | 0.861 | 0.835 |
| 27 March 2019 | MSFT | 0.395 | 0.357 | 0.902 | 0.860 |
| 21 June 2012 | AAPL | 4.597 | 3.870 | 0.471 | 0.403 |
| 21 June 2012 | AMZN | 2.642 | 2.166 | 0.305 | 0.361 |
| 21 June 2012 | GOOG | 12.088 | 12.300 | 0.393 | 0.466 |
| 21 June 2012 | INTC | 0.025 | 0.017 | 0.824 | 0.648 |
| 21 June 2012 | MSFT | 0.023 | 0.021 | 0.829 | 0.887 |

A line fitted before 12:45 keeps most of its fit on the later windows.
The slope fitted on the second half is the lower of the two for 7 of the 10 stock-days. The out-of-sample R² is below the first half's R² by 0.176 at most (INTC on 21 June 2012), and is the higher of the two for 4 of the 10. So the relationship is fairly stable
within a day, though the slope itself drifts. This is still an explanation of a price change by order flow *of
the same window*; it is not a forecast.

### 4. Does the last window predict the next one? Barely, if at all

| Day | Stock | Slope (ticks per 1,000 shares) | 95% interval of the slope | Correlation | R² | Out-of-sample R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 27 March 2019 | AAPL | -0.0432 | [-0.0922, 0.0057] | -0.0424 | 0.0018 | -0.0131 |
| 27 March 2019 | AMZN | 0.1848 | [-2.6447, 3.0143] | 0.0030 | 0.0000 | -0.0002 |
| 27 March 2019 | GOOG | 3.9939 | [2.3779, 5.6098] | 0.1088 | 0.0118 | 0.0152 |
| 27 March 2019 | INTC | -0.0040 | [-0.0081, 0.0000] | -0.0430 | 0.0019 | -0.0096 |
| 27 March 2019 | MSFT | -0.0180 | [-0.0381, 0.0021] | -0.0448 | 0.0020 | -0.0147 |
| 21 June 2012 | AAPL | 0.2258 | [-0.2358, 0.6873] | 0.0359 | 0.0013 | 0.0002 |
| 21 June 2012 | AMZN | 0.3486 | [-0.0784, 0.7756] | 0.0854 | 0.0073 | -0.0210 |
| 21 June 2012 | GOOG | 0.3854 | [-0.5234, 1.2943] | 0.0207 | 0.0004 | -0.0006 |
| 21 June 2012 | INTC | 0.0017 | [0.0006, 0.0028] | 0.0760 | 0.0058 | 0.0087 |
| 21 June 2012 | MSFT | 0.0010 | [-0.0001, 0.0022] | 0.0444 | 0.0020 | 0.0031 |

The Newey-West 95% interval of the slope leaves out zero for 2 of the 10 stock-days and the bootstrap interval for 3; the out-of-sample R² is above zero for 4 of 10; the highest in-sample R² of the 10 is 0.0118. All three tests are passed by GOOG on 27 March 2019 and INTC on 21 June 2012; the rest fail at least one. No pattern carries from one day to the other: on the main day the three stocks with the narrowest spreads all
have a slightly *negative* estimate, and for most stock-days the fitted line predicts the second half worse than
a constant does. Even the largest effect explains about one percent of the variance of a 10 second mid price
change, which is small beside the cost of crossing the spread to act on it; no trading cost is modelled here.
The honest summary: order flow imbalance describes the price change of the window it is measured in, and on
these two days it says almost nothing about the next 10 seconds.

### 5. The simulated exchange

QuantLab (`github.com/arvindthandi36/quantlab`, commit `65dd2f9654acb9a8ea7b252d2cb38b2902e90a99`) is a simulated exchange:
made-up traders send orders to a matching engine that fills by price, then time, as Nasdaq does. The market
measured is the one of QuantLab's own market-making study (its `docs/learning/phase_05_report.md`): a market
maker that cancels and re-places a bid and an ask every second, noise traders sending limit orders around the
public mid price, liquidity traders sending market orders, and informed traders who see a noisy measurement of a
hidden value and send one-unit orders at the best opposite quote, which trade at once. The settings are the
study's, taken from its own function. The sessions are
the 1,000 sessions of 30 seconds that the study registered for its evaluation (seeds from `docs/learning/phase_05/evaluation/registration.json`), and 45 long sessions of 600 seconds with the first 45 of those seeds and nothing but the length of the session changed. Each is run under both of the study's quoting policies. 2,000 of the 2,000 runs of the study's own sessions have exactly the number of events the study recorded for them, which checks the seeds, the arrival rates and the length, though not the quoting policy. QuantLab is only read: nothing in it is edited. Every event is turned into the best
bid and ask after it, and the same imbalance and regression are applied, with the windows of all sessions of a
set in one regression.

|  | Time with a bid and an ask | Average depth (shares a side) | Windows used | Slope (ticks per share) | Slope × depth | R² [95% interval] | Empty side as no shares: windows | Empty side as no shares: slope × depth | Empty side as no shares: R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuantLab, 45 sessions of 600 s, fixed quotes | 77.9% | 2.83 | 1,064 of 2,700 | 0.2585 | 0.731 | 0.632 [0.594, 0.668] | 1,620 | 0.783 | 0.601 |
| QuantLab, 45 sessions of 600 s, inventory-aware quotes | 98.2% | 2.82 | 2,144 of 2,700 | 0.3396 | 0.958 | 0.670 [0.645, 0.694] | 2,496 | 1.045 | 0.640 |
| QuantLab, 1,000 sessions of 30 s, fixed quotes | 85.1% | 2.59 | 447 of 3,000 | 0.2048 | 0.530 | 0.622 [0.571, 0.676] | 1,282 | 0.712 | 0.586 |
| QuantLab, 1,000 sessions of 30 s, inventory-aware quotes | 92.0% | 2.58 | 723 of 3,000 | 0.2867 | 0.740 | 0.632 [0.596, 0.667] | 1,599 | 1.122 | 0.571 |
| Nasdaq, 27 March 2019, five stocks, hours kept | 100.0% | 48.2 to 1,683.7 | 1,980 of 1,980 | 0.00009 to 0.04095 | 0.145 to 1.975 | 0.302 to 0.893 | the same windows | the same | the same |

The simulated book sometimes has no bid or no ask, which the real books never do in the hours kept. "Windows
used" follows the rule of the real data: a window with any such instant is left out. The last three columns
use an extension made for this comparison, in which an empty side counts as a quote of no shares (see
`ofi.quantlab_run`). The first window of every session is left out under both rules.

**The comparison.** At 10 seconds, by the rule used for the real data, R² is 0.632 (fixed quotes) and 0.670 (inventory-aware quotes) in the long sessions and 0.622 (fixed quotes) and 0.632 (inventory-aware quotes) in the study's own, against 0.302 to 0.893 for the five stocks on 27 March 2019 (average 0.663). The slope times the average depth is 0.731 (fixed quotes) and 0.958 (inventory-aware quotes) in the long sessions and 0.530 (fixed quotes) and 0.740 (inventory-aware quotes) in the study's own, against 0.145 to 1.975 for the five stocks; the
paper's stylised model gives 0.5. So the simulated market shows the same straight-line relation, with an R²
inside the range of the real stocks and near their average, and a slope times depth that is inside the real
range and, depending on the policy, the rule and the length of the session, from about one to a little over two
times the stylised model's value. For other window lengths in the long sessions, at 1 second R² is 0.452 (fixed quotes) and 0.422 (inventory-aware quotes), against 0.295 to 0.819 for the five stocks; at 60 seconds R² is 0.763 (fixed quotes) and 0.783 (inventory-aware quotes), against 0.349 to 0.852 for the five stocks.

**The gaps.** Five things differ, and each limits the comparison.

* *The simulated book is sometimes one-sided.* In the long sessions the book lacks a bid or an ask for 22.1% (fixed quotes) and 1.8% (inventory-aware quotes) of the time; of 2,700 ten-second windows the rule of the real data keeps 1,064 (fixed quotes) and 2,144 (inventory-aware quotes) and the extension 1,620 (fixed quotes) and 2,496 (inventory-aware quotes); the standard deviation of the price change in the windows kept is 4.08 (fixed quotes) and 6.35 (inventory-aware quotes) ticks by the first rule and 4.28 (fixed quotes) and 7.11 (inventory-aware quotes) by the second. In the study's own sessions the book lacks a bid or an ask for 14.9% (fixed quotes) and 8.0% (inventory-aware quotes) of the time; of 3,000 ten-second windows the rule of the real data keeps 447 (fixed quotes) and 723 (inventory-aware quotes) and the extension 1,282 (fixed quotes) and 1,599 (inventory-aware quotes); the standard deviation of the price change in the windows kept is 2.76 (fixed quotes) and 4.65 (inventory-aware quotes) ticks by the first rule and 3.91 (fixed quotes) and 7.53 (inventory-aware quotes) by the second. The windows the first rule keeps are
  calmer and give a lower slope than the second rule's; R² differs less. The simulated slope is therefore known
  only to within the difference between the two rules.
* *Part of the relation is built in.* Noise and liquidity traders choose side and size at random, and noise
  traders price their orders around the current public mid price. Informed traders arrive at random times but
  trade towards the hidden value. The mid price measured includes the market maker's own quotes, which it
  re-centres every second. Orders a second in the study's sessions: with fixed quotes, 1.89 the market maker's re-placed quotes, 1.00 noise traders' limit orders, 0.56 informed traders' orders and 0.60 liquidity traders' market orders; with inventory-aware quotes, 2.00 the market maker's re-placed quotes, 1.00 noise traders' limit orders, 0.63 informed traders' orders and 0.60 liquidity traders' market orders. The simulation was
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

With no settings at all, `run_simulation()` gives one session of 5 seconds and 7 orders with no market maker, in which the book has a bid and an ask together in 0 of 12 states, so no line can be fitted to it.

## Limitations

* **Two days, five stocks.** Everything here is one ordinary Wednesday in 2019 and one sample day from 2012.
  The paper used a month and 50 stocks. Intervals describe uncertainty within a day, not across days.
* **The five stocks are large and liquid**, and two of them are unusual in having very wide spreads in ticks.
* **Nasdaq only.** These are Nasdaq's own books. The same stocks trade on a dozen other venues, and the national
  best bid and offer can differ from Nasdaq's best quotes.
* **Displayed orders only.** Hidden orders are not in the book. Trades against them are in the data but do not
  enter the imbalance. In the hours kept on the main day AMZN has
  8,314 executions against hidden
  orders beside 17,570 trades with
  displayed ones; INTC has 1,545
  beside 18,213.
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
  thumb is too short. With 30 lags instead of 7 the standard error of the slope is between 0.98 and 1.35 times the one reported, and every one of the ten slopes is still at least 3.6 standard errors from zero. R² intervals depend on the block length.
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
5,510,131,732 bytes; allow about 6 GB of disk), rebuilds and checks the order books,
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
