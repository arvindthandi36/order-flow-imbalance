# Interview notes

How to talk about this project, in plain English. Every number of a result is filled in from `results/` by
`python -m ofi.report`, like the README; the small worked examples are arithmetic you can redo on paper.

Contents: [the project in one minute](#the-project-in-one-minute) ·
[the ten most likely questions](#the-ten-most-likely-questions) ·
[derivations to know by heart](#derivations-to-know-by-heart) ·
[part by part: the idea, a worked example, two questions](#part-by-part) ·
[what I would say I got wrong or could not settle](#what-i-would-say-i-got-wrong-or-could-not-settle) ·
[CV line](#cv-line)

## The project in one minute

"I tested a well-known market microstructure result, Cont, Kukanov and Stoikov (2014), on real Nasdaq data. They
say that over a few seconds the mid price moves in proportion to *order flow imbalance*: the net of what was
added to the bid and removed from the ask, minus the reverse. I rebuilt the order books of five stocks from
Nasdaq's raw message file for one day in 2019 (422,264,305 messages for the whole
market, of which I keep the five stocks'), and
ran the same analysis on LOBSTER's 2012 sample day. In 10 second windows the relationship is there for every
stock on both days: all ten slopes are positive with 95% intervals that leave out zero, and
on 27 March 2019 the average R² of the five stocks is 0.663, from 0.302 (GOOG) to 0.893 (MSFT); on 21 June 2012 the average R² of the five stocks is 0.570, from 0.331 (AMZN) to 0.852 (MSFT). The paper's number is 65%, an average over half-hour fits; counted its way mine is
0.686 on 27 March 2019 and 0.647 on 21 June 2012. The slope is smaller for deeper books, as they say. Across my five stocks it
falls faster than their one-over-depth rule, but that comparison mixes depth with price and spread; within a
stock, one-over-depth is not rejected. And I checked the thing people usually skip: the imbalance of
the last window tells you almost nothing about the next window's price change. So it is an explanation of
price moves, not a trading signal."

## The ten most likely questions

**1. What is order flow imbalance, and why not just use trades?**
It is a running score of pressure at the best prices. Every event that changes the best bid or ask adds to it or
takes from it: a new buy order at the bid adds, a cancelled buy order subtracts, a trade that eats the ask adds
(supply left), a new sell order at the ask subtracts. Trades are only one of three ways the quotes change. Most
events are orders arriving and being cancelled: on the main day AAPL has
807,172 new orders
and 772,901 deletions
in the hours kept, against
39,912 executions.
A measure built only on trades ignores most of what moves the quotes. The paper's point is that once you count
all three, a simple straight line explains the price change.

**2. Write down the formula and explain each term.**
See [derivation 1](#1-the-imbalance-of-one-event). The thing to say out loud: "if the bid price went up, all the
size at the new bid is new demand; if it went down, all the size at the old bid has gone; if it stayed, the
difference in size is the change. The ask is the mirror image with the sign flipped."

**3. What did you find?**
The table to remember (10 second windows, slope in ticks per 1,000 shares):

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

Slope positive for every stock on both days; R² high where the spread is about one tick and the queue is long,
lower for AMZN and GOOG. Have one number per claim ready: MSFT 2019,
R² 0.893; GOOG 2019,
R² 0.302.

**4. Why is R² so much lower for AMZN and GOOG?**
Their best quotes hold very little:
48 shares a side on average for
AMZN on the main day, with a spread of
52.9 ticks, against
1,684 shares and
1.00 ticks for INTC. With a wide,
empty spread a 100-share order placed inside it moves the mid by many ticks, but adds only 100 to the imbalance.
Size at the best quote stops being a good measure of how hard it is to move the price. The paper's model assumes
equal depth at every price level behind the best quotes, which is close to true for INTC and far from true for AMZN. Also a
large share of AMZN's trading is against hidden orders, which the book does not show. The natural next step is
the multi-level version of the imbalance.

**5. Isn't the regression circular? A price move is itself a change in the quotes.**
Partly, and I say so in the limitations. An event that moves the best price changes both sides of the equation.
Two things make it more than an identity. First, part of the imbalance comes from size changes at an unchanged
price, which do not move the mid at all when they happen. The share of the absolute imbalance that comes from
such events, in the hours kept:

| Stock | 27 March 2019 | 21 June 2012 |
| --- | ---: | ---: |
| AAPL | 76.3% | 37.0% |
| AMZN | 28.1% | 43.7% |
| GOOG | 40.7% | 43.2% |
| INTC | 98.3% | 99.3% |
| MSFT | 94.1% | 99.0% |

So for INTC and MSFT the objection has little force, and for AMZN and GOOG, where more than half of the
imbalance comes with a price move, it has a lot; I would say that plainly. (The paper makes the same check: its
R² falls when price-changing events are left out.) Second, the regression could fail and does fail to
different degrees: R² is 0.30
for GOOG and 0.89
for MSFT. But it is an explanation of the same window, not a forecast, which is why I ran the next-window test.

**6. Can you trade on it?**
Not from what I found. Regressing the next window's price change on this window's imbalance:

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

The Newey-West 95% interval of the slope leaves out zero for 2 of the 10 stock-days and the bootstrap interval for 3; the out-of-sample R² is above zero for 4 of 10; the highest in-sample R² of the 10 is 0.0118. All three tests are passed by GOOG on 27 March 2019 and INTC on 21 June 2012. Those show a small positive relation that
survives out of sample, but even there R² is about one percent or less, the mid price is not a price you can trade at,
and you would pay the spread. I did not model costs or latency, so I do not claim more than "no evidence of a
usable signal at 10 seconds on two days". A real signal would more likely live at much shorter horizons, where I
would need to model queue position and latency.

**7. How did you get the standard errors, and why not the ordinary ones?**
Ordinary least-squares standard errors assume each window's error is unrelated to its neighbours' and equally
large everywhere. Neither holds: volatility clusters, so errors are large together, and neighbouring windows
share information. I used Newey-West standard errors, which add in the covariances between errors up to a
number of windows apart, with weights that shrink with distance. For R² there is no simple formula, so I used a
block bootstrap: resample the day in 5 minute blocks, so that whatever dependence there is inside a block is
kept, refit, and take the middle 95% of the resulting R² values. The same resampling gives a second interval for
the slope that does not assume a bell-shaped spread; it matters where a few windows dominate.
For AMZN on 21 June 2012 a single window holds 28.6% of the spread of the imbalance (the median stock-day: 2.4%). Its Newey-West interval is [1.050, 3.719] and its bootstrap interval [1.620, 5.393]. I wrote both by hand; the Newey-West errors are tested against statsmodels, the bootstrap against a slow
loop-by-loop version of itself. One caveat I
would volunteer: the usual rule for the number of lags is too short for some of these stocks.
With 30 lags instead of 7 the standard error of the slope is between 0.98 and 1.35 times the one reported, and every one of the ten slopes is still at least 3.6 standard errors from zero.

**8. Does the slope depend on depth the way the paper says?**
The direction, yes: more shares at the best quotes means a smaller price move per share of imbalance, with a
perfect rank ordering across the five stocks on the main day. The paper's stylised model says slope = 1 / (2 ×
depth). I fitted slope = c / depth^λ two ways:

| Day | What is compared | Points | λ | 95% interval of λ | c |
| --- | --- | ---: | ---: | ---: | ---: |
| 27 March 2019 | across stocks: one point per stock | 5 | 1.74 | [1.36, 2.13] | 27.63 |
| 27 March 2019 | within stocks: one point per half hour, each stock its own c | 55 | 0.75 | [0.35, 1.16] | one per stock |
| 21 June 2012 | across stocks: one point per stock | 5 | 1.26 | [0.85, 1.67] | 2.98 |
| 21 June 2012 | within stocks: one point per half hour, each stock its own c | 55 | 1.07 | [0.53, 1.62] | one per stock |
| Both days | across stocks: one point per stock | 10 | 1.34 | [1.07, 1.61] | 3.94 |
| Both days | within stocks: one point per half hour, each stock its own c | 110 | 0.96 | [0.61, 1.31] | one per stock |

Across stocks λ comes out above 1. But five stocks is five points, and my deep-book stocks are also the
low-priced, one-tick-spread stocks, so depth is mixed up with tick size relative to price. Within a stock, where
that mix-up cannot arise, λ is lower and its interval holds 1, though it is weakly pinned down because a stock's
depth barely moves in a day. So: right direction, one-over-depth not rejected within a stock, exponent not
settled. The stylised model's own check, slope × depth = 0.5, gives
0.15
for INTC and
1.97
for AMZN on the main day: the right order of magnitude, not a constant.

**9. Why did you drop the first and last half hour? Isn't that cherry-picking?**
I fixed the cut before running any regression, for a stated reason, and I report the alternatives. The reason:
the open and close are different regimes. In the first half hour the median stock's spread is
1.39
times its mid-day level and it trades
1.94
times the shares a minute; in the last half hour the median stock trades
1.83
times the mid-day shares a minute, and some orders are by then aimed at the closing auction. A
single slope across regimes with different depth is an average of different slopes. The results for cuts of 0,
15, 30 and 60 minutes are all in the results file: with no cut R² is lower for 10 of the 10
stock-days, so the cut flatters the fit and I say so. Cherry-picking would be choosing the cut *after* seeing
which gives the best number and reporting only that one.

**10. How do you know your order books are right?**
I cannot know it completely, and I say that. What I did: (a) tested the book builder on a hand-worked message
sequence; (b) checked internal consistency on the real data: in regular hours every one of the
54,564 AAPL executions of
displayed orders happened at the best bid or ask
(54,564 of them),
the bid is never at or above the ask, and every row of the book is explained by its own message; (c) ran the
identical analysis on LOBSTER's independently built books for another day and got the same picture, which
supports the finding but does not test my builder: I never compared my books with a vendor's for the same day. The
execution check works because of price priority: an exchange fills the best-priced order first, so if my book
had lost or kept a wrong order, executions would start happening away from my best price. It would not catch an
error that leaves the best prices right, such as a mistake deep in the book.

## Derivations to know by heart

### 1. The imbalance of one event

Best bid price and size P^b, q^b; best ask P^a, q^a; state n-1 before the event, state n after.

    e_n = 1{P^b_n >= P^b_(n-1)} q^b_n  -  1{P^b_n <= P^b_(n-1)} q^b_(n-1)
        - 1{P^a_n <= P^a_(n-1)} q^a_n  +  1{P^a_n >= P^a_(n-1)} q^a_(n-1)

1{...} is 1 when the condition holds and 0 otherwise. Bid side, three cases:

* price unchanged: both terms count, giving q^b_n - q^b_(n-1), the change in size;
* price up: only the first counts, +q^b_n (everything at the new, higher bid is new demand);
* price down: only the second counts, -q^b_(n-1) (everything that was at the old bid is gone).

The ask side is the same with the signs reversed. OFI of a window = sum of e_n over the events in it.

### 2. Why the stylised model gives slope = 1 / (2 × depth)

Assume every price level on both sides holds D shares, and take one side at a time. (The paper assumes D at
every level behind the best quotes and lets the best quotes themselves vary; this is the simplest case of it.)

* Buyers take D shares at the ask. That empties the best ask level, so the ask moves up one tick. e = +D.
* D new shares arrive one tick above the old bid. The bid moves up one tick. e = +D.

Total imbalance 2D, and both quotes are one tick higher, so the mid is one tick higher. Hence

    change in mid (ticks) = OFI / (2D),    slope = 1 / (2D) = 0.5 / D

which is the paper's c = 0.5, λ = 1. If only the first step happens, the imbalance is D and the mid moves half a
tick, the same ratio. Real books do not have equal depth at every level, which is why the paper estimates c and
λ instead of assuming them, and why the rule fails worst for stocks with wide, uneven books.

### 3. Least squares with one variable

    b = sum (x_k - x̄)(y_k - ȳ) / sum (x_k - x̄)^2          a = ȳ - b x̄
    R² = 1 - sum (residual_k)^2 / sum (y_k - ȳ)^2 = (correlation of x and y)^2

Example: x = 1, 2, 3, 4 and y = 2, 2, 4, 4. Means 2.5 and 3. Top: (-1.5)(-1) + (-0.5)(-1) + (0.5)(1) + (1.5)(1)
= 4. Bottom: 2.25 + 0.25 + 0.25 + 2.25 = 5. So b = 0.8, a = 3 - 0.8 × 2.5 = 1. Fitted values 1.8, 2.6, 3.4, 4.2;
residuals 0.2, -0.6, 0.6, -0.2; their squares sum to 0.8. The squares of y - ȳ sum to 4. R² = 1 - 0.8 / 4 = 0.8.

### 4. Newey-West standard errors

Let u_k be the residual of window k and z_k = (1, x_k). The robust formula for the covariance of (a, b):
(Z'Z)^-1 × S × (Z'Z)^-1, a "sandwich". The middle S is

    S = sum_k u_k² z_k z_k'  +  sum over lags j = 1..L of  w_j × sum_k u_k u_(k-j) (z_k z_(k-j)' + z_(k-j) z_k')
    w_j = 1 - j / (L + 1)          (Bartlett weights: nearer lags count more)

The first sum alone allows unequal error sizes (White's formula). The second adds the covariance between errors
j windows apart. L = whole part of 4 × (n / 100)^(2/9); for n = 1,980 that is 4 × 19.8^(2/9) = 4 × 1.9415 = 7.77,
so L = 7. The 95% interval is the estimate ± 1.96 standard errors.

### 5. Out-of-sample R²

Fit a and b on the first half. On the second half:

    R²_oos = 1 - sum (y_k - a - b x_k)² / sum (y_k - ȳ_first half)²

The benchmark is the *first half's* average, because that is all a forecaster would have known. It can be
negative: the line does worse than the constant. Example with the line above (a = 1, b = 0.8, first-half mean
of y = 3) and new points x = 5, 6 and y = 4, 7: predictions 5 and 5.8, squared errors 1 and 1.44, sum 2.44;
benchmark squared errors (4 - 3)² + (7 - 3)² = 17; R²_oos = 1 - 2.44 / 17 = 0.856.

### 6. The power law on logs

slope = c / depth^λ becomes log(slope) = log(c) - λ log(depth): a straight line whose slope is -λ and whose
intercept is log(c). Fit by least squares; the interval for λ uses Student's t with (points - 2) degrees of
freedom, which with five stocks is 3, so the multiplier is 3.18 instead of 1.96.

### 7. Time-weighted average

A quote that lasted longer counts more: sum of (value × seconds in force) / total seconds. If the spread is 2
ticks for 10 seconds and 4 ticks for 50 seconds, the average is (2 × 10 + 4 × 50) / 60 = 3.67 ticks. The plain
average of the two values, 3, would be wrong.

## Part by part

### Part 0: rebuilding the order book from ITCH messages

**The idea.** Nasdaq does not send the order book. It sends changes: *add* an order (id, side, price, shares),
*execute* shares of an order, *cancel* shares, *delete* an order, *replace* an order with a new one. Only the
add message carries the side. A replace carries a new id, size and price but no side; the ordinary execute,
cancel and delete name only the order's id. (A second kind of execute message states the trade price when it
differs from the order's displayed price; it too has no side.) So the builder keeps a
dictionary of live orders and, per side, the total shares at each price. After each message it writes the ten
best prices and sizes on each side.

**Worked example.** Start empty.
1. Add buy order #1, 100 shares at 10.00 → bid 10.00 × 100.
2. Add sell order #2, 50 at 10.02 → ask 10.02 × 50.
3. Add buy order #3, 200 at 10.00 → bid 10.00 × 300.
4. Execute 30 shares of #2 → ask 10.02 × 20. (Price and side come from order #2's record.)
5. Replace #1 with #4: 100 at 10.01 → #1 leaves (bid 10.00 × 200), #4 arrives (bid 10.01 × 100).
6. Delete #2 → the ask side is empty.

**Question 1. The ordinary execution message carries no price and no side. Where do they come from, and what follows
for where you start reading the file?**
From the add message of the order it names, or, if the order was replaced, from the chain of replacements back
to the original add (a replace gives a new id and price but not the side). It follows that the book must be
built from the first message of the day, hours before the open: an order added at 07:00 and still resting at
09:30 is part of the opening book. Starting at 09:30 would leave thousands of later messages pointing at orders
the builder never saw. And the tell-tale check would not necessarily show it: executions could still happen at
"my" best price while whole levels were missing.

**Question 2. Why is "every execution of a displayed order happens at the best bid or ask" a good test, and
what does it not prove?**
Price priority: the exchange always fills the best-priced resting order first. So if the rebuilt book is right,
every execution hits its best level. If the builder ever failed to remove an order, and that stale order was priced
better than the true best, real executions would start to happen "behind" it, which the check catches. A stale
order at or behind the true best is not caught. What it does not prove: that the sizes are right (only the price is checked), that anything beyond the best
level is right, or that messages were decoded correctly in ways that do not disturb the best price. No check on
the output alone can prove the decoding right; it can only fail to find it wrong. That is why there is also a
row-by-row check that each change in the book is exactly what its message says, and a second day built by
someone else.

### Part 1: units, windows, and the hours kept

**The idea.** Prices are stored as whole numbers of ten-thousandths of a dollar, so a tick (one cent) is 100
units. Times are counted from midnight. A window is half-open, [start, end): an event stamped exactly on a
boundary belongs to the later window. The value "in force" at time t is the one set by the last event strictly
before t.

**Worked example.** The first row of LOBSTER's AAPL file has bid 5,853,300 and ask 5,859,400. In dollars:
585.33 and 585.94. Spread: 6,100 units = 61 ticks. Mid: (5,853,300 + 5,859,400) / 200 = 58,563.5 ticks.

**Question 1. Rows at 09:59:58.4 (bid 99, ask 101 ticks), 10:00:03.1 (bid 99, ask 103) and exactly 10:00:10.0
(bid 101, ask 103). For the window [10:00:00, 10:00:10): what is the mid price change and the time-weighted
spread?**
In force at the start: the 09:59:58.4 row, mid 100. In force at the end: the last row strictly before
10:00:10.0, which is the 10:00:03.1 row, mid 101. The row stamped exactly 10:00:10.0 belongs to the next
window. Change: +1 tick (including the boundary row by mistake would give +2 and count that move twice, once in
each window). Spread: 2 ticks for the first 3.1 seconds, 4 ticks for the remaining 6.9, so
(2 × 3.1 + 4 × 6.9) / 10 = 3.38 ticks. Averaging over the rows inside the window would give 4.

**Question 2. You threw away 60 of 390 minutes. Defend that against a charge of cherry-picking.**
See [question 9](#the-ten-most-likely-questions) above. The three points: decided before the regressions, for a
reason visible in the data (the session profile figure), and the other cuts are reported, including the fact
that the cut improves the fit.

### Part 2: order flow imbalance

**The idea.** [Derivation 1](#1-the-imbalance-of-one-event).

**Worked example** (a test in the repository). Start: bid 100.00 × 500, ask 100.01 × 300.

| Event | Quotes after | Which lines count | e |
| --- | --- | --- | ---: |
| A buy order for 200 joins the bid | bid 100.00 × 700 | bid unchanged: 700 - 500 | +200 |
| A buyer takes all 300 at the ask | ask 100.02 × 400 | ask rose: + old ask size | +300 |
| A sell order for 150 arrives inside the spread | ask 100.01 × 150 | ask fell: - new ask size | -150 |
| All 700 at the bid are cancelled | bid 99.99 × 400 | bid fell: - old bid size | -700 |
| A buy order for 100 arrives at 100.00 | bid 100.00 × 100 | bid rose: + new bid size | +100 |

Sum: 200 + 300 - 150 - 700 + 100 = -250 shares. Over these five events the mid went from 100.005 to 100.005
(bid 100.00, ask 100.01 at both ends): an example of why the relationship is statistical, not exact.

**Question 1. A market buy order takes 300 of the 500 shares at the ask. What is e? Then a second one takes the
remaining 200 and the ask moves up a tick to a level holding 900. What is e for that event, and what looks odd
about it?**
First: ask price unchanged, so both ask lines count: -200 + 500 = +300. Second: the ask rose, so only "+ old
ask size" counts: +200. What looks odd is that the 900 shares at the new ask do not appear at all. That is
right: they were already in the book one level up and nobody added them. The formula counts what was added and
removed at the best prices, not how much happens to sit there afterwards.

**Question 2. In ITCH a replaced order is one message but two changes to the book. Why does that matter for
the imbalance, and what did you do?**
If the only order at the best bid is replaced by one a tick higher, the book between the two steps shows the
bid one level down. Row by row, the formula sees the bid fall (minus the old size) and then rise (plus the new
size). State by state, it sees one move up (plus the new size only). The totals differ. That
half-way book never existed at the exchange, so the main measure compares the book after each *message*. It
matters in practice: for AAPL the two versions differ for
3,722
messages in the hours kept, and for
1,262 of the
1,980 ten-second windows. LOBSTER's files do not
mark replacements, so the 2012 day can only be measured row by row; I report 2019 both ways so the days can be
compared like for like. The regression changes little: R² moves most for AMZN (0.4451 by state, 0.4594 row by row) and least for MSFT (0.8929 and 0.8929).

### Part 3: the regression, its intervals, and depth

**The idea.** [Derivations 2, 3, 4 and 6](#derivations-to-know-by-heart). Per stock and day, regress the
window's mid price change in ticks on its imbalance in shares. Read the slope as "ticks of price move per share
of net pressure".

**Worked example.** MSFT on the main day has a slope of
0.379
ticks per 1,000 shares. A window with an imbalance of +5,000 shares is therefore expected to see the mid rise by
about five times that. The typical size of MSFT's 10 second imbalance (its standard deviation) is
6,557 shares.

**Question 1. AAPL's slope is
47.5
standard errors from zero. Does that make the result important?**
It makes it *not zero*. With 1,980
windows even a correlation of about 0.05 is statistically significant, so the t-statistic says little about
importance. Importance is the size of the effect and R²: how
much of the price change the imbalance accounts for. And the interval is honest only if the standard error is,
which is why it is Newey-West and not the textbook formula. Also, it is one day: the interval says how precisely
the slope is pinned down for that day, not how much it varies from day to day.

**Question 2. You find λ of about
1.7 where the paper's simple model
says 1. What would you check before believing it?**
(a) Five points: three degrees of freedom. (b) Confounding: my shallow-book stocks are the high-priced ones with
spreads of tens of ticks, so "depth" also stands for "tick is tiny relative to price". Measuring the slope in
ticks makes those stocks' slopes large for a reason that is not depth. A fairer comparison would use stocks with
similar spreads, or measure price changes in units of the spread. (c) Pooling the half hours of all stocks looks
precise (55 points) but is the same five-stock comparison repeated eleven times; I do not quote that fit.
(d) The clean test is within a stock, each stock with its own constant. I ran it: λ is
0.75 on the main day and
1.07 on the second, both intervals
holding 1, but wide, because depth barely moves within a day. With a month of data and fifty stocks, as in the
paper, each of these could be dealt with.

### Part 4: out of sample, and prediction

**The idea.** [Derivation 5](#5-out-of-sample-r²). Two different questions that are easy to mix up. (i) Is the
*relationship* stable? Fit in the morning, test in the afternoon, same-window regression. (ii) Is there a
*forecast*? Regress the next window's change on this window's imbalance.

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

**Question 1. The out-of-sample R² of the same-window regression is high. Why is that not a trading result?**
Because the explanatory variable is measured over the same 10 seconds as the price change. To use it you would
need to know the window's order flow before the window happens. "Out of sample" here means only that the slope
learned in the morning still describes the afternoon. The forecast test is the next-window regression, and that
one finds almost nothing.

**Question 2. Three of your next-window slopes on the main day are negative. What could a negative slope
mean, and would you trade it?**
A negative slope means that after a window of buying pressure the mid tends to slip back a little: a partial
reversal, the kind of thing you would expect if some of the price move was a temporary response to liquidity
being used up and then refilled. But of the 3 negative slopes, the 95% interval holds zero for 3, the largest R² is 0.0020, and out of sample 3 do worse than a constant. So I would not trade it; I would say the data are
consistent with no relation, and that the sign is a hint about mean reversion at most. To take it further I
would look at shorter horizons and at whether the effect is larger than half the spread.

### Part 6: the simulated exchange

**The idea.** Run the same measurement on QuantLab, a simulator with a real matching engine and made-up traders,
and explain any difference from the real market. The market is the one of QuantLab's own market-making study: a
market maker that re-places a bid and an ask every second, noise traders with limit orders around the mid
price, liquidity traders with market orders, and informed traders with a noisy view of a hidden value. I ran
the 1,000 sessions of 30 seconds that the study registered for its evaluation (seeds from `docs/learning/phase_05/evaluation/registration.json`), and 45 long sessions of 600 seconds with the first 45 of those seeds and nothing but the length of the session changed. Each is run under both of the study's quoting policies. 2,000 of the 2,000 runs of the study's own sessions have exactly the number of events the study recorded for them, which checks the seeds, the arrival rates and the length, though not the quoting policy.

|  | Time with a bid and an ask | Average depth (shares a side) | Windows used | Slope (ticks per share) | Slope × depth | R² [95% interval] | Empty side as no shares: windows | Empty side as no shares: slope × depth | Empty side as no shares: R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QuantLab, 45 sessions of 600 s, fixed quotes | 77.9% | 2.83 | 1,064 of 2,700 | 0.2585 | 0.731 | 0.632 [0.594, 0.668] | 1,620 | 0.783 | 0.601 |
| QuantLab, 45 sessions of 600 s, inventory-aware quotes | 98.2% | 2.82 | 2,144 of 2,700 | 0.3396 | 0.958 | 0.670 [0.645, 0.694] | 2,496 | 1.045 | 0.640 |
| QuantLab, 1,000 sessions of 30 s, fixed quotes | 85.1% | 2.59 | 447 of 3,000 | 0.2048 | 0.530 | 0.622 [0.571, 0.676] | 1,282 | 0.712 | 0.586 |
| QuantLab, 1,000 sessions of 30 s, inventory-aware quotes | 92.0% | 2.58 | 723 of 3,000 | 0.2867 | 0.740 | 0.632 [0.596, 0.667] | 1,599 | 1.122 | 0.571 |
| Nasdaq, 27 March 2019, five stocks, hours kept | 100.0% | 48.2 to 1,683.7 | 1,980 of 1,980 | 0.00009 to 0.04095 | 0.145 to 1.975 | 0.302 to 0.893 | the same windows | the same | the same |

**Question 1. How do the simulated slope and R² compare with the real ones, and what explains the gap?**
At 10 seconds, by the rule I used for the real data, R² is 0.632 (fixed quotes) and 0.670 (inventory-aware quotes) in the long sessions and 0.622 (fixed quotes) and 0.632 (inventory-aware quotes) in the study's own, against 0.302 to 0.893 for the five stocks on 27 March 2019 (average 0.663). The slope times the average depth is 0.731 (fixed quotes) and 0.958 (inventory-aware quotes) in the long sessions and 0.530 (fixed quotes) and 0.740 (inventory-aware quotes) in the study's own, against 0.145 to 1.975 for the five stocks; the stylised model gives
0.5. So the simulation reproduces the straight line, with an R² inside the real range and near its average.
The slope times depth is inside the real range too, but it is not one number: it runs from about one to a little over two
times the model's 0.5 depending on the quoting policy, the length of the session and how I treat instants when
the book has no bid or no ask. In the long sessions the book lacks a bid or an ask for 22.1% (fixed quotes) and 1.8% (inventory-aware quotes) of the time; of 2,700 ten-second windows the rule of the real data keeps 1,064 (fixed quotes) and 2,144 (inventory-aware quotes) and the extension 1,620 (fixed quotes) and 2,496 (inventory-aware quotes); the standard deviation of the price change in the windows kept is 4.08 (fixed quotes) and 6.35 (inventory-aware quotes) ticks by the first rule and 4.28 (fixed quotes) and 7.11 (inventory-aware quotes) by the second. In the study's own sessions the book lacks a bid or an ask for 14.9% (fixed quotes) and 8.0% (inventory-aware quotes) of the time; of 3,000 ten-second windows the rule of the real data keeps 447 (fixed quotes) and 723 (inventory-aware quotes) and the extension 1,282 (fixed quotes) and 1,599 (inventory-aware quotes); the standard deviation of the price change in the windows kept is 2.76 (fixed quotes) and 4.65 (inventory-aware quotes) ticks by the first rule and 3.91 (fixed quotes) and 7.53 (inventory-aware quotes) by the second. The windows the first rule keeps are calmer and
give a lower slope, so I would quote the simulated slope as a range. Slopes per share are not comparable
because the simulated book rests a few shares where real books rest tens to thousands, which is why I compare
slope times depth. Two more caveats I would volunteer: the simulated mid price includes the market maker's own
quotes, and noise traders price their orders around the current mid, so part of the relation is built into the
simulation's rules; and my window edges fall exactly on the market maker's refresh times, which costs windows.
With no settings at all, `run_simulation()` gives one session of 5 seconds and 7 orders with no market maker, in which the book has a bid and an ask together in 0 of 12 states, so no line can be fitted to it.

**Question 2. The simulation produced a high R². What does that tell you?**
Less than it seems. If random traders add and remove orders in a book of roughly constant depth, the mid price
*must* move in proportion to the net of additions and removals; that is the mechanics of derivation 2. So the
high R² in simulation suggests that the result is largely a property of how limit order books work, not of
informed trading; I did not run it without informed traders, so I cannot say how much they add. That is consistent with the paper's stylised model, which derives the straight line from mechanics alone. What a simulation could add is a controlled test of
the depth law: change the depth, hold everything else fixed, and see whether the slope scales as 1 / depth,
which the real data cannot do cleanly with five stocks.

## What I would say I got wrong or could not settle

* I could not confirm from the versions of the paper I could read whether the published analysis drops the
  first and last half hour. I chose 30 minutes for the reasons in question 9 and report four cuts.
* An early version of the trade counts counted a trade between two displayed orders twice, once for each side's
  message. Nasdaq marks one of the two as "not printable" for exactly this reason. Finding it took a check of
  the specification, not a statistical test.
* The two days are not measured identically (replaced orders), and the second day could not be screened for
  news the way the first was.
* The depth result rests on five stocks that differ in price and spread as well as depth.
* The books were never compared with a vendor's reconstruction of the same day.

## CV line

Rebuilt 5 Nasdaq order books from a 422,264,305-message ITCH file in Python; order flow imbalance explained 10 s price moves with mean R² 0.663
