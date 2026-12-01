import numpy
try:
    import usstock
except ModuleNotFoundError:
    # usstock is only required when individual stock tickers are configured.
    usstock = None
import statistics
import random
import math
from collections import defaultdict


# ============================================================
# PORTFOLIO ALLOCATIONS
# ============================================================

INITIAL_PERCENT_S_AND_P = 0.0
INITIAL_PERCENT_BONDS = 0.34
INITIAL_PERCENT_ASSETS = 0.0

INITIAL_STOCKS_LIST = [("VT", 0.075), ("XLP", 0.06), ("IJH", 0.06), ("XLV", 0.045), ("XLF", 0.03), ("XLK", 0.03), ("QLYS", 0.018), ("SAP", 0.018), ("TSM", 0.018), ("DG", 0.006), ("URBN", 0.006), ("SN", 0.006), ("AYI", 0.018), ("IBEX", 0.018), ("PJT", 0.018), ("EVR", 0.018), ("VCTR", 0.018), ("AXIAY", 0.018), ("CRH", 0.018), ("RICFY", 0.036), ("RGEDF", 0.036), ("HRMY", 0.036), ("CWCO", 0.027), ("SBS", 0.027)]

# Phase 2 (2033-2042) holds these investments in these proportions; by
# default the same as phase 1 (replace them with numbers / a list for a
# different phase 2 mix).
LATER_PERCENT_S_AND_P = INITIAL_PERCENT_S_AND_P
LATER_PERCENT_BONDS = INITIAL_PERCENT_BONDS
LATER_PERCENT_ASSETS = INITIAL_PERCENT_ASSETS
LATER_STOCKS_LIST = INITIAL_STOCKS_LIST

# True: the phase 2 stock-vs-bond split is set each year by
# determine_later_allocation from what the remaining withdrawals need
# (100% bonds while bonds alone can fund them, moving into the stocks
# above only when a run falls behind).
# False: every phase 2 year uses exactly the LATER_* percentages above,
# rebalanced back to them each year.
DYNAMIC_PHASE_2_ALLOCATION = True

# With the dynamic allocation, a run that falls behind (bonds alone can
# no longer fund its remaining payments) aims this much above what it
# needs, taking a larger stock share, so a stretch of lower returns
# doesn't leave it just short of the last payment. Runs that stay on
# track are unaffected and stay 100% in bonds.
PHASE_2_DANGER_BUFFER = 25000

# Portfolio name used in the graph captions ("Figure 1: ... of our v5
# portfolio in a normal market scenario"). None = name it after this file
# ("v5 portfolio" for monte_carlo_sim_portfolio_v5.py).
PORTFOLIO_NAME = None

# ============================================================
# MARKET SCENARIO (STRESS TEST)
# ============================================================
# Makes markets worse for SCENARIO_LENGTH years starting in
# SCENARIO_START_YEAR; every other year is normal. Returns stay random
# (a stressed year can still come out positive), they are just drawn
# from a worse, more volatile distribution.
#
# The volatility multipliers model panic: they widen losses only, so a
# 2.5x multiplier makes bad years 2.5x as bad while good years keep
# their normal size. Each stressed year's average return still drops by
# exactly the stated amount. (Widening gains too made a crash year's
# best case a several-hundred-fold gain.)
#
#   "normal"            no stress
#   "oil_shock"         war or politics cuts off oil; fuel, shipping and
#                       manufacturing costs squeeze every company.
#                       Stocks -15% with 2x volatility. Inflation hits
#                       bonds too, so stocks and bonds fall together
#   "rate_spike"        inflation gets out of hand and the central bank
#                       hikes hard; loans get expensive, hiring stops.
#                       Stocks -13.5% with 1.5x volatility, bonds lose
#                       value alongside them, T-bill rate jumps 3 points
#   "banking_collapse"  a big bank / housing failure freezes lending, so
#                       companies can't pay suppliers or payroll.
#                       Stocks -30% with 2.5x volatility, and every risky
#                       asset (stocks, bonds, gold) moves with the market
#                       at the same high correlation: nothing escapes
#   "hype_crash"        a hyped sector (HYPE_SECTORS) turns out not to
#                       make money and collapses: -20% with 2x
#                       volatility. Defensive sectors get +2%, the rest
#                       of the market is left alone
#   "us_stock_crash"    US stocks turn out to be overvalued and fall:
#                       the S&P 500 and US holdings -25% with 2x
#                       volatility. International holdings (see
#                       INTERNATIONAL_FUNDS) and bonds are unaffected
#   "stock_crash"       stocks everywhere fall: -25% with 2x volatility,
#                       US and international alike. Bonds are unaffected
#
# "Stocks -15%" means 15 points off the expected return (the S&P 500's
# 11% becomes -4%). Individual holdings lose that times their historical
# beta, so a low-beta stock falls less than a high-beta one.
#
# Timing matters: a crash just before 2033 lowers the 2033 balance (and
# the variable withdrawal); after 2033 stock losses only hit paths that
# stayed invested in stocks, but bond losses hit every path.
MARKET_SCENARIO = "normal"
SCENARIO_START_YEAR = 2031
SCENARIO_LENGTH = 1

# Yahoo sector names: "Technology", "Financial Services", "Healthcare",
# "Energy", "Industrials", "Consumer Cyclical", "Consumer Defensive",
# "Utilities", "Basic Materials", "Real Estate", "Communication Services"
HYPE_SECTORS = ["Technology"]
DEFENSIVE_SECTORS = ["Healthcare", "Utilities", "Consumer Defensive"]

# Share of the S&P 500 in HYPE_SECTORS (tech is roughly 30%). In a hype
# crash the index only takes this share of the sector's drop.
HYPE_SECTOR_SP_WEIGHT = 0.30

# Normally the bond sleeve just earns the T-bill rate. In a stressed
# year with a bond hit it also gets a random price move of this size,
# correlated with the stock market.
STRESS_BOND_STD = 0.06

# Settings for each stressed year:
#   stock_return_drop        subtracted from the S&P 500 mean (and from
#                            holdings, times their beta)
#   stock_vol_mult           multiplies the size of stock losses
#   bond_return_drop         subtracted from the bond sleeve's return
#   stock_bond_correlation   correlation of the bond move with stocks
#   tbill_rate_jump          added to the next year's T-bill rate
#   risky_asset_correlation  every holding, gold and bonds correlate
#                            with the S&P 500 at this one value
#   gold_return_drop         subtracted from the gold mean
#   sector_return_drop       subtracted from HYPE_SECTORS holdings
#   sector_vol_mult          multiplies the size of HYPE_SECTORS losses
#   defensive_return_boost   added to DEFENSIVE_SECTORS holdings
#   us_stocks_only           stock_return_drop / stock_vol_mult skip
#                            international holdings
SCENARIOS = {
    "normal": {},
    "oil_shock": {
        "stock_return_drop": 0.15,
        "stock_vol_mult": 2.0,
        "bond_return_drop": 0.05,
        "stock_bond_correlation": 0.50,
    },
    "rate_spike": {
        "stock_return_drop": 0.135,
        "stock_vol_mult": 1.5,
        "bond_return_drop": 0.10,
        "stock_bond_correlation": 0.50,
        "tbill_rate_jump": 0.03,
    },
    "banking_collapse": {
        "stock_return_drop": 0.30,
        "stock_vol_mult": 2.5,
        "bond_return_drop": 0.05,
        "risky_asset_correlation": 0.90,
        "gold_return_drop": 0.15,
    },
    "hype_crash": {
        "sector_return_drop": 0.20,
        "sector_vol_mult": 2.0,
        "defensive_return_boost": 0.02,
    },
    "us_stock_crash": {
        "stock_return_drop": 0.25,
        "stock_vol_mult": 2.0,
        "us_stocks_only": True,
    },
    "stock_crash": {
        "stock_return_drop": 0.25,
        "stock_vol_mult": 2.0,
    },
}


# ============================================================
# CONTRIBUTIONS / WITHDRAWALS
# ============================================================

INITIAL_CONTRIBUTION = 150000
ANNUAL_WITHDRAWAL = 50000

# The 2033 variable withdrawal:
# 1. At the beginning of 2031, each run estimates it: it projects its
#    2033 balance as if 2031-2032 returns land at the 10th percentile
#    (the baseline), the 50th (most likely) and the 90th (see
#    estimate_2033_withdrawal), and applies the withdrawal policy below
#    to each projected balance. The estimate is only reported; it never
#    limits the actual withdrawal.
# 2. At the beginning of 2033, the policy is applied to the actual
#    balance: if it is above WITHDRAWAL_RETAINED_VALUE, everything
#    above that is withdrawn (everything above
#    WITHDRAWAL_RETAINED_FLOOR_VALUE if that excess is smaller than the
#    regular $50k payment); otherwise the tiered amounts below apply.
#    The retained
# balance starts in bonds, and is re-checked every year like any other
# balance: if bonds alone fall behind the remaining payments, part of
# it moves into stocks (see determine_later_allocation).
#
# The variable withdrawal is separate from the regular $50k payment,
# which is always taken in 2033 as well. Amounts below are the
# variable portion only.
#
# Kept amount, set with optimize_withdrawal.py (Oct 2026): $400k is the
# lowest value that keeps success at or above 95% in normal markets
# (96.0%, mean variable withdrawal ~$276k vs ~$217k at $460k).
# It sits on a cliff: $390k gives ~88% and $380k ~71%, because $400k of
# T-bills only just covers the nine $50k payments at the model's 4.25%
# long-run rate, so it is the first thing to fail if T-bill rates run
# low after 2033. $420k (98.6%, ~$19k less withdrawal) leaves more room.
WITHDRAWAL_RETAINED_VALUE = 400000

# Must be exactly $50k (one regular payment) below the kept amount, or
# the variable withdrawal can go negative for balances just above it.
WITHDRAWAL_RETAINED_FLOOR_VALUE = WITHDRAWAL_RETAINED_VALUE - ANNUAL_WITHDRAWAL
WITHDRAWAL_TARGET_VALUE = 500000
WITHDRAWAL_LARGE_AMOUNT = 200000
WITHDRAWAL_STANDARD_AMOUNT = 100000
WITHDRAWAL_HEALTHY_AMOUNT = 125000
WITHDRAWAL_VERY_HEALTHY_AMOUNT = 150000
WITHDRAWAL_MINIMUM_AMOUNT = 0

# The minimum (no variable withdrawal, only the regular $50k) is
# reserved for portfolios that cannot safely support the normal $100k
# variable withdrawal while still funding the remaining $50k annual
# payments at the central T-bill return.
# Regular $50k payments still owed AFTER 2033: 2034-2042 = 9.
# (The 2033 payment is counted separately as part of the 2033 draw.)
WITHDRAWAL_REMAINING_PAYMENT_COUNT = 9
WITHDRAWAL_VERY_HEALTHY_VALUE = 700000


# ============================================================
# MODEL PARAMETERS
# ============================================================

# ------------------------------------------------------------
# S&P 500 model
# ------------------------------------------------------------
# Returns are generated directly from a Student-t distribution.
# These are arithmetic annual-return targets.
SP_MEAN = 0.11
SP_STD = 0.194
SP_T_DF = 5

# Part of the S&P 500's return paid as dividends (its yield is about
# 1.2-1.3%). Only used to report where returns come from; the simulated
# return is the same either way.
SP_DIVIDEND_YIELD = 0.013


# ------------------------------------------------------------
# Treasury bill / CIR model
# ------------------------------------------------------------
# The T-bill rate is modeled as a mean-reverting CIR process:
#
#   dr = kappa * (theta - r) * dt
#        + sigma * sqrt(max(r, 0)) * dW
#
# The process stays non-negative and tends toward 4.25%.
TBILL_INITIAL_RATE = 0.0425
TBILL_LONG_RUN_RATE = 0.0425
TBILL_KAPPA = 0.75
TBILL_SIGMA = 0.12


# ------------------------------------------------------------
# Bond ladder
# ------------------------------------------------------------
# Before the withdrawals start, the bond sleeve holds Treasury notes
# that mature at the end of NOTE_MATURITY_YEAR - 1 (just before the
# 2033 variable withdrawal), so the yield is locked in for the whole
# stretch. From NOTE_MATURITY_YEAR on it holds one-year T-bills, each
# maturing just before the next $50k withdrawal.
#
# Notes are valued at market prices each year (as zero-coupon notes):
# when rates rise they lose value and when rates fall they gain, but
# money held to maturity earns exactly the yield it was bought at. New
# money added when the portfolio is rebalanced buys at that year's
# yield for the remaining term.
NOTE_MATURITY_YEAR = 2033

# A note's yield is the average T-bill rate expected over its life
# (from the CIR model above) plus this much per year of maturity, so a
# 6-year note pays about 0.6 points more than T-bills.
NOTE_TERM_PREMIUM_PER_YEAR = 0.001


# ------------------------------------------------------------
# Gold model
# ------------------------------------------------------------
# Gold gets a Student-t distribution with substantially heavier
# tails and higher volatility than the S&P 500.
GOLD_MEAN = 0.08
GOLD_STD = 0.25
GOLD_T_DF = 4


# ------------------------------------------------------------
# Individual-stock model
# ------------------------------------------------------------
# Individual stocks are simulated in log space (lognormal): a year's
# return can never fall to -100%, and big gains stay possible, which
# matches how real stock returns are skewed. Each stock's arithmetic
# mean/std targets below are converted so the simulated returns still
# average out to them.
STOCK_TARGET_RETURN = 0.08
STOCK_MEAN_SHRINKAGE = 0.50

# Fraction of each stock's non-market variance driven by its sector
# factor. 0.30 means stocks in the same sector have meaningful extra
# positive correlation without moving identically.
STOCK_SECTOR_CORRELATION = 0.30

# Each holding's correlation with the S&P 500 is its own historical
# correlation (annual returns), calculated at startup and stored in
# STOCK_SP_CORRELATIONS. A holding with fewer than
# STOCK_MIN_CORRELATION_YEARS overlapping years (too few to measure
# reliably) uses the average of the holdings that have enough history,
# or STOCK_DEFAULT_SP_CORRELATION if none do. Capped so nothing moves
# in perfect lockstep with the index.
STOCK_SP_CORRELATIONS = {}
STOCK_DEFAULT_SP_CORRELATION = 0.60

# Historical beta (how much the holding moved per 1% S&P 500 move),
# from untrimmed annual returns. Used in stress-test years to scale the
# market's drop for each holding (a beta-1.5 stock loses 1.5x the
# S&P 500's stock_return_drop). Same fallback rules as the correlations.
STOCK_SP_BETAS = {}
STOCK_DEFAULT_SP_BETA = 1.0

# Each holding's dividend yield: its total return (dividends reinvested)
# minus its price-only return, averaged over the last
# DIVIDEND_YIELD_YEARS complete years. Calculated at startup and stored
# in STOCK_DIVIDEND_YIELDS. Only used to report where returns come
# from; the simulated returns are the same either way.
STOCK_DIVIDEND_YIELDS = {}
DIVIDEND_YIELD_YEARS = 5
STOCK_MAX_SP_CORRELATION = 0.95
STOCK_MIN_CORRELATION_YEARS = 10

# A holding with no sector (none in its tuple or STOCK_SECTORS, and none
# found online) gets its own group, e.g. "Other (VEA)", so unrelated
# funds don't share a sector shock and move together for no reason.
DEFAULT_STOCK_SECTOR = "Other"

# Optional fallback sector map. Add tickers here if you do not
# want to put the sector directly into each stock tuple.
STOCK_SECTORS = {
    # "AAPL": "Technology",
    # "MSFT": "Technology",
    # "NVDA": "Technology",
    # "JPM": "Financials",
    # "XOM": "Energy",
    # "JNJ": "Healthcare",
}

# Holdings without a sector in their tuple or in STOCK_SECTORS get one
# looked up at startup (used for sector shocks and sector crashes).
AUTO_DETECT_SECTORS = True

# Sector ETFs map to their sector directly (Yahoo has no sector for
# funds). Broad funds such as VT or IJH each get their own "Other" group.
SECTOR_FUNDS = {
    "XLK": "Technology", "VGT": "Technology",
    "XLF": "Financial Services", "KRE": "Financial Services",
    "XLV": "Healthcare", "XLE": "Energy", "XOP": "Energy",
    "XLI": "Industrials", "XLY": "Consumer Cyclical",
    "XLP": "Consumer Defensive", "XLU": "Utilities",
    "XLB": "Basic Materials", "VAW": "Basic Materials",
    "XLRE": "Real Estate", "XLC": "Communication Services",
}

# Holdings outside the US, for the "us_stock_crash" scenario. Stocks are
# classified at startup from Yahoo's company profile (its country) and
# stored in INTERNATIONAL_HOLDINGS. Funds have no profile, so
# international funds are listed here; any other fund counts as US
# (including global funds such as VT, which are about 60% US).
INTERNATIONAL_FUNDS = {
    "VEA", "VEU", "VXUS", "VWO", "VEXC", "VGK", "VPL", "EFA", "IEFA",
    "EEM", "IEMG", "IXUS", "ACWX", "SCHF", "SCHE", "SPDW", "EWJ", "EWZ",
    "FXI", "MCHI", "INDA",
}
INTERNATIONAL_HOLDINGS = set()

# Winsorization limits for historical stock returns.
STOCK_LOWER_PERCENTILE = 0.05
STOCK_UPPER_PERCENTILE = 0.95


# ============================================================
# TREASURY BILL / CIR MODEL
# ============================================================

def simulated_tbill_return(current_rate):
    """
    Generate the next year's T-bill rate using a Cox-Ingersoll-Ross
    (CIR) mean-reverting process.

    Returns:
        next_rate: decimal annual T-bill return/rate
    """

    dt = 1.0
    shock = random.gauss(0.0, 1.0)

    next_rate = (
        current_rate
        + TBILL_KAPPA
        * (TBILL_LONG_RUN_RATE - current_rate)
        * dt
        + TBILL_SIGMA
        * math.sqrt(max(current_rate, 0.0))
        * math.sqrt(dt)
        * shock
    )

    # Euler discretization can very occasionally step below zero.
    # T-bill rates cannot be negative in this model.
    return max(next_rate, 0.0)


def note_yield(tbill_rate, years):
    """
    Annual yield on a Treasury note maturing in `years` years when the
    T-bill rate is tbill_rate: the average T-bill rate the CIR model
    expects over those years, plus the term premium.
    """

    expected_total = 0.0
    rate = tbill_rate

    for _ in range(years):
        expected_total += rate
        rate += TBILL_KAPPA * (TBILL_LONG_RUN_RATE - rate)

    return expected_total / years + NOTE_TERM_PREMIUM_PER_YEAR * years


def note_return(tbill_rate, next_tbill_rate, years):
    """
    One year's return on a zero-coupon note with `years` years left:
    bought at this year's yield, valued a year later at next year's
    yield for the remaining years - 1.
    """

    price_now = (1.0 + note_yield(tbill_rate, years)) ** -years

    if years == 1:
        return 1.0 / price_now - 1.0

    price_next = (
        1.0 + note_yield(next_tbill_rate, years - 1)
    ) ** -(years - 1)

    return price_next / price_now - 1.0


# ============================================================
# HISTORICAL DATA
# ============================================================

# Annual returns keyed by year, cached per ticker so the S&P
# correlation calculation does not download the same data twice.
_returns_by_year_cache = {}

# Same, from plain closes (price change only, no dividends), for the
# dividend yields.
_price_returns_by_year_cache = {}
SP500_CACHE_KEY = "__SP500_INDEX__"


def stock_data(ticker_list):
    """Annual-return lists (oldest first) for each configured stock."""

    annual_returns = []

    for ticker in ticker_list:

        returns_by_year = stock_returns_by_year(ticker[0])

        annual_returns.append([
            returns_by_year[year]
            for year in sorted(returns_by_year)
        ])

    return annual_returns


def stock_returns_by_year(ticker):
    """Return {year: annual return} for one stock ticker."""

    ticker = ticker.upper()

    if ticker in _returns_by_year_cache:
        return _returns_by_year_cache[ticker]

    if usstock is None:
        raise ModuleNotFoundError(
            "usstock is required when individual stock tickers are configured."
        )

    rows, source, errors = fetch_price_rows(ticker)

    if rows:
        print(f"{ticker}: {len(rows)} price rows from {source}")
    else:
        # Don't crash the whole run on one bad ticker. An empty history
        # makes stock_distribution_parameters fall back to the
        # STOCK_TARGET_RETURN / 25% volatility defaults.
        print(
            f"WARNING: no price data for {ticker}; using default "
            f"return/volatility. Errors: {' | '.join(errors)}"
        )

    returns_by_year = annual_returns_from_rows(rows)

    # stock_distribution_parameters needs 5 annual returns; with fewer
    # it silently uses the defaults, so say so.
    if rows and len(returns_by_year) < 5:
        print(
            f"WARNING: {ticker} has only {len(returns_by_year)} full years "
            f"of price history; using default "
            f"{STOCK_TARGET_RETURN:.0%} return / 25% volatility."
        )

    _returns_by_year_cache[ticker] = returns_by_year
    _price_returns_by_year_cache[ticker] = annual_returns_from_rows(
        rows, dividends=False
    )

    return returns_by_year


def _yahoo_rows_with_adjclose(ticker, interval):
    """
    Yahoo chart rows that keep the dividend-adjusted close.

    usstock.chart() drops Yahoo's "adjclose" series, which turns ETF and
    dividend-stock returns into price-only returns (understating them by
    the dividend yield). This calls the same endpoint but keeps adjclose,
    and falls back to usstock.chart() if the library's internals change.
    """

    import datetime as dt

    yahoo = getattr(usstock, "_yahoo", None)

    if yahoo is None or not hasattr(yahoo, "_chart"):
        return usstock.chart(
            ticker, period="max", interval=interval
        ).get("rows", [])

    result = yahoo._chart(ticker, "max", interval, "div,split")

    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators") or {}
    quote = (indicators.get("quote") or [{}])[0] or {}
    closes = quote.get("close") or []
    adj = (indicators.get("adjclose") or [{}])[0] or {}
    adjcloses = adj.get("adjclose") or []

    rows = []

    for i, ts in enumerate(timestamps):
        close = closes[i] if i < len(closes) else None
        adjclose = adjcloses[i] if i < len(adjcloses) else None

        if close is None and adjclose is None:
            continue

        rows.append({
            "date": dt.datetime.fromtimestamp(
                ts, dt.timezone.utc
            ).strftime("%Y-%m-%d"),
            "close": close,
            "adjclose": adjclose,
        })

    # A dividend-adjusted close is the close scaled down by past
    # dividends, so it must be positive and no higher than the close.
    # Yahoo's adjustment is occasionally corrupt (e.g. RGEDF has
    # adjusted closes of -$4 billion); if so, use the plain closes.
    corrupt = any(
        row["adjclose"] is not None
        and row["close"] is not None
        and not 0 < row["adjclose"] <= row["close"] * 1.01
        for row in rows
    )

    if corrupt:
        print(
            f"WARNING: {ticker} has invalid dividend-adjusted prices on "
            f"Yahoo; using unadjusted closes (dividends not included)."
        )
        for row in rows:
            row["adjclose"] = None

    return rows


def fetch_price_rows(ticker):
    """
    Try several sources, returning (rows, source_name, errors).

    1. Yahoo daily, max range (with dividend-adjusted closes)
    2. Yahoo monthly, max range
    3. CBOE delayed-quotes CDN (usstock.ohlcv_history), which also
       carries ETFs; price-only, no dividend adjustment
    """

    # Yahoo writes class shares as BRK-B rather than BRK.B.
    yahoo_ticker = ticker.replace(".", "-")

    attempts = [
        ("Yahoo daily", lambda: _yahoo_rows_with_adjclose(yahoo_ticker, "1d")),
        ("Yahoo monthly", lambda: _yahoo_rows_with_adjclose(yahoo_ticker, "1mo")),
        ("CBOE", lambda: usstock.ohlcv_history(ticker).get("rows", [])),
    ]

    errors = []

    for name, fetch in attempts:
        try:
            rows = fetch()
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:150]}")
            continue

        usable = [row for row in rows if _row_price(row) is not None]

        if len(usable) >= 2:
            return usable, name, errors

        errors.append(f"{name}: returned no usable rows")

    return [], None, errors


def sp500_returns_by_year():
    """Return {year: annual return} for the S&P 500 index."""

    if SP500_CACHE_KEY in _returns_by_year_cache:
        return _returns_by_year_cache[SP500_CACHE_KEY]

    if usstock is None:
        raise ModuleNotFoundError(
            "usstock is required when individual stock tickers are configured."
        )

    try:
        rows = usstock.ohlcv_history("SPX").get("rows", [])
    except Exception as exc:
        print(f"CBOE SPX failed ({type(exc).__name__}); trying Yahoo ^GSPC")
        rows = []

    if len(rows) < 2:
        rows, _, errors = fetch_price_rows("^GSPC")
        if not rows:
            print(f"WARNING: no S&P 500 data. Errors: {' | '.join(errors)}")

    returns_by_year = annual_returns_from_rows(rows)

    _returns_by_year_cache[SP500_CACHE_KEY] = returns_by_year

    return returns_by_year


def _price_keys(dividends=True):
    """
    Price fields to try, in order: dividend-adjusted closes first,
    unless dividends is False (price change only).
    """
    if dividends:
        return ("adjusted_close", "adjclose", "close")
    return ("close",)


def _row_price(row, dividends=True):
    """
    Dividend-adjusted close when available, otherwise the raw close.
    dividends=False always uses the raw close.
    """

    for key in _price_keys(dividends):
        value = row.get(key)
        if value is not None:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value

    return None


def annual_returns_from_rows(rows, dividends=True):
    """
    Convert price rows into {year: year-end to year-end return}.
    Returns include reinvested dividends when Yahoo provides
    dividend-adjusted closes; dividends=False uses plain closes.

    - Uses the last row of each year that actually has a price, so a
      missing final-day price doesn't throw away the whole year.
    - Only produces a return when the previous calendar year also has a
      year-end price, so a data gap can't turn a two-year move into one
      "annual" return.
    - Skips the first (partial) year and any year that isn't finished
      yet (e.g. the current year to date).
    - Uses the same price field (adjusted vs. raw) for both ends of
      each return so the two are comparable.
    """

    import datetime as dt

    rows = sorted(rows, key=lambda row: str(row["date"]))

    year_end = {}

    for row in rows:
        price = _row_price(row, dividends)

        if price is None:
            continue

        date_str = str(row["date"])[:10]
        year = int(date_str[:4])

        # Later rows overwrite earlier ones, leaving the last priced row.
        year_end[year] = (date_str, row)

    today = dt.date.today()

    returns_by_year = {}

    for year in sorted(year_end):

        if year - 1 not in year_end:
            continue

        end_date, end_row = year_end[year]
        _, start_row = year_end[year - 1]

        # Treat a year as complete only if it has data from mid-December
        # on (or it's a past year). The current year to date isn't a full
        # annual return and would understate volatility.
        if year >= today.year and end_date[5:] < "12-15":
            continue

        # Pick one price field that both endpoints have.
        start_price = end_price = None
        for key in _price_keys(dividends):
            s = start_row.get(key)
            e = end_row.get(key)
            if s is not None and e is not None:
                start_price, end_price = float(s), float(e)
                break

        if not start_price or not end_price or start_price <= 0 or end_price <= 0:
            continue

        returns_by_year[year] = end_price / start_price - 1

    return returns_by_year


# ============================================================
# S&P 500 MODEL
# ============================================================

def _student_t_scale(std, df):
    """Convert a desired standard deviation into scipy t scale."""
    if df <= 2:
        raise ValueError("Student-t df must be greater than 2.")
    return std * math.sqrt((df - 2) / df)


def student_t(df, loc, scale):
    """
    One Student-t draw. Same distribution as scipy's
    t.rvs(df=df, loc=loc, scale=scale) but ~45x faster, which matters
    when simulating thousands of paths.
    """
    return loc + scale * numpy.random.standard_t(df)


_STANDARD_NORMAL = statistics.NormalDist()


def student_t_cdf(t_value, df):
    """
    P(T <= t_value) for a Student-t with a whole-number df, from the
    closed-form series in Abramowitz & Stegun 26.7.3-4 (no scipy needed).
    """

    theta = math.atan(t_value / math.sqrt(df))
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    series = 0.0

    if df % 2:
        term = cos_t
        for j in range((df - 1) // 2):
            series += term
            term *= cos_t ** 2 * (2 * j + 2) / (2 * j + 3)
        inside = 2.0 / math.pi * (theta + sin_t * series)
    else:
        term = 1.0
        for j in range(df // 2):
            series += term
            term *= cos_t ** 2 * (2 * j + 1) / (2 * j + 2)
        inside = sin_t * series

    # inside = P(-t < T < t), signed like t_value.
    return 0.5 + 0.5 * inside


def normal_equivalent(market_shock):
    """
    The standard-normal shock at the same percentile as market_shock
    (that year's standardized Student-t S&P 500 draw).

    Stocks, bonds and gold move with the market through this rather
    than the raw draw: a Student-t draw can be 6-8 standard deviations
    in a rare year, and a lognormal stock return turns a shock that
    size into a several-hundred-fold gain. The percentile (and so the
    ranking of good and bad years) is unchanged.
    """

    raw_t = market_shock / _student_t_scale(1.0, SP_T_DF)
    probability = min(max(student_t_cdf(raw_t, SP_T_DF), 1e-12), 1 - 1e-12)
    return _STANDARD_NORMAL.inv_cdf(probability)


def lognormal_return(mean, std, shock, downside_mult=1.0):
    """
    1 + return = exp(log_mean + log_std * shock) for a standard-normal
    shock, with log_mean / log_std set so returns average `mean` with
    standard deviation `std`. A return can never fall to -100%.

    downside_mult (stress tests) widens only the losses: negative
    shocks are multiplied by it, and log_mean is lowered so the
    average return is still exactly `mean`.
    """

    # A stress test can push the mean to -100% or below; keep the
    # growth factor positive so the log is defined.
    growth = max(1.0 + mean, 0.05)
    log_variance = math.log(1.0 + (std / growth) ** 2)
    log_std = math.sqrt(log_variance)

    if downside_mult == 1.0:
        log_mean = math.log(growth) - log_variance / 2.0
    else:
        # E[exp(log_std * shock)] with losses widened: the two halves
        # of the normal distribution, each in closed form.
        widened = log_std * downside_mult
        expected_growth = (
            math.exp(widened ** 2 / 2.0) * _STANDARD_NORMAL.cdf(-widened)
            + math.exp(log_variance / 2.0) * _STANDARD_NORMAL.cdf(log_std)
        )
        log_mean = math.log(growth) - math.log(expected_growth)

        if shock < 0:
            shock *= downside_mult

    return math.exp(log_mean + log_std * shock) - 1.0


def simulated_sp_return(mean=SP_MEAN, std=SP_STD, downside_mult=1.0,
                        stressed=False):
    """
    Generate an S&P 500 annual return, normally from a Student-t
    distribution centered at 11% with a 19.4% standard deviation.

    In a stress-test year the same draw sets a lognormal return instead
    (see lognormal_return), with the losses widened by downside_mult:
    a widened Student-t would sometimes lose 100%.

    Returns:
        (sp_return, market_shock), where market_shock is the
        standardized draw (mean 0, standard deviation 1).
    """

    market_shock = _student_t_scale(1.0, SP_T_DF) * numpy.random.standard_t(
        SP_T_DF
    )

    if stressed:
        sp_return = lognormal_return(
            mean, std, normal_equivalent(market_shock), downside_mult
        )
    else:
        sp_return = max(mean + std * market_shock, -1.0)

    return sp_return, market_shock


# ============================================================
# GOLD MODEL
# ============================================================

def simulated_asset_return(mean=GOLD_MEAN, market_shock=0.0, correlation=0.0):
    """
    Generate a gold annual return from a heavy-tailed Student-t
    distribution centered at 8%.

    Gold is intentionally more volatile and has heavier tails than
    the S&P 500. Normally it is independent of the market; a stress
    test can give it a correlation with that year's market_shock.
    """

    own_shock = _student_t_scale(1.0, GOLD_T_DF) * student_t(
        df=GOLD_T_DF,
        loc=0.0,
        scale=1.0
    )

    return max(
        mean
        + GOLD_STD * correlated_shock(market_shock, correlation, own_shock),
        -1.0
    )


def correlated_shock(market_shock, correlation, own_shock=None):
    """
    A unit-variance shock with the given correlation to market_shock.
    own_shock is the independent part (a standard normal if omitted).
    """

    if own_shock is None:
        own_shock = random.gauss(0.0, 1.0)

    return (
        correlation * market_shock
        + math.sqrt(1.0 - correlation ** 2) * own_shock
    )


# ============================================================
# INDIVIDUAL STOCK MODEL
# ============================================================

def percentile_value(values, percentile):

    values = sorted(values)

    if not values:
        return 0

    position = percentile * (len(values) - 1)

    lower = int(position)
    upper = min(lower + 1, len(values) - 1)

    fraction = position - lower

    return (
        values[lower]
        + (values[upper] - values[lower]) * fraction
    )


def get_stock_sector(stock_entry):
    """
    Accept either:
        ("AAPL", 0.05)
    or:
        ("AAPL", 0.05, "Technology")

    The third element is preferred because it makes sector
    classification explicit.
    """

    ticker = stock_entry[0].upper()

    if len(stock_entry) >= 3 and stock_entry[2]:
        return str(stock_entry[2])

    return STOCK_SECTORS.get(
        ticker,
        f"{DEFAULT_STOCK_SECTOR} ({ticker})"
    )


# Results of stock_distribution_parameters, keyed by the id() of the
# historical-returns list (the list is stored too, so a reused id can't
# return the wrong entry).
_distribution_cache = {}


def stock_distribution_parameters(historical_returns):
    """
    Calculate the stock's historical mean/std after winsorization
    and shrink its mean toward the long-run equity target.

    Cached: the historical returns never change during a run, and
    recomputing them for every holding, year and path took over 90%
    of the simulation time.
    """

    key = id(historical_returns)
    cached = _distribution_cache.get(key)

    if cached is not None and cached[0] is historical_returns:
        return cached[1]

    result = _uncached_stock_distribution_parameters(historical_returns)
    _distribution_cache[key] = (historical_returns, result)
    return result


def _uncached_stock_distribution_parameters(historical_returns):

    if not historical_returns:
        return STOCK_TARGET_RETURN, 0.25

    if len(historical_returns) < 5:
        return STOCK_TARGET_RETURN, 0.25

    lower_bound = percentile_value(
        historical_returns,
        STOCK_LOWER_PERCENTILE
    )

    upper_bound = percentile_value(
        historical_returns,
        STOCK_UPPER_PERCENTILE
    )

    winsorized = [
        min(max(value, lower_bound), upper_bound)
        for value in historical_returns
    ]

    historical_mean = statistics.mean(winsorized)
    historical_std = statistics.stdev(winsorized)

    adjusted_mean = (
        historical_mean * (1 - STOCK_MEAN_SHRINKAGE)
        + STOCK_TARGET_RETURN * STOCK_MEAN_SHRINKAGE
    )

    return adjusted_mean, max(historical_std, 0.01)


def simulated_individual_stock_return(
    historical_returns,
    sector_shock=0.0,
    market_shock=0.0,
    sp_correlation=0.0,
    mean_shift=0.0,
    vol_mult=1.0
):
    """
    Generate one stock return.

    The stock retains its own historical mean/volatility, simulated as
    a lognormal return (see the individual-stock model settings). A shared
    S&P 500 shock gives the stock a correlation of sp_correlation with
    the index, and a common sector shock adds extra correlation among
    stocks in the same sector.

    sector_shock should be a standard-normal draw shared by every
    stock in the same sector for that simulated year.
    market_shock should be that year's market shock as a standard
    normal (see normal_equivalent).
    Stress tests use mean_shift to move the stock's mean and vol_mult
    to widen its losses (see lognormal_return).
    """

    mean, historical_std = stock_distribution_parameters(
        historical_returns
    )

    mean += mean_shift

    beta = max(
        -STOCK_MAX_SP_CORRELATION,
        min(sp_correlation, STOCK_MAX_SP_CORRELATION)
    )

    rho = max(
        0.0,
        min(STOCK_SECTOR_CORRELATION, 0.95)
    )

    # The market component accounts for beta^2 of variance.
    market_component = beta * market_shock

    # The sector and idiosyncratic components split the rest.
    non_market_variance = 1.0 - beta ** 2

    # The common sector component accounts for rho of that remainder.
    sector_component = (
        math.sqrt(rho * non_market_variance)
        * sector_shock
    )

    # The idiosyncratic component gets the remaining variance. It is
    # normal rather than Student-t: heavy tails in log space produce
    # absurd outliers (exp of a huge shock).
    idio_component = (
        math.sqrt((1.0 - rho) * non_market_variance)
        * random.gauss(0.0, 1.0)
    )

    shock = market_component + sector_component + idio_component

    return lognormal_return(mean, historical_std, shock, vol_mult)


# ============================================================
# PORTFOLIO RETURN
# ============================================================

# When set to a list (by the quarterly versions of this sim),
# calculate_return appends each year's per-holding weights and returns
# to it. None = record nothing (the normal case).
RETURN_LOG = None


def calculate_return(
    annual_returns,
    ticker_list,
    stocks,
    bonds,
    assets,
    tbill_rate,
    show_breakdown=False,
    year=None
):
    """
    Calculate one year's portfolio return. `year` applies the active
    MARKET_SCENARIO's overrides for that year.

    Returns:
        (total_return, next_tbill_rate)
    """

    individual_stock_return = 0.0

    # Empty (no stress) unless `year` is a stress-test year.
    stress = scenario_for_year(year)

    stock_drop = stress.get("stock_return_drop", 0.0)
    stock_vol = stress.get("stock_vol_mult", 1.0)
    sector_drop = stress.get("sector_return_drop", 0.0)
    sector_vol = stress.get("sector_vol_mult", 1.0)
    risky_correlation = stress.get("risky_asset_correlation")

    # The S&P 500 return is drawn first so individual stocks can
    # share its shock. In a hype crash the index only feels the hyped
    # sector's share of the drop and the extra volatility.
    sp_mean = SP_MEAN - stock_drop - sector_drop * HYPE_SECTOR_SP_WEIGHT
    sp_vol = stock_vol + (sector_vol - 1.0) * HYPE_SECTOR_SP_WEIGHT
    sp_std = SP_STD * sp_vol
    sp_return, market_shock = simulated_sp_return(
        sp_mean, SP_STD, sp_vol, stressed=bool(stress)
    )

    # Everything else follows the market through the normal equivalent
    # of the S&P 500's (fat-tailed) draw.
    market_z = normal_equivalent(market_shock)

    # One common shock per sector per simulated year.
    sector_shocks = {}

    # Per-holding detail for RETURN_LOG.
    holdings = []

    for i in range(len(ticker_list)):

        sector = get_stock_sector(ticker_list[i])

        if sector not in sector_shocks:
            sector_shocks[sector] = random.gauss(0.0, 1.0)

        ticker = ticker_list[i][0].upper()
        correlation = STOCK_SP_CORRELATIONS.get(
            ticker,
            STOCK_DEFAULT_SP_CORRELATION
        )

        if risky_correlation is not None:
            correlation = risky_correlation

        # Market-wide stress hits each holding by its beta (a US-only
        # crash skips international holdings); a hype crash hits only
        # the hyped sector and lifts defensive ones.
        if stress.get("us_stocks_only") and ticker in INTERNATIONAL_HOLDINGS:
            mean_shift = 0.0
            vol_mult = 1.0
        else:
            mean_shift = -stock_drop * STOCK_SP_BETAS.get(
                ticker,
                STOCK_DEFAULT_SP_BETA
            )
            vol_mult = stock_vol

        if sector in HYPE_SECTORS:
            mean_shift -= sector_drop
            vol_mult *= sector_vol
        elif sector in DEFENSIVE_SECTORS:
            mean_shift += stress.get("defensive_return_boost", 0.0)

        simulated_return = simulated_individual_stock_return(
            annual_returns[i],
            sector_shocks[sector],
            market_z,
            correlation,
            mean_shift,
            vol_mult
        )

        if RETURN_LOG is not None:
            stock_mean, stock_std = stock_distribution_parameters(
                annual_returns[i]
            )
            holdings.append({
                "weight": ticker_list[i][1],
                "return": simulated_return,
                "mean": stock_mean + mean_shift,
                "std": stock_std * vol_mult,
                "market_correlation": correlation,
                "is_stock": True,
                "income": STOCK_DIVIDEND_YIELDS.get(ticker, 0.0),
                "income_type": "dividends",
            })

        individual_stock_return += (
            simulated_return * ticker_list[i][1]
        )

    sp_contribution = stocks * sp_return

    # T-bills earn the rate in effect at the start of the year (that's
    # the rate you lock in when you buy them). The rate then evolves
    # for next year. Before NOTE_MATURITY_YEAR the bonds are notes
    # instead (see the bond ladder settings); their return is set
    # below, once next year's rate is known.
    bond_return = tbill_rate

    bond_drop = stress.get("bond_return_drop", 0.0)
    if bond_drop:
        # Stress-test year: inflation / panic knocks bond prices down,
        # moving with stocks instead of cushioning them.
        bond_correlation = stress.get(
            "stock_bond_correlation",
            risky_correlation or 0.0
        )
        bond_return += (
            -bond_drop
            + STRESS_BOND_STD
            * correlated_shock(market_z, bond_correlation)
        )

    next_tbill_rate = simulated_tbill_return(
        tbill_rate
    ) + stress.get("tbill_rate_jump", 0.0)

    # Interest the bonds earn this year (for RETURN_LOG): the T-bill
    # rate, or the notes' yield while holding notes. The rest of
    # bond_return is price change.
    bond_income = tbill_rate

    if year is not None and year < NOTE_MATURITY_YEAR:
        bond_return += note_return(
            tbill_rate,
            next_tbill_rate,
            NOTE_MATURITY_YEAR - year
        ) - tbill_rate
        bond_income = note_yield(tbill_rate, NOTE_MATURITY_YEAR - year)

    bond_contribution = bonds * bond_return

    asset_return = simulated_asset_return(
        GOLD_MEAN - stress.get("gold_return_drop", 0.0),
        market_z,
        risky_correlation or 0.0
    )
    asset_contribution = assets * asset_return

    if RETURN_LOG is not None:
        RETURN_LOG.append({
            "year": year,
            "holdings": holdings + [
                {
                    "weight": stocks,
                    "return": sp_return,
                    "mean": sp_mean,
                    "std": sp_std,
                    "market_correlation": 1.0,
                    "is_stock": True,
                    "income": SP_DIVIDEND_YIELD,
                    "income_type": "dividends",
                },
                {
                    # Smooth within the year unless a stress test
                    # gives the bonds a price shock.
                    "weight": bonds,
                    "return": bond_return,
                    "mean": bond_return,
                    "std": STRESS_BOND_STD if bond_drop else 0.0,
                    "market_correlation": (
                        bond_correlation if bond_drop else 0.0
                    ),
                    "is_stock": False,
                    "income": bond_income,
                    "income_type": "interest",
                },
                {
                    "weight": assets,
                    "return": asset_return,
                    "mean": GOLD_MEAN - stress.get("gold_return_drop", 0.0),
                    "std": GOLD_STD,
                    "market_correlation": risky_correlation or 0.0,
                    "is_stock": False,
                    "income": 0.0,
                    "income_type": None,
                },
            ],
        })

    total_return = (
        individual_stock_return
        + sp_contribution
        + bond_contribution
        + asset_contribution
    )

    if show_breakdown:

        print("\n--- RETURN BREAKDOWN ---")

        print(
            f"Individual stocks: "
            f"{individual_stock_return * 100:.2f}%"
        )

        print(
            f"S&P 500:           "
            f"{sp_contribution * 100:.2f}%"
        )

        print(
            f"Bonds:              "
            f"{bond_contribution * 100:.2f}%"
        )

        print(
            f"Gold/other assets:  "
            f"{asset_contribution * 100:.2f}%"
        )

        print(
            f"T-bill rate:        "
            f"{tbill_rate * 100:.2f}%"
        )

        print(
            f"TOTAL:              "
            f"{total_return * 100:.2f}%"
        )

        print("------------------------\n")

    return total_return, next_tbill_rate


# ============================================================
# ALLOCATION CHECK
# ============================================================

def check_allocation(
    stocks,
    bonds,
    assets,
    ticker_list
):

    stock_weight = sum(
        weight
        for _, weight, *rest in ticker_list
    )

    total = (
        stocks
        + bonds
        + assets
        + stock_weight
    )

    print("\n--- ALLOCATION CHECK ---")

    print(f"S&P 500:       {stocks:.2%}")
    print(f"Bonds:         {bonds:.2%}")
    print(f"Gold/other:     {assets:.2%}")
    print(f"Individual:    {stock_weight:.2%}")
    print(f"TOTAL:         {total:.2%}")

    print("------------------------")

    if abs(total - 1.0) > 0.001:

        print("!" * 70)
        print(
            f"WARNING: Portfolio allocation is {total:.2%}, not 100%.\n"
            f"Every return is multiplied by these weights, so the "
            f"simulation behaves as if {total:.2f}x invested (borrowing "
            f"for free). Results will be distorted."
        )
        print("!" * 70)


# ============================================================
# GET DATA
# ============================================================

def validate_stock_list(name, ticker_list):
    """Stop with a clear message if a stock entry is malformed."""

    for entry in ticker_list:
        if (
            not isinstance(entry, tuple)
            or len(entry) < 2
            or not isinstance(entry[0], str)
            or not entry[0].strip()
            or not isinstance(entry[1], (int, float))
        ):
            raise SystemExit(
                f"{name} has an invalid entry: {entry!r}. Each entry must "
                f'be ("TICKER", weight) or ("TICKER", weight, "Sector").'
            )


validate_stock_list("INITIAL_STOCKS_LIST", INITIAL_STOCKS_LIST)
validate_stock_list("LATER_STOCKS_LIST", LATER_STOCKS_LIST)

print(
    "Be patient. Getting ur data takes time..."
)

initial_annual_returns = stock_data(
    INITIAL_STOCKS_LIST
)

later_annual_returns = stock_data(
    LATER_STOCKS_LIST
)


# ============================================================
# STOCK / S&P 500 CORRELATION
# ============================================================

def holding_sp_correlations(ticker_lists):
    """
    {ticker: correlation with the S&P 500} for every configured stock,
    from annual returns over the years both have data.
    """

    tickers = sorted({
        stock_entry[0].upper()
        for ticker_list in ticker_lists
        for stock_entry in ticker_list
    })

    if not tickers:
        return {}

    sp_by_year = sp500_returns_by_year()

    measured = {}
    measured_betas = {}
    overlap = {}

    for ticker in tickers:

        stock_by_year = stock_returns_by_year(ticker)

        shared_years = sorted(
            set(stock_by_year) & set(sp_by_year)
        )
        overlap[ticker] = len(shared_years)

        if len(shared_years) < STOCK_MIN_CORRELATION_YEARS:
            continue

        stock_returns = [stock_by_year[year] for year in shared_years]
        sp_returns = [sp_by_year[year] for year in shared_years]

        try:
            measured[ticker] = statistics.correlation(stock_returns, sp_returns)
            measured_betas[ticker] = (
                statistics.covariance(stock_returns, sp_returns)
                / statistics.variance(sp_returns)
            )
        except statistics.StatisticsError:
            # One of the series is constant.
            measured.pop(ticker, None)
            continue

    # Holdings without enough history to measure get the average of
    # the ones that have it.
    if measured:
        fallback = statistics.mean(measured.values())
        fallback_beta = statistics.mean(measured_betas.values())
        fallback_label = "average of measured holdings"
    else:
        fallback = STOCK_DEFAULT_SP_CORRELATION
        fallback_beta = STOCK_DEFAULT_SP_BETA
        fallback_label = "default"

    correlations = {}

    print()
    print("STOCK / S&P 500 CORRELATIONS")
    print("-" * 70)

    for ticker in tickers:

        if ticker in measured:
            raw = measured[ticker]
            STOCK_SP_BETAS[ticker] = measured_betas[ticker]
            source = f"own, {overlap[ticker]} years"
        else:
            raw = fallback
            STOCK_SP_BETAS[ticker] = fallback_beta
            source = f"{fallback_label} (only {overlap[ticker]} years)"

        correlations[ticker] = max(
            -STOCK_MAX_SP_CORRELATION,
            min(raw, STOCK_MAX_SP_CORRELATION)
        )

        capped = " (capped)" if correlations[ticker] != raw else ""
        print(
            f"{ticker:8s} corr {correlations[ticker]:6.3f}{capped}  "
            f"beta {STOCK_SP_BETAS[ticker]:5.2f}  [{source}]"
        )

    print("-" * 70)

    return correlations


STOCK_SP_CORRELATIONS = holding_sp_correlations(
    [INITIAL_STOCKS_LIST, LATER_STOCKS_LIST]
)


def holding_dividend_yields(ticker_lists):
    """
    {ticker: average annual dividend yield} for every configured stock:
    total return minus price-only return, averaged over the last
    DIVIDEND_YIELD_YEARS complete years. 0 when Yahoo has no
    dividend-adjusted prices for it (the two returns are then equal).
    """

    tickers = sorted({
        stock_entry[0].upper()
        for ticker_list in ticker_lists
        for stock_entry in ticker_list
    })

    if not tickers:
        return {}

    yields = {}

    print()
    print(f"DIVIDEND YIELDS (average of the last {DIVIDEND_YIELD_YEARS} years)")
    print("-" * 70)

    for ticker in tickers:

        total_by_year = stock_returns_by_year(ticker)
        price_by_year = _price_returns_by_year_cache.get(ticker, {})

        years = sorted(
            set(total_by_year) & set(price_by_year)
        )[-DIVIDEND_YIELD_YEARS:]

        if years:
            yields[ticker] = max(0.0, statistics.mean(
                total_by_year[year] - price_by_year[year]
                for year in years
            ))
        else:
            yields[ticker] = 0.0

        print(f"{ticker:8s} {yields[ticker]:6.2%}  [{len(years)} years]")

    print("-" * 70)

    return yields


STOCK_DIVIDEND_YIELDS = holding_dividend_yields(
    [INITIAL_STOCKS_LIST, LATER_STOCKS_LIST]
)


def detect_sectors(ticker_lists):
    """
    Fill STOCK_SECTORS for holdings that don't specify a sector:
    sector ETFs from SECTOR_FUNDS, stocks from Yahoo's profile.
    """

    for ticker_list in ticker_lists:
        for entry in ticker_list:
            ticker = entry[0].upper()

            if (len(entry) >= 3 and entry[2]) or ticker in STOCK_SECTORS:
                continue

            sector = SECTOR_FUNDS.get(ticker)

            if sector is None and usstock is not None:
                try:
                    profile = usstock.overview(
                        ticker.replace(".", "-")
                    ).get("assetProfile", {})
                    sector = profile.get("sector")
                except Exception:
                    sector = None

            if sector:
                STOCK_SECTORS[ticker] = sector


def detect_regions(ticker_lists):
    """
    Fill INTERNATIONAL_HOLDINGS: funds in INTERNATIONAL_FUNDS, and stocks
    whose Yahoo profile lists a country other than the United States.
    """

    for ticker_list in ticker_lists:
        for entry in ticker_list:
            ticker = entry[0].upper()

            if ticker in INTERNATIONAL_FUNDS:
                INTERNATIONAL_HOLDINGS.add(ticker)
                continue

            if ticker in SECTOR_FUNDS or usstock is None:
                continue

            try:
                country = usstock.overview(
                    ticker.replace(".", "-")
                ).get("assetProfile", {}).get("country")
            except Exception:
                country = None

            if country and country != "United States":
                INTERNATIONAL_HOLDINGS.add(ticker)


def scenario_for_year(year):
    """The active scenario's settings if `year` is stressed, else {}."""

    if (
        year is None
        or not SCENARIO_START_YEAR <= year < SCENARIO_START_YEAR + SCENARIO_LENGTH
    ):
        return {}

    return SCENARIOS[MARKET_SCENARIO]


if AUTO_DETECT_SECTORS:
    detect_sectors([INITIAL_STOCKS_LIST, LATER_STOCKS_LIST])

detect_regions([INITIAL_STOCKS_LIST, LATER_STOCKS_LIST])

holding_sectors = {
    entry[0].upper(): get_stock_sector(entry)
    for ticker_list in (INITIAL_STOCKS_LIST, LATER_STOCKS_LIST)
    for entry in ticker_list
}

if holding_sectors:
    print()
    print("SECTORS")
    print("-" * 70)
    for ticker, sector in sorted(holding_sectors.items()):
        region = "international" if ticker in INTERNATIONAL_HOLDINGS else "US"
        print(f"{ticker:8s} {sector:28s} {region}")
    print("-" * 70)

if MARKET_SCENARIO not in SCENARIOS:
    raise SystemExit(
        f"MARKET_SCENARIO must be one of {sorted(SCENARIOS)}, "
        f"not {MARKET_SCENARIO!r}."
    )

if MARKET_SCENARIO != "normal":
    print()
    print("!" * 70)
    last_year = SCENARIO_START_YEAR + SCENARIO_LENGTH - 1
    years = (
        f"{SCENARIO_START_YEAR}" if SCENARIO_LENGTH == 1
        else f"{SCENARIO_START_YEAR}-{last_year}"
    )
    print(f"STRESS TEST: {MARKET_SCENARIO}, {years}")
    for key, value in SCENARIOS[MARKET_SCENARIO].items():
        print(f"  {key}: {value}")
    if MARKET_SCENARIO == "hype_crash":
        for label, sectors in (
            ("hyped", HYPE_SECTORS),
            ("defensive", DEFENSIVE_SECTORS),
        ):
            hit = sorted(t for t, s in holding_sectors.items() if s in sectors)
            print(f"  {label} holdings ({', '.join(sectors)}): "
                  f"{', '.join(hit) if hit else 'none'}")
        print(f"  S&P 500 takes {HYPE_SECTOR_SP_WEIGHT:.0%} of the hyped "
              f"sector's drop")
    print("!" * 70)


# ============================================================
# CHECK ALLOCATIONS
# ============================================================

check_allocation(
    INITIAL_PERCENT_S_AND_P,
    INITIAL_PERCENT_BONDS,
    INITIAL_PERCENT_ASSETS,
    INITIAL_STOCKS_LIST
)

check_allocation(
    LATER_PERCENT_S_AND_P,
    LATER_PERCENT_BONDS,
    LATER_PERCENT_ASSETS,
    LATER_STOCKS_LIST
)


# ============================================================
# WITHDRAWAL / ALLOCATION POLICY
# ============================================================

def later_equity_baseline():
    """Total S&P + individual-stock weight in the default later mix."""

    return (
        LATER_PERCENT_S_AND_P
        + sum(
            weight
            for _, weight, *rest in LATER_STOCKS_LIST
        )
    )


def expected_later_equity_return():
    """
    Central expected nominal return for the stock/equity sleeve: the
    S&P 500 and the default later-phase individual stocks, blended by
    their share of the sleeve.
    """

    total_equity_baseline = later_equity_baseline()

    if total_equity_baseline <= 0:
        return SP_MEAN

    expected = LATER_PERCENT_S_AND_P * SP_MEAN

    for i, stock_entry in enumerate(LATER_STOCKS_LIST):
        if i < len(later_annual_returns):
            mean, _ = stock_distribution_parameters(
                later_annual_returns[i]
            )
        else:
            mean = STOCK_TARGET_RETURN

        expected += stock_entry[1] * mean

    return expected / total_equity_baseline


def calculate_variable_withdrawal(portfolio_before_withdrawal):
    """Choose the variable withdrawal based on actual funding health.

    The minimum amount is reserved for a portfolio that cannot safely
    fund the variable withdrawal plus the ten scheduled $50k payments
    at the central T-bill return. Otherwise, healthier portfolios get
    a larger variable withdrawal, with tiers based on the balance.
    The returned amount excludes the regular $50k 2033 payment.
    """

    # Danger threshold: enough to cover the STANDARD 2033 withdrawal
    # (the $100k variable draw + the regular $50k) and the remaining
    # $50k payments, assuming the safe T-bill rate. Below this, taking
    # the $100k variable draw could leave the later payments unfunded.
    danger_required_balance = required_starting_balance(
        [WITHDRAWAL_STANDARD_AMOUNT + ANNUAL_WITHDRAWAL]
        + [ANNUAL_WITHDRAWAL] * WITHDRAWAL_REMAINING_PAYMENT_COUNT,
        TBILL_LONG_RUN_RATE
    )

    if portfolio_before_withdrawal < danger_required_balance:
        return WITHDRAWAL_MINIMUM_AMOUNT

    if portfolio_before_withdrawal < WITHDRAWAL_TARGET_VALUE:
        return WITHDRAWAL_STANDARD_AMOUNT

    if portfolio_before_withdrawal < WITHDRAWAL_VERY_HEALTHY_VALUE:
        return WITHDRAWAL_HEALTHY_AMOUNT

    return WITHDRAWAL_VERY_HEALTHY_AMOUNT

def variable_withdrawal_for_balance(balance):
    """
    The 2033 variable withdrawal (excluding the regular $50k) for a
    beginning-of-2033 balance. Above WITHDRAWAL_RETAINED_VALUE,
    everything above it is withdrawn (above
    WITHDRAWAL_RETAINED_FLOOR_VALUE if that excess is under $50k);
    otherwise the tiered calculate_variable_withdrawal applies.
    """

    if balance <= WITHDRAWAL_RETAINED_VALUE:
        return calculate_variable_withdrawal(balance)

    if balance - WITHDRAWAL_RETAINED_VALUE >= ANNUAL_WITHDRAWAL:
        retained_value = WITHDRAWAL_RETAINED_VALUE
    else:
        retained_value = WITHDRAWAL_RETAINED_FLOOR_VALUE

    return balance - retained_value - ANNUAL_WITHDRAWAL


# Percentiles of 2031-2032 returns the 2031 estimate projects: the
# first is the baseline (a bad-but-plausible two years), then the most
# likely outcome and a good outcome.
ESTIMATE_PERCENTILES = (0.10, 0.50, 0.90)

# Simulated two-year runs behind those percentiles, and their own seed
# (the projection never touches the main simulation's random numbers).
ESTIMATE_PATHS = 10000
ESTIMATE_SEED = 2031

_estimate_growth = None


def estimate_growth_factors():
    """
    {percentile: growth factor} of the phase 1 portfolio over 2031-2032
    (beginning of 2033 value / beginning of 2031 value), from
    ESTIMATE_PATHS simulated two-year runs of the same model in normal
    markets: someone planning in 2031 can't know a crash is coming.
    Calculated on first use, then reused by every run.
    """

    global _estimate_growth, RETURN_LOG, MARKET_SCENARIO

    if _estimate_growth is not None:
        return _estimate_growth

    saved = (
        random.getstate(), numpy.random.get_state(),
        RETURN_LOG, MARKET_SCENARIO,
    )
    random.seed(ESTIMATE_SEED)
    numpy.random.seed(ESTIMATE_SEED)
    RETURN_LOG = None
    MARKET_SCENARIO = "normal"

    try:
        growths = []
        for _ in range(ESTIMATE_PATHS):
            tbill_rate = TBILL_LONG_RUN_RATE
            growth = 1.0
            for year in (2031, 2032):
                annual_return, tbill_rate = calculate_return(
                    initial_annual_returns,
                    INITIAL_STOCKS_LIST,
                    INITIAL_PERCENT_S_AND_P,
                    INITIAL_PERCENT_BONDS,
                    INITIAL_PERCENT_ASSETS,
                    tbill_rate,
                    year=year
                )
                growth *= 1 + annual_return
            growths.append(growth)
    finally:
        random_state, numpy_state, RETURN_LOG, MARKET_SCENARIO = saved
        random.setstate(random_state)
        numpy.random.set_state(numpy_state)

    _estimate_growth = {
        percentile: percentile_value(growths, percentile)
        for percentile in ESTIMATE_PERCENTILES
    }
    return _estimate_growth


def estimate_2033_withdrawal(portfolio_at_beginning_2031):
    """
    The beginning-of-2031 estimate, using only what is known then.

    Returns:
        ({percentile: projected 2033 balance},
         {percentile: estimated 2033 variable withdrawal})
    """

    projected = {
        percentile: portfolio_at_beginning_2031 * growth
        for percentile, growth in estimate_growth_factors().items()
    }
    withdrawals = {
        percentile: variable_withdrawal_for_balance(balance)
        for percentile, balance in projected.items()
    }
    return projected, withdrawals


def required_starting_balance(
    withdrawals,
    annual_return
):
    """
    Balance needed today to fund the supplied withdrawals if the
    portfolio compounds at a constant nominal annual return.

    The first withdrawal occurs immediately, matching the simulation.
    The simulation's future withdrawals are level, so the remaining
    payments can be valued as a geometric series.
    """

    if not withdrawals:
        return 0.0

    first_withdrawal = withdrawals[0]

    if len(withdrawals) == 1:
        return first_withdrawal

    future_withdrawal = withdrawals[1]
    future_count = len(withdrawals) - 1

    discount = 1.0 / (1.0 + annual_return)

    if abs(1.0 - discount) < 1e-12:
        future_value = future_withdrawal * future_count
    else:
        future_value = (
            future_withdrawal
            * discount
            * (1.0 - discount ** future_count)
            / (1.0 - discount)
        )

    return first_withdrawal + future_value


def solve_required_return(
    portfolio_value,
    withdrawals
):
    """
    Solve for the constant nominal annual return needed to fund all
    remaining withdrawals, using the same beginning-of-year timing
    as the simulation.
    """

    if portfolio_value <= 0:
        return float("inf")

    if not withdrawals:
        return 0.0

    # For the allocation decision we only need to distinguish rates
    # between the safe T-bill return and the central stock return.
    # Outside that interval the caller will use 0% or 100% stocks.
    low = TBILL_LONG_RUN_RATE
    high = expected_later_equity_return()

    low_balance = required_starting_balance(withdrawals, low)
    high_balance = required_starting_balance(withdrawals, high)

    if portfolio_value >= low_balance:
        return low

    if portfolio_value <= high_balance:
        return high

    for _ in range(45):
        mid = (low + high) / 2.0
        required = required_starting_balance(
            withdrawals,
            mid
        )

        if required > portfolio_value:
            low = mid
        else:
            high = mid

    return (low + high) / 2.0


def determine_later_allocation(
    portfolio_value,
    withdrawals
):
    """
    Determine the 2033-2042 stock/bond allocation from projected
    funding needs.

    The stock sleeve is the S&P 500 plus the individual stocks in
    the default later-phase allocation (LATER_STOCKS_LIST); no other
    stocks are ever added. Its expected return blends all of them.

    - If T-bills alone can fund the remaining withdrawals: 100% bonds.
    - If stocks are not enough on a central-return basis: 100% stocks.
    - Otherwise interpolate the stock weight between those two cases.

    The stock weight is split between the S&P 500 and each later
    stock in proportion to their default later-phase weights.

    Later assets are retained only as a configured baseline; because
    LATER_PERCENT_ASSETS is currently 0%, the current implementation
    reduces to a stock/bond decision.

    Returns:
        (sp_weight, bond_weight, asset_weight, later_stocks), where
        later_stocks is LATER_STOCKS_LIST with rescaled weights.
    """

    total_equity_baseline = later_equity_baseline()

    if total_equity_baseline <= 0:
        # No stock sleeve is configured, so the only feasible allocation
        # is bonds plus any explicitly configured later assets.
        return (
            0.0,
            1.0 - LATER_PERCENT_ASSETS,
            LATER_PERCENT_ASSETS,
            []
        )

    bond_return = TBILL_LONG_RUN_RATE
    equity_return = expected_later_equity_return()

    # Stocks are not expected to beat T-bills, so taking stock risk
    # cannot help fund the withdrawals.
    if equity_return <= bond_return:
        return 0.0, 1.0, 0.0, []

    # Compare the current portfolio with the amount that would be
    # required if the remaining payments were funded entirely from
    # T-bills versus the central stock-return assumption.
    bond_required = required_starting_balance(
        withdrawals,
        bond_return
    )

    equity_required = required_starting_balance(
        withdrawals,
        equity_return
    )

    # The portfolio already generates enough growth with T-bills.
    if portfolio_value >= bond_required:
        stock_weight = 0.0

    # Even the central stock-return assumption is insufficient.
    elif portfolio_value <= equity_required:
        stock_weight = 1.0

    # Otherwise interpolate between the all-bond and all-stock funding
    # cases. A portfolio only slightly short of the all-bond requirement
    # gets a small stock allocation; a much larger shortfall gets a
    # correspondingly stronger stock concentration. Since this run has
    # fallen behind, it aims PHASE_2_DANGER_BUFFER above the all-bond
    # requirement rather than exactly at it.
    else:
        stock_weight = (
            bond_required + PHASE_2_DANGER_BUFFER - portfolio_value
        ) / (
            bond_required - equity_required
        )

        stock_weight = max(0.0, min(1.0, stock_weight))

    # All bonds: no holdings to simulate.
    if stock_weight == 0.0:
        return 0.0, 1.0, 0.0, []

    # Keep the configured internal equity composition: every holding
    # in the stock sleeve is scaled by the same factor.
    scale = stock_weight / total_equity_baseline

    sp_weight = LATER_PERCENT_S_AND_P * scale

    later_stocks = [
        (
            stock_entry[0],
            stock_entry[1] * scale,
            *stock_entry[2:]
        )
        for stock_entry in LATER_STOCKS_LIST
    ]

    asset_weight = 0.0
    bond_weight = 1.0 - stock_weight

    return (
        sp_weight,
        bond_weight,
        asset_weight,
        later_stocks
    )


# ============================================================
# MONTE CARLO SETTINGS
# ============================================================

# Percentile spacing of the printed withdrawal table (the graph shows
# every percentile from 0 to 100).
WITHDRAWAL_PERCENTILE_TABLE_STEP = 5

NUM_SIMULATIONS = 10000

tracked_years = [
    2027, 2028, 2029, 2030,
    2031, 2032, 2033, 2034,
    2035, 2036, 2037, 2038,
    2039, 2040, 2041, 2042
]


# ============================================================
# ONE SIMULATED PATH
# ============================================================

def simulate_path(verbose=False):
    """
    Simulate one 2027-2042 path. The Monte Carlo below runs this
    NUM_SIMULATIONS times; individual_simulation.py runs it once with
    verbose=True to print every year.

    Returns a dict with the year-end values, whether the path
    succeeded, the year it failed (if any), and the 2033 decisions.
    """

    def log(message=""):
        if verbose:
            print(message)

    portfolio_value = 300000
    success = True
    failure_year = None

    # Each Monte Carlo path gets its own evolving T-bill rate.
    tbill_rate = TBILL_INITIAL_RATE

    simulation_values = {
        year: 0.0
        for year in tracked_years
    }

    # Fraction of the portfolio in stocks (S&P 500 + individual stocks
    # and funds) each year; None once the path has run out of money.
    initial_stock_weight = INITIAL_PERCENT_S_AND_P + sum(
        entry[1] for entry in INITIAL_STOCKS_LIST
    )

    stock_weights = {
        year: initial_stock_weight if year < 2033 else None
        for year in tracked_years
    }

    # Value at the start of each year's returns (after that year's
    # withdrawal), for the quarterly versions of this sim.
    start_values = {}

    log(f"Beginning of 2027: ${portfolio_value:,.2f}")

    # --------------------------------------------------------
    # 2027
    # --------------------------------------------------------

    start_values[2027] = portfolio_value

    annual_return, tbill_rate = calculate_return(
        initial_annual_returns,
        INITIAL_STOCKS_LIST,
        INITIAL_PERCENT_S_AND_P,
        INITIAL_PERCENT_BONDS,
        INITIAL_PERCENT_ASSETS,
        tbill_rate,
        show_breakdown=verbose,
        year=2027
    )

    portfolio_value *= (1 + annual_return)

    portfolio_value += INITIAL_CONTRIBUTION

    simulation_values[2027] = portfolio_value

    log(
        f"End of 2027:  return {annual_return:+.2%}, "
        f"+${INITIAL_CONTRIBUTION:,.0f} contribution -> "
        f"${portfolio_value:,.2f}"
    )

    # --------------------------------------------------------
    # 2028-2030
    # --------------------------------------------------------

    current_year = 2028

    for _ in range(3):

        start_values[current_year] = portfolio_value

        annual_return, tbill_rate = calculate_return(
            initial_annual_returns,
            INITIAL_STOCKS_LIST,
            INITIAL_PERCENT_S_AND_P,
            INITIAL_PERCENT_BONDS,
            INITIAL_PERCENT_ASSETS,
            tbill_rate,
            year=current_year
        )

        portfolio_value *= (1 + annual_return)

        simulation_values[current_year] = portfolio_value

        log(
            f"End of {current_year}:  return {annual_return:+.2%} -> "
            f"${portfolio_value:,.2f}"
        )

        current_year += 1

    # --------------------------------------------------------
    # Beginning of 2031: estimate the 2033 variable withdrawal
    # --------------------------------------------------------

    # Uses only what is known at the beginning of 2031.
    projected_2033, withdrawal_estimate = estimate_2033_withdrawal(
        portfolio_value
    )

    def by_percentile(values):
        return " / ".join(f"${values[p]:,.0f}" for p in ESTIMATE_PERCENTILES)

    percentile_labels = " / ".join(
        f"{p:.0%}" for p in ESTIMATE_PERCENTILES
    )
    log()
    log(f"Beginning of 2031 estimate ({percentile_labels} percentile returns):")
    log(f"  projected 2033 value:    {by_percentile(projected_2033)}")
    log(f"  2033 variable withdrawal: {by_percentile(withdrawal_estimate)}")
    log()

    # --------------------------------------------------------
    # 2031-2032
    # --------------------------------------------------------

    current_year = 2031

    for _ in range(2):

        start_values[current_year] = portfolio_value

        annual_return, tbill_rate = calculate_return(
            initial_annual_returns,
            INITIAL_STOCKS_LIST,
            INITIAL_PERCENT_S_AND_P,
            INITIAL_PERCENT_BONDS,
            INITIAL_PERCENT_ASSETS,
            tbill_rate,
            year=current_year
        )

        portfolio_value *= (1 + annual_return)

        simulation_values[current_year] = portfolio_value

        log(
            f"End of {current_year}:  return {annual_return:+.2%} -> "
            f"${portfolio_value:,.2f}"
        )

        current_year += 1

    # --------------------------------------------------------
    # Beginning of 2033: calculate variable withdrawal
    # --------------------------------------------------------

    # Above the retained value: withdraw the excess, which leaves
    # enough for bonds alone to fund the remaining payments. The
    # regular 2033 $50k payment comes out of that excess, so the
    # variable portion is whatever is left over. Otherwise use the
    # tiered policy. Not limited by the 2031 estimate.
    all_bonds_after_2033 = portfolio_value > WITHDRAWAL_RETAINED_VALUE
    portfolio_2033 = portfolio_value

    actual_variable_withdrawal = variable_withdrawal_for_balance(
        portfolio_value
    )
    retained_value = (
        portfolio_value - actual_variable_withdrawal - ANNUAL_WITHDRAWAL
    )

    log()
    log(f"Beginning of 2033: ${portfolio_value:,.2f}")
    if all_bonds_after_2033:
        log(
            f"  Above ${WITHDRAWAL_RETAINED_VALUE:,.0f}: keeping "
            f"${retained_value:,.0f} invested for 2033-2042"
        )
    log(
        f"  Variable withdrawal ${actual_variable_withdrawal:,.2f} "
        f"+ regular ${ANNUAL_WITHDRAWAL:,.0f} = "
        f"${actual_variable_withdrawal + ANNUAL_WITHDRAWAL:,.2f}"
    )
    log()

    # --------------------------------------------------------
    # 2033-2042
    # --------------------------------------------------------

    current_year = 2033

    for j in range(10):

        # Current-year withdrawal happens at the beginning of the year.
        # 2033 takes the variable withdrawal plus the regular $50k.
        if current_year == 2033:
            current_withdrawal = (
                actual_variable_withdrawal + ANNUAL_WITHDRAWAL
            )
        else:
            current_withdrawal = ANNUAL_WITHDRAWAL

        if portfolio_value <= current_withdrawal:

            log(
                f"Beginning of {current_year}: ${portfolio_value:,.2f} "
                f"can't cover the ${current_withdrawal:,.0f} withdrawal"
            )

            portfolio_value = 0
            success = False
            failure_year = current_year

            for year in tracked_years:
                if year >= current_year:
                    simulation_values[year] = 0.0

            break

        # Determine how much return is needed from this point forward.
        remaining_withdrawals = [
            current_withdrawal
        ] + [
            ANNUAL_WITHDRAWAL
            for _ in range(9 - j)
        ]

        if DYNAMIC_PHASE_2_ALLOCATION:
            # Re-checked every year, so a run that falls behind (for
            # example, T-bill rates stay low) can move into stocks in
            # time.
            (
                later_sp,
                later_bonds,
                later_assets,
                later_stocks
            ) = determine_later_allocation(
                portfolio_value,
                remaining_withdrawals
            )
        else:
            later_sp = LATER_PERCENT_S_AND_P
            later_bonds = LATER_PERCENT_BONDS
            later_assets = LATER_PERCENT_ASSETS
            later_stocks = LATER_STOCKS_LIST

        portfolio_value -= current_withdrawal

        start_values[current_year] = portfolio_value

        annual_return, tbill_rate = calculate_return(
            later_annual_returns,
            later_stocks,
            later_sp,
            later_bonds,
            later_assets,
            tbill_rate,
            year=current_year
        )

        individual_weight = sum(entry[1] for entry in later_stocks)
        stock_weights[current_year] = later_sp + individual_weight

        log(
            f"{current_year}: withdraw ${current_withdrawal:,.0f} -> "
            f"${portfolio_value:,.2f}; allocation S&P {later_sp:.0%} / "
            f"stocks {individual_weight:.0%} / bonds {later_bonds:.0%} / "
            f"other {later_assets:.0%}; return {annual_return:+.2%}"
        )

        portfolio_value *= (1 + annual_return)

        if portfolio_value <= 0:

            log(f"End of {current_year}: portfolio depleted")

            portfolio_value = 0
            success = False
            failure_year = current_year

            for year in tracked_years:
                if year >= current_year:
                    simulation_values[year] = 0.0

            break

        simulation_values[current_year] = portfolio_value

        log(f"End of {current_year}:  ${portfolio_value:,.2f}")

        current_year += 1

    return {
        "values": simulation_values,
        "stock_weights": stock_weights,
        "start_values": start_values,
        "final_value": simulation_values[2042],
        "success": success,
        "failure_year": failure_year,
        "variable_withdrawal": actual_variable_withdrawal,
        "all_bonds_after_2033": all_bonds_after_2033,
        "portfolio_2033": portfolio_2033,
        "projected_2033": projected_2033,
        "withdrawal_estimate": withdrawal_estimate,
    }


# ============================================================
# RUN MONTE CARLO
# ============================================================

def main():

    global RETURN_LOG

    num_worked = 0
    num_times = 0

    failure_count_by_year = defaultdict(int)

    year_value_totals = {
        year: 0.0
        for year in tracked_years
    }

    # Every path's value and stock weight for each year, for the graphs.
    values_by_year = {
        year: []
        for year in tracked_years
    }

    stock_weights_by_year = {
        year: []
        for year in tracked_years
    }

    final_values = []
    successful_final_values = []
    variable_withdrawal_values = []
    withdrawal_estimates = []
    projected_2033_values = []
    went_all_bonds = []
    portfolio_2033_values = []

    # Total $ gained from each source each year, summed over all runs.
    source_totals = {
        year: {source: 0.0 for source in RETURN_SOURCES}
        for year in tracked_years
    }

    for simulation in range(NUM_SIMULATIONS):

        # Record each year's per-holding returns to split them by source.
        RETURN_LOG = []
        path = simulate_path()

        for year, split in return_sources(path, RETURN_LOG).items():
            for source, amount in split.items():
                source_totals[year][source] += amount

        if path["failure_year"] is not None:
            failure_count_by_year[path["failure_year"]] += 1

        variable_withdrawal_values.append(path["variable_withdrawal"])
        withdrawal_estimates.append(path["withdrawal_estimate"])
        projected_2033_values.append(path["projected_2033"])
        went_all_bonds.append(path["all_bonds_after_2033"])
        portfolio_2033_values.append(path["portfolio_2033"])

        for year in tracked_years:
            year_value_totals[year] += path["values"][year]
            values_by_year[year].append(path["values"][year])

            if path["stock_weights"][year] is not None:
                stock_weights_by_year[year].append(path["stock_weights"][year])

        final_values.append(path["final_value"])

        if path["success"]:
            successful_final_values.append(path["final_value"])
            num_worked += 1

        num_times += 1

        # Progress
        if num_times % 100 == 0 or num_times == NUM_SIMULATIONS:
            print(
                f"\rSimulation {num_times:,}/{NUM_SIMULATIONS:,} | "
                f"success rate so far: {num_worked / num_times:.2%}",
                end="",
                flush=True
            )

    RETURN_LOG = None


    # ============================================================
    # FINAL RESULTS
    # ============================================================

    print()
    print()

    print("=" * 70)
    print("FINAL MONTE CARLO RESULTS")
    print("=" * 70)
    print(
        f"Average 2033 variable withdrawal: "
        f"${statistics.mean(variable_withdrawal_values):,.0f}"
    )
    print(
        f"Median 2033 variable withdrawal:  "
        f"${statistics.median(variable_withdrawal_values):,.0f}"
    )

    success_rate = (
        num_worked
        / num_times
        * 100
    )

    print(
        f"Simulations:       {num_times:,}"
    )

    print(
        f"Successful:        {num_worked:,}"
    )

    print(
        f"Failed:            "
        f"{num_times - num_worked:,}"
    )

    print(
        f"Success Rate:      "
        f"{success_rate:.2f}%"
    )


    # ============================================================
    # 2042 STATISTICS
    # ============================================================

    print()
    print("=" * 70)
    print("2042 PORTFOLIO STATISTICS")
    print("=" * 70)

    average_final = statistics.mean(
        final_values
    )

    median_final = statistics.median(
        final_values
    )

    sorted_values = sorted(
        final_values
    )

    p10 = sorted_values[
        int(len(sorted_values) * 0.10)
    ]

    p25 = sorted_values[
        int(len(sorted_values) * 0.25)
    ]

    p75 = sorted_values[
        int(len(sorted_values) * 0.75)
    ]

    p90 = sorted_values[
        int(len(sorted_values) * 0.90)
    ]

    maximum_final = max(
        final_values
    )

    if successful_final_values:

        average_successful = statistics.mean(
            successful_final_values
        )

    else:

        average_successful = 0


    print(
        f"Average (all):        "
        f"${average_final:,.2f}"
    )

    print(
        f"Average (successful): "
        f"${average_successful:,.2f}"
    )

    print(
        f"Median:               "
        f"${median_final:,.2f}"
    )

    print(
        f"10th percentile:      "
        f"${p10:,.2f}"
    )

    print(
        f"25th percentile:      "
        f"${p25:,.2f}"
    )

    print(
        f"75th percentile:      "
        f"${p75:,.2f}"
    )

    print(
        f"90th percentile:      "
        f"${p90:,.2f}"
    )

    print(
        f"Maximum:              "
        f"${maximum_final:,.2f}"
    )


    # ============================================================
    # FAILURE YEARS
    # ============================================================

    print_failures_by_year(failure_count_by_year, num_times)


    # ============================================================
    # AVERAGE PORTFOLIO VALUE BY YEAR
    # ============================================================

    print()
    print("=" * 70)
    print("AVERAGE PORTFOLIO VALUE BY YEAR")
    print("=" * 70)

    for year in tracked_years:

        average_value = (
            year_value_totals[year]
            / num_times
        )

        print(
            f"{year}: "
            f"${average_value:,.2f}"
        )

    print("=" * 70)


    # ============================================================
    # WHERE THE 2042 OUTCOMES COME FROM
    # ============================================================
    # Paths above WITHDRAWAL_RETAINED_VALUE in 2033 pay out the excess and
    # start in T-bills, moving into stocks only if they fall behind, so
    # they end up near the same 2042 value. Paths at or below it are
    # already short, so they hold stocks from the start, which is where
    # the big 2042 outcomes come from.

    bond_finals = [
        f for f, b in zip(final_values, went_all_bonds) if b
    ]
    stock_finals = [
        f for f, b in zip(final_values, went_all_bonds) if not b
    ]

    sorted_2033 = sorted(portfolio_2033_values)

    print()
    print("=" * 70)
    print("2033 SPLIT")
    print("=" * 70)
    print(
        f"2033 balance (before withdrawal) 10th/50th/90th pct: "
        f"${sorted_2033[len(sorted_2033) // 10]:,.0f} / "
        f"${statistics.median(sorted_2033):,.0f} / "
        f"${sorted_2033[9 * len(sorted_2033) // 10]:,.0f}"
    )

    for label, group in (
        (f"Above ${WITHDRAWAL_RETAINED_VALUE:,.0f}"
         + (" -> starts in T-bills" if DYNAMIC_PHASE_2_ALLOCATION else ""),
         bond_finals),
        (f"At/below ${WITHDRAWAL_RETAINED_VALUE:,.0f}"
         + (" -> starts in stock/bond mix" if DYNAMIC_PHASE_2_ALLOCATION else ""),
         stock_finals),
    ):
        if not group:
            print(f"{label}: 0 paths")
            continue
        failures = sum(1 for f in group if f <= 0)
        print(
            f"{label}: {len(group) / len(final_values):.1%} of paths, "
            f"avg 2042 ${statistics.mean(group):,.0f}, "
            f"median ${statistics.median(group):,.0f}, "
            f"failures {failures:,}"
        )

    print("=" * 70)

    print_withdrawal_percentiles(variable_withdrawal_values)

    print_withdrawal_spread(
        variable_withdrawal_values,
        withdrawal_estimates,
        projected_2033_values
    )

    sources_by_year = {
        year: {
            source: amount / num_times
            for source, amount in source_totals[year].items()
        }
        for year in tracked_years
    }

    print_return_sources(sources_by_year)

    plot_results(
        values_by_year,
        stock_weights_by_year,
        variable_withdrawal_values,
        sources_by_year,
        final_values
    )


# ============================================================
# 2033 WITHDRAWAL PERCENTILES
# ============================================================

def print_failures_by_year(failure_count_by_year, runs):
    """
    Table of the % of all runs that ran out of money in each year
    (every year from the first withdrawal on, including years with
    none), and the running total failed by the end of that year.
    """

    print()
    print("=" * 70)
    print("FAILURES BY YEAR (% of all runs)")
    print("=" * 70)

    if not failure_count_by_year:
        print("No failures.")
        return

    first_year = min(min(failure_count_by_year), 2033)
    print(f"{'year':6s}{'failures':>10s}{'% of runs':>12s}{'total so far':>15s}")

    total = 0
    for year in tracked_years:
        if year < first_year:
            continue
        count = failure_count_by_year.get(year, 0)
        total += count
        print(
            f"{year:<6d}{count:>10,}{count / runs:>12.2%}{total / runs:>15.2%}"
        )


def print_withdrawal_spread(withdrawals, estimates, projected_2033):
    """
    Print how spread out the middle 50% of 2033 variable withdrawals is,
    and how the estimate each run made at the beginning of 2031 compares
    (see estimate_2033_withdrawal).

    withdrawals:     each run's 2033 variable withdrawal
    estimates:       each run's {percentile: estimated withdrawal}
    projected_2033:  each run's {percentile: projected 2033 balance}
    """

    def dollars(amount):
        sign = "-" if round(amount) < 0 else ""
        return f"{sign}${abs(amount):,.0f}"

    # --------------------------------------------------------
    # Middle 50% of runs (25th to 75th percentile)
    # --------------------------------------------------------

    p25 = percentile_value(withdrawals, 0.25)
    p75 = percentile_value(withdrawals, 0.75)
    middle = [w for w in withdrawals if p25 <= w <= p75]
    middle_mean = statistics.mean(middle)
    middle_variance = statistics.pvariance(middle) if len(middle) > 1 else 0.0

    print()
    print("=" * 70)
    print("2033 VARIABLE WITHDRAWAL: MIDDLE 50% OF RUNS (25th-75th pct)")
    print("=" * 70)
    print(f"25th percentile:        {dollars(p25)}")
    print(f"75th percentile:        {dollars(p75)}")
    print(f"Gap (75th - 25th):      {dollars(p75 - p25)}")
    print(f"Mean of those runs:     {dollars(middle_mean)}")
    print(
        f"Standard deviation:     {dollars(math.sqrt(middle_variance))} "
        f"(variance {middle_variance:,.0f} $^2)"
    )
    print(
        f"Mean distance from mean: "
        f"{dollars(statistics.mean(abs(w - middle_mean) for w in middle))}"
    )

    # --------------------------------------------------------
    # The 2031 estimate
    # --------------------------------------------------------

    runs = len(withdrawals)
    low_p, mid_p, high_p = ESTIMATE_PERCENTILES

    def column(values, percentile):
        return dollars(statistics.mean(v[percentile] for v in values))

    print()
    print("=" * 70)
    print("2033 VARIABLE WITHDRAWAL ESTIMATED IN 2031")
    print("=" * 70)
    print("Each run projects its 2033 balance from its 2031 value, as if")
    print("2031-2032 returns land at these percentiles (averages over runs):")
    print(
        f"{'':26s}{f'{low_p:.0%} (baseline)':>15s}"
        f"{f'{mid_p:.0%} (likely)':>15s}{f'{high_p:.0%}':>12s}"
    )
    print(
        f"{'Projected 2033 balance':26s}"
        f"{column(projected_2033, low_p):>15s}"
        f"{column(projected_2033, mid_p):>15s}"
        f"{column(projected_2033, high_p):>12s}"
    )
    print(
        f"{'Estimated withdrawal':26s}"
        f"{column(estimates, low_p):>15s}"
        f"{column(estimates, mid_p):>15s}"
        f"{column(estimates, high_p):>12s}"
    )

    below = sum(w < e[low_p] for w, e in zip(withdrawals, estimates))
    above = sum(w > e[high_p] for w, e in zip(withdrawals, estimates))
    within = runs - below - above
    gaps = [w - e[mid_p] for w, e in zip(withdrawals, estimates)]
    bias = statistics.mean(gaps)

    print(f"Accuracy of the {mid_p:.0%} (likely) estimate:")
    print(
        f"  average error:  {dollars(statistics.mean(abs(g) for g in gaps))} "
        f"(how far the actual withdrawal was from the estimate, either way)"
    )
    print(
        f"  average bias:   {dollars(bias)} (actual minus estimate: "
        f"{'too low' if bias > 0 else 'too high'} by this much on average)"
    )

    # Specificity: how narrow each run's own 10%-90% estimate is,
    # compared with the 10th-90th percentile spread of all runs.
    widths = [e[high_p] - e[low_p] for e in estimates]
    overall = (
        percentile_value(withdrawals, high_p)
        - percentile_value(withdrawals, low_p)
    )
    print(f"Specificity of the {low_p:.0%}-{high_p:.0%} estimate:")
    print(
        f"  average width of a run's estimate:   "
        f"{dollars(statistics.mean(widths))}"
    )
    print(
        f"  {low_p:.0%}-{high_p:.0%} spread across all runs:     "
        f"{dollars(overall)}"
        + (
            f" (each run's estimate is "
            f"{1 - statistics.mean(widths) / overall:.0%} narrower)"
            if overall > 0 else ""
        )
    )
    print(
        f"  actual withdrawal inside the run's estimate: {within / runs:.1%} "
        f"(aim: {high_p - low_p:.0%})"
    )
    print(f"    below the {low_p:.0%} baseline: {below / runs:6.1%}")
    print(f"    above the {high_p:.0%} estimate: {above / runs:6.1%} (not capped)")
    print("=" * 70)


def print_withdrawal_percentiles(withdrawals):
    """
    Print the 2033 variable withdrawal at each percentile of all runs
    (including runs that fail later). Excludes the regular $50k.
    """

    print()
    print("=" * 70)
    print("2033 VARIABLE WITHDRAWAL BY PERCENTILE")
    print("=" * 70)

    for percentile in range(0, 101, WITHDRAWAL_PERCENTILE_TABLE_STEP):
        value = percentile_value(withdrawals, percentile / 100)
        print(f"{percentile:3d}th percentile: ${value:,.0f}")

    print("=" * 70)


def plot_withdrawal_percentiles(axis, withdrawals):
    """Line graph of the 2033 variable withdrawal, percentiles 0-100."""

    from matplotlib.ticker import FuncFormatter

    percentiles = list(range(101))

    axis.plot(
        percentiles,
        [percentile_value(withdrawals, p / 100) for p in percentiles],
        color="#2a78d6",
        linewidth=2
    )

    axis.set_xlabel("Percentile of runs")
    axis.set_ylabel("Variable withdrawal")
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k")
    )
    axis.set_xlim(0, 100)
    axis.set_xticks(range(0, 101, 10))
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", color="#e5e4df", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


# ============================================================
# WHERE THE RETURNS COME FROM
# ============================================================
# Each holding's simulated return is split into income and price
# change: dividends (its dividend yield; the S&P 500's is
# SP_DIVIDEND_YIELD), bond interest (the T-bill rate or note yield),
# and price changes (everything else, including bond price moves).
# This only reports where gains came from; the returns themselves are
# simulated exactly as before.

RETURN_SOURCES = {
    "dividends": "Dividends",
    "interest": "Bond interest",
    "price": "Price changes",
}


def return_sources(path, return_log):
    """
    {year: {"dividends": $, "interest": $, "price": $}} gained in each
    year of one path, from the RETURN_LOG it recorded. The three add up
    to that year's investment gain (before contributions and
    withdrawals). Years the path never reached are left out.
    """

    sources = {}

    for entry in return_log:
        start_value = path["start_values"][entry["year"]]
        split = {source: 0.0 for source in RETURN_SOURCES}

        for holding in entry["holdings"]:
            invested = start_value * holding["weight"]

            if holding["income_type"]:
                split[holding["income_type"]] += invested * holding["income"]

            split["price"] += invested * (holding["return"] - holding["income"])

        sources[entry["year"]] = split

    return sources


def print_return_sources(sources_by_year):
    """Table of the average $ gained from each source each year."""

    print()
    print("=" * 70)
    print("WHERE THE RETURNS CAME FROM (average per run, failed runs = $0)")
    print("=" * 70)
    print(
        f"{'year':6s}"
        + "".join(f"{label:>16s}" for label in RETURN_SOURCES.values())
        + f"{'total':>14s}"
    )

    def money(amount, width):
        amount = round(amount)
        sign = "-" if amount < 0 else ""
        return f"{sign + '$' + format(abs(amount), ','):>{width}s}"

    totals = {source: 0.0 for source in RETURN_SOURCES}

    for year, split in sources_by_year.items():
        print(
            f"{year:<6d}"
            + "".join(money(split[source], 16) for source in RETURN_SOURCES)
            + money(sum(split.values()), 14)
        )
        for source in RETURN_SOURCES:
            totals[source] += split[source]

    print("-" * 70)
    print(
        f"{'total':6s}"
        + "".join(money(totals[source], 16) for source in RETURN_SOURCES)
        + money(sum(totals.values()), 14)
    )

    gain = sum(totals.values())
    if gain > 0:
        print(
            "Share of total gain: "
            + ", ".join(
                f"{label} {totals[source] / gain:.0%}"
                for source, label in RETURN_SOURCES.items()
            )
        )

    print("=" * 70)


def plot_return_sources(axis, sources_by_year):
    """Line graph of the average $ gained from each source by year."""

    from matplotlib.ticker import FuncFormatter

    years = list(sources_by_year)
    colors = {
        "dividends": "#2a78d6",
        "interest": "#eb6834",
        "price": "#1baf7a",
    }

    for source, label in RETURN_SOURCES.items():
        axis.plot(
            years,
            [sources_by_year[year][source] for year in years],
            color=colors[source],
            linewidth=2,
            marker="o",
            markersize=4,
            label=label
        )

    axis.axhline(0, color="#52514e", linewidth=0.8)
    axis.set_xlabel("Year")
    axis.set_ylabel("Average gain")
    axis.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{'-' if value < 0 else ''}${abs(value) / 1000:,.0f}k"
    ))
    axis.set_xticks(years)
    axis.tick_params(axis="x", rotation=45)
    axis.legend(frameon=False)
    axis.grid(axis="y", color="#e5e4df", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


# ============================================================
# DISTRIBUTIONS
# ============================================================

def short_dollars(amount):
    """$950k, $1.2M: compact axis and label text."""
    if abs(amount) >= 1e6:
        return f"${amount / 1e6:,.1f}M"
    return f"${amount / 1000:,.0f}k"


def plot_histogram(axis, values, xlabel):
    """
    Bar graph of how often each value happened: the percent of runs
    in each HISTOGRAM_BIN_WIDTH-wide range.
    """

    from matplotlib.ticker import FuncFormatter

    # Too spread out for the normal bar width: show up to the clip
    # percentile and put the rest in one "above" bar.
    shown_max = max(values)
    if (shown_max - min(values)) / HISTOGRAM_BIN_WIDTH > HISTOGRAM_MAX_BINS:
        shown_max = percentile_value(values, HISTOGRAM_CLIP_PERCENTILE)

    # Widen the bars (to a multiple of the setting) only if the normal
    # width would still need too many of them.
    spread = shown_max - min(values)
    width = HISTOGRAM_BIN_WIDTH * max(
        1, math.ceil(spread / HISTOGRAM_BIN_WIDTH / HISTOGRAM_MAX_BINS)
    )

    low = math.floor(min(values) / width) * width
    high = (math.floor(shown_max / width) + 1) * width
    edges = numpy.arange(low, high + width / 2, width)

    shown = [value for value in values if value < high]
    counts, _ = numpy.histogram(shown, edges)
    percents = 100 * counts / len(values)

    axis.bar(
        edges[:-1], percents, width=width, align="edge",
        color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.6
    )

    above = 100 * (len(values) - len(shown)) / len(values)
    if above:
        axis.bar(
            high, above, width=width, align="edge",
            color="#86b6ef", edgecolor="#fcfcfb", linewidth=0.6
        )
        axis.annotate(
            f"{above:.1f}% of runs\nabove {short_dollars(high)}",
            (high + width / 2, above), xytext=(0, 4),
            textcoords="offset points", ha="right", va="bottom",
            fontsize=GRAPH_TEXT_SIZES["legend.fontsize"], color="#52514e"
        )
        high += width

    axis.set_xlabel(xlabel)
    axis.set_ylabel("% of runs")
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: short_dollars(value))
    )
    axis.set_xlim(low, high)
    axis.grid(axis="y", color="#e5e4df", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def plot_final_value_distribution(final_values):
    """
    Graph of how often each final portfolio value happened across all
    runs. Failed runs count as $0.
    """

    _, axis = new_graph(
        "Distribution of Final Portfolio Values",
        f"Distribution of final ({tracked_years[-1]}) values of our "
        f"{portfolio_title()}"
    )
    plot_histogram(
        axis,
        final_values,
        "Portfolio value (failed runs = $0)"
    )


# ============================================================
# GRAPHS
# ============================================================

# Bar width of the withdrawal and final-value distribution graphs. If
# the values spread so far that this would take more than
# HISTOGRAM_MAX_BINS bars (e.g. a 100% TSLA portfolio), the bars widen
# to a multiple of it.
HISTOGRAM_BIN_WIDTH = 5000
HISTOGRAM_MAX_BINS = 200

# When the values are too spread out for HISTOGRAM_BIN_WIDTH bars, the
# graph only spans up to this percentile and one extra bar collects the
# rare runs above it (otherwise a few huge runs squash everything else
# against the left edge).
HISTOGRAM_CLIP_PERCENTILE = 0.99

# Text sizes for the graph window (matplotlib's defaults crowd a
# four-graph window on a laptop screen).
# Large enough to read when a graph is shrunk into a document.
GRAPH_TEXT_SIZES = {
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
}

# Size of each graph window / image, in inches, and the caption's line
# length in characters before it wraps.
GRAPH_SIZE = (11, 7)
GRAPH_CAPTION_WIDTH = 80

# Font for all graph text (at the sizes above).
GRAPH_FONT = "Times New Roman"

# Figure number of the first graph ("Figure 2: ..."); the rest follow.
FIRST_FIGURE_NUMBER = 2


def portfolio_title():
    """
    The portfolio's name in the graph captions: PORTFOLIO_NAME, or one
    made from this file's name ("v5 portfolio").
    """

    if PORTFOLIO_NAME:
        return PORTFOLIO_NAME

    import os

    stem = os.path.splitext(os.path.basename(__file__))[0]
    words = [
        word for word in stem.replace("monte_carlo_sim", "").split("_")
        if word
    ]
    if not words:
        return "base portfolio"
    if words[0] == "portfolio":
        words = words[1:] + ["portfolio"]
    return " ".join(words)


def scenario_phrase():
    """"a normal market scenario", or e.g. "a banking collapse scenario (2031)"."""

    if MARKET_SCENARIO == "normal":
        return "a normal market scenario"

    name = MARKET_SCENARIO.replace("_", " ")
    if name.startswith("us "):
        name = "US " + name[3:]
    article = "an" if name[0] in "aeiou" else "a"

    last_year = SCENARIO_START_YEAR + SCENARIO_LENGTH - 1
    years = (
        f"{SCENARIO_START_YEAR}" if SCENARIO_LENGTH == 1
        else f"{SCENARIO_START_YEAR}-{last_year}"
    )
    # Non-breaking space: a wrapped caption never leaves "(2031)" alone.
    return f"{article} {name} scenario\u00a0({years})"


# Figure number of the last graph drawn (see start_figures / new_graph).
_figure_number = 0


def start_figures():
    """Number the next graphs from FIRST_FIGURE_NUMBER again."""
    global _figure_number
    _figure_number = FIRST_FIGURE_NUMBER - 1


def new_graph(name, caption):
    """
    A new window (figure) for one graph: `name` as the title at the top
    (also the window's name, and the scenario runner's file name), and
    "Figure N: <caption> in <scenario>" underneath. Graphs are numbered
    in the order they're drawn since start_figures().

    Returns:
        (figure, axis)
    """

    global _figure_number

    import textwrap
    import matplotlib.pyplot as plt

    plt.rcParams.update(GRAPH_TEXT_SIZES)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [GRAPH_FONT, "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })
    _figure_number += 1

    # Constrained layout re-fits the spacing whenever the window is
    # resized, so labels don't overlap on smaller screens.
    figure, axis = plt.subplots(
        figsize=GRAPH_SIZE, layout="constrained", num=name
    )

    axis.set_title(name)

    # Constrained layout leaves room for this below the x-axis label.
    caption = f"Figure {_figure_number}: {caption} in {scenario_phrase()}"
    figure.supxlabel(
        textwrap.fill(caption, GRAPH_CAPTION_WIDTH),
        x=0.01, ha="left", fontsize=GRAPH_TEXT_SIZES["font.size"]
    )
    return figure, axis


def plot_results(
    values_by_year,
    stock_weights_by_year,
    variable_withdrawals,
    sources_by_year,
    final_values
):
    """
    Five graphs, each in its own window: the 10th/50th/90th percentile
    portfolio value by year, the average percent of the portfolio in
    stocks by year (S&P 500 plus individual stocks and funds; the rest
    is bonds), the 2033 variable withdrawal by percentile, the average
    $ gained from dividends, bond interest and price changes by year,
    and how often each final value happened (see
    plot_final_value_distribution). Failed paths count as $0 in the
    value graphs and are left out of the stock percentage.
    """

    # Only needed here, so the optimizer can import this file without it.
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    years = list(tracked_years)

    percentile_lines = [
        (0.90, "90th percentile", "#104281"),
        (0.50, "Median", "#2a78d6"),
        (0.10, "10th percentile", "#86b6ef"),
    ]

    # --------------------------------------------------------
    # Portfolio value percentiles
    # --------------------------------------------------------

    start_figures()

    _, value_axis = new_graph(
        "Portfolio Value by Year",
        f"Percentile values of our {portfolio_title()} by year"
    )

    for percentile, label, color in percentile_lines:
        line = [
            percentile_value(values_by_year[year], percentile)
            for year in years
        ]

        # The 2042 value goes in the legend: as labels at the line ends
        # they overlap when the lines finish close together.
        value_axis.plot(
            years, line, color=color, linewidth=2,
            marker="o", markersize=4,
            label=f"{label} (${line[-1] / 1000:,.0f}k in {years[-1]})"
        )

    value_axis.set_ylabel("Portfolio value")
    value_axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k")
    )
    value_axis.set_ylim(bottom=0)
    value_axis.legend(frameon=False)

    # --------------------------------------------------------
    # Percent in stocks
    # --------------------------------------------------------

    _, stock_axis = new_graph(
        "Percent of Portfolio in Stocks",
        f"Average % of our {portfolio_title()} in stocks by year"
    )

    stock_line = [
        100 * statistics.mean(stock_weights_by_year[year])
        if stock_weights_by_year[year] else float("nan")
        for year in years
    ]

    stock_axis.plot(
        years, stock_line, color="#2a78d6", linewidth=2,
        marker="o", markersize=4
    )

    stock_axis.set_ylabel("% in stocks")
    stock_axis.set_ylim(0, 100)

    for axis in (value_axis, stock_axis):
        axis.set_xlabel("Year")
        axis.set_xticks(years)
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", color="#e5e4df", linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)

    _, axis = new_graph(
        "Variable Withdrawals by Percentile",
        f"2033 variable withdrawal by percentile of runs for our "
        f"{portfolio_title()}"
    )
    plot_withdrawal_percentiles(axis, variable_withdrawals)

    _, axis = new_graph(
        "Sources of Returns",
        f"Average yearly gains from dividends, bond interest and price "
        f"changes for our {portfolio_title()}"
    )
    plot_return_sources(axis, sources_by_year)

    plot_final_value_distribution(final_values)

    plt.show()


if __name__ == "__main__":
    main()
