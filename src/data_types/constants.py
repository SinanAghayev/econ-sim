day = 0  # Current day

COUNTRY_COUNT = 4  # Number of countries
SERVICE_COUNT = 500  # Number of services
PEOPLE_COUNT = 500  # Number of people
AI_SERVICE_COUNT = 5  # Number of services owned by the AI seller (Person_0)

CEIL_PRICE = 500  # Maximum starting price of a service
MIN_PRICE = 1
MAX_PRICE = 100000  # Maximum price of a service
MAX_PRICE_CHANGE = 0.10  # AI can move its price by at most +-10% per day
MAX_PROSPERITY = 20  # Maximum prosperity of a country
MAX_SUPPLY = 1000  # Maximum supply of a service
MAX_SUPPLY_CHANGE = 10  # AI can produce or discard at most this many units per day

# --- Production ---------------------------------------------------------------
# Producing one unit costs a fixed share of the service's base price. That money is
# paid out as wages in the producer's country, so it is never destroyed.
MIN_COST_RATIO = 0.4
MAX_COST_RATIO = 0.8
MIN_MARKUP = 1.25  # Rule-based sellers never price below cost * MIN_MARKUP
HOLDING_COST_RATIO = 0.01  # Storing one unsold unit for a day costs 1% of its unit cost
SPOILAGE_RATE = 0.05  # Services are perishable: 5% of unsold stock expires every day
RESTOCK_SALES_MULTIPLIER = 1.5  # Rule-based sellers stock 1.5 days of average sales...
RESTOCK_DEMAND_SHARE = 0.05  # ...plus a small share of the people who say they want it...
RESTOCK_BUFFER = 2  # ...plus a couple of units (more after selling out)
INVESTMENT_COST_SHARE = 0.5  # Growing daily capacity by 10% costs half a day of full production

# --- Prices -------------------------------------------------------------------
PRICE_ADJUST_PROBABILITY = 0.3  # Prices are sticky: a seller reprices on ~30% of days
PRICE_ADJUST_SPEED = 0.05  # Max relative price move per repricing for rule-based sellers
TARGET_SELL_THROUGH = 0.4  # Rule-based sellers raise prices when they sell more than this share of stock

# --- Households ---------------------------------------------------------------
DAILY_SPEND_SHARE = 0.2  # A person spends at most this share of balance (times 1 - save urge) per day

# --- Government ---------------------------------------------------------------
IMPORT_TAX_MIN = 0.0  # Each country taxes each foreign service at a random rate in [MIN, MAX]
IMPORT_TAX_MAX = 0.3
SALES_TAX_RATE = 0.10  # Share of every sale paid to the seller's government
GOVERNMENT_SPEND_SHARE = 0.05  # Share of the treasury a government spends per day
GOVERNMENT_TRANSFER_SHARE = 0.5  # Part of that spending paid out equally to residents (benefits)
# Daily tax on the part of a balance above WEALTH_TAX_THRESHOLD x the country's average.
WEALTH_TAX_RATE = 0.0
WEALTH_TAX_THRESHOLD = 3.0
# Daily growth of a currency's money supply, paid to that country's treasury.
# The original model used 0.10 (10% per day), which caused runaway money growth.
MONEY_PRINTING_RATE = 0.0

# --- Shocks (see src/utils/shocks.py) ----------------------------------------
SHOCK = None  # None, "supply" or "confidence"
SHOCK_DAY = 50  # First day of the shock
SHOCK_LENGTH = 30  # How many days it lasts
SHOCK_COUNTRY = 0  # Supply shock: country whose production gets more expensive
SHOCK_STRENGTH = 2.0  # Supply: cost multiplier. Confidence: added to everyone's save urge (use e.g. 0.3)
SAVE_URGE_SHOCK = 0.0  # Set by the confidence shock while it lasts

MAX_DAY = 100  # Number of days in one episode
INTERVAL = 1  # Number of days between each update


MAX_GRAPH_DATA_POINTS = 50  # This is the maximum number of data points that can be displayed on the graph at once
