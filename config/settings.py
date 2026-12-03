"""
CSCE 631 — LLM Public Goods Project
Experiment and Model Generation Configuration

Credentials, gateway URL, and model identifier are stored in .env.
"""

# Game configuration
NUM_AGENTS = 10
ENDOWMENT = 20
NUM_TRIALS = 50

# Prompt configuration - objective or neutral
PROMPT_VARIANT = "neutral"
# Part A: Voluntary Contributions Mechanism
MPCR_VALUES = [0.3, 0.5, 0.75]

# Part B: Provision-Point Mechanisms
FUNDING_THRESHOLD_RATIO = 0.6
FUNDING_THRESHOLD = int(
    FUNDING_THRESHOLD_RATIO * NUM_AGENTS * ENDOWMENT
)

PROVISION_BENEFIT_MULTIPLIER = 0.5

# Mechanism identifiers
MECHANISM_RETAINED = "retained"
MECHANISM_REFUND = "refund"
MECHANISM_REFUND_REBATE = "refund_rebate"

MECHANISMS = [
    MECHANISM_RETAINED,
    MECHANISM_REFUND,
    MECHANISM_REFUND_REBATE,
]

# Current Sonnet generation configuration
LLM_TEMPERATURE = 1
LLM_MAX_TOKENS = 16384
LLM_TIMEOUT_SECONDS = 180.0
LLM_MAX_RETRIES = 0

# Connection-check configuration
API_TEST_MPCR = 0.5

# Local analysis configuration
RANDOM_SEED = 42
NASH_TOLERANCE = 1e-9