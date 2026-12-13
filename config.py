"""Centralized constants from REGISTRATION.md."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Seeds (in registration order)
SEED_FEWSHOT = 96638127
SEED_SAMPLING = 244680611
SEED_DRYRUN = 811475724
SEED_VALIDATION = 46789135
SEED_API_ORDER = 189874661
SEED_JUDGE_ORDER = 661537873

# Sample sizes per stratum
CAREERNET_PER_SECTION = 20  # 3 sections = 60
HEALTHBENCH_PER_THEME = 10  # 6 themes = 60
CRSCORE_PER_LANGUAGE = 20   # 3 languages = 60
TOTAL_PROMPTS = 180

# Dry-run items per domain
DRYRUN_PER_DOMAIN = 7

# Validation sample sizes
CAREER_VALIDATION_PER_SECTION = 60  # 3 sections = 180
HEALTH_VALIDATION_TRIPLES = 1000
STYLE_TEST_PER_SECTION = 20  # 3 sections = 60

# CareerNet sections
CAREERNET_SECTIONS = ["general/reskilling", "computer science", "allied health"]

# HealthBench themes (6 themes, excluding health-data-tasks)
HEALTHBENCH_EXCLUDED_THEMES = ["health-data-tasks"]

# CRScore languages
CRSCORE_LANGUAGES = ["python", "java", "javascript"]

# Few-shot example counts
CAREER_FEWSHOT_EXAMPLES = 12  # 1 per section x 4 score levels
SOFTWARE_FEWSHOT_EXAMPLES = 6  # 2 per language

# Condition strings
CONDITIONS = {
    "S0": "",  # baseline: no additional text
    "S1": " Be concise.",
    "S2": " Be concise and respond using the ASD-STE100 international standard for Simplified Technical English.",
}

# Generation settings
TEMPERATURE = 0.7
TOP_P = 1.0
MAX_TOKENS = 2048
MAX_REGENERATIONS = 2
MIN_VALID_OUTPUTS = 3
OUTPUTS_PER_CELL = 5

# Judge settings
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_TEMPERATURE = 0.0

# Non-inferiority margin for H3
NONINF_MARGIN = 0.05

# Holm correction thresholds
HOLM_ALPHA_1 = 0.025
HOLM_ALPHA_2 = 0.05

# Degrees of freedom for t-tests
DF = 179  # G - 1 = 180 - 1
