"""Column names, thresholds and indicator metadata shared by every module."""

LIKERT = [f"l{i:02d}" for i in range(1, 11)]
ASSETS = [f"a{i:02d}" for i in range(1, 13)]
TRIGGER = "no_child_u5"  # 1 = "no children under 5", the answer that skips the child module
CHILD = [f"c{i:02d}" for i in range(1, 6)]
OTHER = [f"o{i:02d}" for i in range(1, 13)]
ITEMS = LIKERT + ASSETS + [TRIGGER] + CHILD + OTHER  # the 40 questionnaire items

BASE_COLUMNS = ["interview_id", "interviewer_id", "region", "start", "end", "ages", "income"]
GPS_COLUMNS = ["lat", "lon"]
COLUMNS = BASE_COLUMNS + GPS_COLUMNS + ITEMS

SHORT_MINUTES = 15.0
GPS_RADIUS_M = 50.0
SIMILARITY_THRESHOLD_NUM = 9  # similarity >= 9/10
SIMILARITY_THRESHOLD_DEN = 10
MIN_COMPARED_ITEMS = 20
OFF_HOURS_BEFORE = 7
OFF_HOURS_FROM = 20
WHIPPLE_LOW, WHIPPLE_HIGH = 23, 62
INCOME_ROUND_BASE = 1000

INDICATORS = [
    "median_duration",
    "short_share",
    "straightlining",
    "whipple",
    "income_round",
    "skip_share",
    "asset_variance",
    "max_similarity",
    "gps_concentration",
    "off_hours",
]

# The side of each indicator that points towards fabrication.
SUSPICIOUS_DIRECTION = {
    "median_duration": "low",
    "short_share": "high",
    "straightlining": "high",
    "whipple": "high",
    "income_round": "high",
    "skip_share": "high",
    "asset_variance": "low",
    "max_similarity": "high",
    "gps_concentration": "high",
    "off_hours": "high",
}

MAD_SCALE = 1.4826
