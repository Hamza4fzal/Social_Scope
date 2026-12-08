"""SocialScope settings, all in one place.

Nothing in this file does any work. It only answers questions such as
"where are the files?" and "which columns are used for what?", so the rest
of the code can stay short.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Files and folders
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"  # original CSVs (never modified)
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned copies written by the app
MODELS_DIR = ROOT / "models" / "saved_models"  # saved .joblib models

FILE_A_PATTERN = "social_media_user_*.csv"  # Dataset A: user behaviour
FILE_B_NAME = "sentimentdataset.csv"  # Dataset B: sentiment posts

RANDOM_STATE = 42  # same seed everywhere, so results are reproducible
SILHOUETTE_SAMPLE = 5_000  # the silhouette score is slow, so we score a sample

# ---------------------------------------------------------------------------
# Dataset A: one row per user. Columns are grouped by HOW they may be used.
# ---------------------------------------------------------------------------
ID = "user_id"
DATE = "account_created_date"

# How someone uses social media. These 12 columns drive clustering,
# "similar users" and the radar chart.
CLUSTER_FEATURES = [
    "daily_screen_time_minutes",
    "weekly_sessions",
    "avg_session_duration_minutes",
    "video_consumption_daily_minutes",
    "posts_per_week",
    "likes_per_day",
    "comments_per_day",
    "shares_per_week",
    "followers_count",
    "following_count",
    "num_platforms_used",
    "daily_notifications",
]

# Short names for charts where space is tight (radar chart, rule labels).
SHORT_NAMES = {
    "daily_screen_time_minutes": "screen time", "weekly_sessions": "sessions/week",
    "avg_session_duration_minutes": "session length", "video_consumption_daily_minutes": "video time",
    "posts_per_week": "posts/week", "likes_per_day": "likes/day", "comments_per_day": "comments/day",
    "shares_per_week": "shares/week", "followers_count": "followers", "following_count": "following",
    "num_platforms_used": "platforms", "daily_notifications": "notifications",
    "engagement_score": "engagement",
}

# Other behaviour columns (used as model inputs).
EXTRA_NUMERIC = ["engagement_rate_pct", "monthly_social_spending_usd", "account_age_years"]
CATEGORICAL = [
    "primary_platform",
    "preferred_content_type",
    "primary_device",
    "usage_purpose",
    "ad_click_frequency",
    "reports_fake_news_frequency",
    "has_purchased_via_social",
    "follows_influencers",
    "uses_privacy_settings",
    "is_verified_account",
    "is_content_creator",
    "uses_ai_features",
    "checks_phone_first_morning",
    "uses_screen_time_limits",
]
DEMOGRAPHICS = [
    "age",
    "age_group",
    "gender",
    "country",
    "occupation",
    "education_level",
    "income_bracket",
    "relationship_status",
]
OUTCOMES = ["platform_satisfaction", "productivity_impact"]

# Sensitive = health and wellbeing answers. Ethics rule: never predicted,
# never a model input, never clustered. Shown only as raw values.
SENSITIVE = [
    "self_reported_mental_health_effect",
    "addiction_level_1_to_10",
    "sleep_hours_per_night",
    "experienced_cyberbullying",
]

# Every column Dataset A must have (an uploaded file is checked against this).
REQUIRED_A = (
    [ID, DATE] + CLUSTER_FEATURES + EXTRA_NUMERIC + CATEGORICAL
    + DEMOGRAPHICS + OUTCOMES + SENSITIVE
)

# New columns we create during cleaning, and what each is built from.
ENGINEERED = {
    "engagement_score": ["likes_per_day", "comments_per_day", "shares_per_week"],
    "follower_following_ratio": ["followers_count", "following_count"],
    "activity_intensity": ["weekly_sessions", "avg_session_duration_minutes"],
}

# Columns offered as filters on the Audience page.
FILTERS = {
    "Platform": "primary_platform",
    "Country": "country",
    "Gender": "gender",
    "Age group": "age_group",
}

SATISFACTION_3 = {  # five answers -> three classes for prediction
    "Very Dissatisfied": "Dissatisfied",
    "Dissatisfied": "Dissatisfied",
    "Neutral": "Neutral",
    "Satisfied": "Satisfied",
    "Very Satisfied": "Satisfied",
}

# Default columns for association-rule mining.
RULES_NUMERIC = ["daily_screen_time_minutes", "likes_per_day", "weekly_sessions",
                 "video_consumption_daily_minutes", "engagement_score"]
RULES_CATEGORICAL = ["primary_platform", "preferred_content_type", "usage_purpose",
                     "age_group", "primary_device"]

# ---------------------------------------------------------------------------
# Dataset B: one row per post
# ---------------------------------------------------------------------------
REQUIRED_B = ["Text", "Sentiment", "Timestamp", "User", "Platform", "Hashtags",
              "Retweets", "Likes", "Country"]

# ~190 emotion labels grouped into 4 classes. Edit these lists to regroup.
# Any label not listed falls into "Other" and is shown in the app.
_POSITIVE = """
positive joy excitement contentment gratitude serenity happy awe hopeful hope
pride elation euphoria enthusiasm determination playful inspiration happiness
empowerment inspired admiration calmness compassion tenderness fulfillment
reverence proud grateful compassionate thrill enchantment love amusement
anticipation kind empathetic free-spirited confident satisfaction
accomplishment harmony creativity wonder adventure enjoyment affection
adoration zest whimsy radiance rejuvenation coziness resilience exploration
captivation tranquility overjoyed motivation joyfulreunion blessed appreciation
confidence wonderment optimism playfuljoy mindfulness dreamchaser elegance
festivejoy freedom dazzle artisticburst culinaryodyssey spark marvel positivity
kindness friendship success amazement romance grandeur energy celebration charm
ecstasy colorful connection touched triumph heartwarming solace breakthrough
vibrancy mesmerizing relief imagination intrigue adrenaline immersion
hypnotic mischievous sympathy
"""
_NEGATIVE = """
despair grief loneliness sad embarrassed frustration regret hate bad disgust
bitterness frustrated betrayal negative boredom overwhelmed desolation bitter
shame jealousy resentment fearful jealous devastated envious dismissive
heartbreak anger fear sadness disappointed anxiety intimidation helplessness
envy apprehensive isolation disappointment sorrow loss suffering emotionalstorm
lostlove exhaustion darkness desperation ruins heartache melancholy numbness
confusion obstacle pressure miscalculation
"""
_NEUTRAL = "neutral indifference acceptance reflection contemplation pensive curiosity solitude calm"
_OTHER = """
nostalgia ambivalence surprise arousal yearning bittersweet emotion engagement
iconic journey melodic innerjourney suspense challenge
"""
_MULTI_WORD = {
    "joy in baking": "Positive", "culinary adventure": "Positive",
    "winter magic": "Positive", "thrilling journey": "Positive",
    "nature's beauty": "Positive", "celestial wonder": "Positive",
    "creative inspiration": "Positive", "runway creativity": "Positive",
    "ocean's freedom": "Positive", "renewed effort": "Positive",
    "envisioning history": "Other", "whispers of the past": "Other",
}
SENTIMENT_GROUPS = {
    word: group
    for group, words in [("Positive", _POSITIVE), ("Negative", _NEGATIVE),
                         ("Neutral", _NEUTRAL), ("Other", _OTHER)]
    for word in words.split()
} | _MULTI_WORD
GROUP_ORDER = ["Positive", "Negative", "Neutral", "Other"]

# ---------------------------------------------------------------------------
# Honesty notes (shown in the app and in every report)
# ---------------------------------------------------------------------------
NO_MERGE_NOTE = (
    "Dataset A (user profiles) and Dataset B (posts) describe different people "
    "with no shared ID, so they are always analysed separately and never merged."
)
TIMESTAMP_NOTE = (
    "These timestamps are from Dataset B's posts. They do not describe when "
    "Dataset A's users are online (Dataset A has no activity timestamps)."
)
PROVENANCE_NOTE = (
    "Both datasets come from Kaggle. Confirm their source and licence there; "
    "results may not represent real-world users."
)
LIMITATIONS = [
    "Dataset A is a one-row-per-user snapshot, not an activity log, so it cannot "
    "show trends over time.",
    "Dataset A looks synthetic: distributions are very even and correlations weak.",
    NO_MERGE_NOTE,
    "Dataset B is small (~730 posts) and most users post once, so it supports "
    "post-level analysis only.",
    "Mental-health and addiction answers are self-reported and sensitive; they "
    "are never predicted or used to label anyone.",
    "Correlations and association rules show co-occurrence, not causation.",
]
