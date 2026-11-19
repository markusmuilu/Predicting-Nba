"""
Data collection module for NBA training and prediction datasets.

Responsibilities:
- Load team metadata from S3 (teams.json)
- Fetch raw game logs from the PBPStats API
- Build per-team CSVs and combined multi-season training datasets
- Upload outputs to S3 for downstream cleaning and modeling
"""

import io
import sys
import time
import json
from datetime import datetime, timezone

import pandas as pd
import requests

from predict_nba.utils.exception import CustomException
from predict_nba.utils.logger import logger
from predict_nba.utils.s3_client import S3Client
from predict_nba.utils.season import current_season

CACHE_TTL_SECONDS = 6 * 3600  # 6 hours
MIN_CURRENT_GAMES = 10   # the cleaner's rolling window

class ConfigCollection:
    """Loads team metadata from S3 (teams.json)."""

    TEAMS_KEY = "teams/teams.json"

    def __init__(self):
        try:
            self.s3 = S3Client()
            logger.info("Loading team list from S3...")

            teams = json.loads(self.s3.download(self.TEAMS_KEY).decode("utf-8"))
            if not teams:
                CustomException("Team list in S3 is empty or missing.", sys)
                self.teams = []
                return

            teams_json = teams.get("teams", [])
            self.teams = teams_json
            logger.info(f"Loaded {len(self.teams)} teams from S3")

        except Exception as e:
            CustomException(f"Failed to initialize ConfigCollection: {e}", sys)
            self.teams = []


class DataCollector:
    """
    Fetches team logs from PBPStats and writes the raw data to S3.
    Used for both multi-season training datasets and current-season predictions.
    """

    BASE_URL = "https://api.pbpstats.com"

    def __init__(self):
        try:
            self.config = ConfigCollection()
            self.teams = self.config.teams
            self.s3 = S3Client()
        except Exception as e:
            CustomException(f"Failed to initialize DataCollector: {e}", sys)
            self.s3 = None

    def collect_training_data(self, seasons=["2024-25"], upload=True):
        """
        Download logs for every team for the selected seasons.
        Produces a unified training CSV and uploads it to:
            training/training_data.csv
        """
        if self.s3 is None or not self.teams:
            CustomException("DataCollector not initialized correctly.", sys)
            return None

        all_data = pd.DataFrame()

        try:
            for season in seasons:
                logger.info(f"Processing season: {season}")

                for team in self.teams:
                    team_name = team["name"]
                    team_id = team["id"]

                    try:
                        logger.info(f"Fetching logs for {team_name} ({team_id})")
                        attempts = 5
                        for attempt in range(attempts):
                            try:
                                logger.info(f"Attempt {attempt + 1} to fetch data...")
                                headers = {
                                    "User-Agent": (
                                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                                        "Chrome/121.0 Safari/537.36"
                                    )
                                }

                                resp = requests.get(
                                    f"{self.BASE_URL}/get-game-logs/nba",
                                    headers=headers,
                                    params={
                                        "Season": season,
                                        "SeasonType": "Regular Season",
                                        "EntityType": "Team",
                                        "EntityId": team_id,
                                    },
                                    timeout=20,
                                )
                                resp.raise_for_status()
                                break
                            except Exception as e:
                                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                                time.sleep(attempt * 20 + 20)
                                continue

                        logs = resp.json().get("multi_row_table_data", [])
                        if not logs:
                            logger.warning(f"No logs found for {team_name} in {season}")
                            continue

                        df = pd.DataFrame(logs)
                        if "Date" not in df.columns:
                            logger.warning(f"Missing Date column for {team_name}, skipping")
                            continue

                        df = df.sort_values("Date")
                        df["GamesPlayed"] = range(1, len(df) + 1)
                        df["team"] = team_name
                        df["season"] = season

                        all_data = pd.concat([all_data, df], ignore_index=True)

                    except Exception as e:
                        CustomException(f"Failed to fetch logs for {team_name}: {e}", sys)
                        continue

            logger.info(f"Final training dataset contains {len(all_data)} rows")

            if upload and not all_data.empty:
                buffer = io.StringIO()
                all_data.to_csv(buffer, index=False)
                data = buffer.getvalue().encode("utf-8")
                self.s3.upload("training/training_data.csv", data, "text/csv")

            return all_data

        except Exception as e:
            CustomException(f"collect_training_data failed: {e}", sys)
            return None

    def get_current_season(self, team_abbrev, season=None, upload=True, force=False):
        """
        Fetch logs for a single team for the current season.
        Uploads results to:
            predict/<TEAM>.csv
        force skips the 6-hour cache (the cached file may predate the team's latest game).
        """
        try:
            season = season or current_season()      # was hardcoded to "2025-26", which would serve last season's data in 2026-27
            team = next(
                (t for t in self.teams if t["name"].lower() == team_abbrev.lower()),
                None,
            )

            if not team:
                CustomException(f"Team '{team_abbrev}' not found in teams.json.", sys)
                return None

            team_id = team["id"]
            team_name = team["name"]
            key = f"predict/{team_name}.csv"

            # 6-hour cache: skip PBPStats if the file was uploaded recently
            if upload and not force:
                try:
                    head = self.s3.s3.head_object(Bucket=self.s3.bucket, Key=key)
                    age = (datetime.now(timezone.utc) - head["LastModified"]).total_seconds()
                    if age < CACHE_TTL_SECONDS:
                        logger.info(
                            f"Cache hit for {team_name} ({int(age / 3600)}h old) — skipping PBPStats fetch"
                        )
                        return None
                except Exception:
                    pass  # key doesn't exist yet; proceed with fetch

            logger.info(f"Fetching {season} logs for {team_name} ({team_id})")
            attempts = 5

            for attempt in range(attempts):
                try:
                    logger.info(f"Attempt {attempt + 1} to fetch data...")
                    headers = {
                        "User-Agent": (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/121.0 Safari/537.36"
                        )
                    }

                    resp = requests.get(
                        f"{self.BASE_URL}/get-game-logs/nba",
                        headers=headers,
                        params={
                            "Season": season,
                            "SeasonType": "Regular Season",
                            "EntityType": "Team",
                            "EntityId": team_id,
                        },
                        timeout=20,
                    )
                    resp.raise_for_status()
                    break

                except Exception as e:
                    logger.warning(f"Attempt {attempt + 1} failed: {e}")
                    time.sleep(attempt * 20 + 20)
                    continue

            # pbpstats answers a season it has not processed yet with one empty record ({}), as for 2026-27 in October.
            logs = [r for r in resp.json().get("multi_row_table_data", []) if r.get("Date")]
            df = pd.DataFrame(logs)
            if len(df):
                df["season"] = season

            # Early in a season the 10-game averages would rest on one or two games (or none: NaN features), so
            # until a team has 10 games the window reaches back into last season. Season wins and losses are still
            # counted per season by the cleaner.
            if len(df) < MIN_CURRENT_GAMES:
                start = int(season[:4]) - 1
                previous = f"{start}-{str(start + 1)[2:]}"
                try:
                    prev = requests.get(
                        f"{self.BASE_URL}/get-game-logs/nba",
                        headers=headers,
                        params={"Season": previous, "SeasonType": "Regular Season", "EntityType": "Team", "EntityId": team_id},
                        timeout=20,
                    )
                    prev.raise_for_status()
                    prev_df = pd.DataFrame(prev.json().get("multi_row_table_data", []))
                    if len(prev_df):
                        prev_df["season"] = previous
                        df = pd.concat([prev_df.sort_values("Date").tail(MIN_CURRENT_GAMES), df], ignore_index=True)
                except Exception as e:
                    logger.warning(f"{previous} logs for {team_name} unavailable: {e}")

            if not len(df):
                CustomException(f"No logs found for {team_name} in {season}", sys)
                return None

            df = df.sort_values("Date")
            df["team"] = team_name

            if upload:
                buffer = io.StringIO()
                df.to_csv(buffer, index=False)
                self.s3.upload(key, buffer.getvalue().encode("utf-8"))
                logger.info(f"Uploaded {team_name}.csv to S3 as {key}")

            return df

        except Exception as e:
            CustomException(f"get_current_season failed: {e}", sys)
            return None
