"""Explore international football match results.

Run with: python untitled0.py [path/to/results.csv]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REQUIRED_COLUMNS = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
}


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load match data, normalize fields, and remove unusable records."""
    df = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required columns: {names}")

    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")
    print("Missing values before cleaning:")
    print(df.isna().sum().to_string())
    duplicate_count = int(df.duplicated().sum())
    print(f"Duplicate rows: {duplicate_count:,}")

    df = df.drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for column in ("home_score", "away_score"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    text_columns = ["home_team", "away_team", "tournament"]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df["tournament"] = df["tournament"].fillna("Unknown")
    essential_columns = [
        "date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
    ]
    df = df.dropna(subset=essential_columns)
    df = df.loc[(df["home_score"] >= 0) & (df["away_score"] >= 0)].copy()

    if df.empty:
        raise ValueError("No valid match rows remain after cleaning.")

    df["total_goals"] = df["home_score"] + df["away_score"]
    df["year"] = df["date"].dt.year
    print(f"Rows after cleaning: {len(df):,}")
    print(f"Rows removed: {duplicate_count + (len(pd.read_csv(csv_path)) - duplicate_count - len(df)):,}")
    return df


def calculate_summaries(df: pd.DataFrame):
    """Calculate goal totals and match summaries by team, tournament, and year."""
    team_goals = pd.concat(
        [
            df.groupby("home_team")["home_score"].sum(),
            df.groupby("away_team")["away_score"].sum(),
        ]
    ).groupby(level=0).sum().sort_values(ascending=False)

    tournament_summary = (
        df.groupby("tournament")["total_goals"]
        .agg(Total_Matches="count", Total_Goals="sum", Average_Goals="mean")
        .sort_values("Average_Goals", ascending=False)
    )
    yearly_summary = df.groupby("year")["total_goals"].agg(
        Total_Matches="count", Total_Goals="sum", Average_Goals="mean"
    )
    return team_goals, tournament_summary, yearly_summary


def print_summaries(df, team_goals, tournament_summary, yearly_summary) -> None:
    """Print the main tables and descriptive observations."""
    goals = df["total_goals"]
    print("\nMatch data preview:")
    print(df.head().to_string(index=False))
    print("\nGoals per match:")
    print(
        f"Mean: {goals.mean():.2f} | Median: {goals.median():.2f} | "
        f"Population standard deviation: {goals.std(ddof=0):.2f}"
    )
    print("\nTop 5 teams by total goals:")
    print(team_goals.head(5).to_string())
    print("\nTop 10 tournaments by average goals (match counts included):")
    print(tournament_summary.head(10).round(2).to_string())
    print("\nYearly summary (latest 20 years in the data):")
    print(yearly_summary.tail(20).round(2).to_string())

    if "neutral" in df.columns:
        venue_summary = df.pivot_table(
            values="total_goals",
            index="tournament",
            columns="neutral",
            aggfunc="mean",
        )
        print("\nAverage goals by tournament and neutral-venue status:")
        print(venue_summary.head(15).round(2).to_string())

    best_team = team_goals.idxmax()
    best_tournament = tournament_summary["Average_Goals"].idxmax()
    best_year = yearly_summary["Average_Goals"].idxmax()
    print("\nObservations (interpret tournament/year averages with match counts in mind):")
    print(f"1. {best_team} scored the most goals overall: {team_goals.iloc[0]:.0f}.")
    print(
        f"2. {best_tournament} had the highest tournament average: "
        f"{tournament_summary.loc[best_tournament, 'Average_Goals']:.2f} goals per match."
    )
    print(
        f"3. {best_year} had the highest yearly average: "
        f"{yearly_summary.loc[best_year, 'Average_Goals']:.2f} goals per match."
    )


def plot_summaries(team_goals: pd.Series, yearly_summary: pd.DataFrame) -> None:
    """Display charts for the top scoring teams and yearly scoring average."""
    top_teams = team_goals.head(10).sort_values()
    ax = top_teams.plot(kind="barh", figsize=(10, 6), color="seagreen")
    ax.set(title="Top 10 Goal-Scoring Teams", xlabel="Total goals", ylabel="Team")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    ax = yearly_summary["Average_Goals"].plot(
        figsize=(12, 5), marker="o", linewidth=1.5
    )
    ax.set(
        title="Average Goals per Match by Year",
        xlabel="Year",
        ylabel="Average goals per match",
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path("results.csv"),
        help="path to the match-results CSV (default: results.csv)",
    )
    args = parser.parse_args()

    df = load_and_clean_data(args.csv_path)
    team_goals, tournament_summary, yearly_summary = calculate_summaries(df)
    print_summaries(df, team_goals, tournament_summary, yearly_summary)
    plot_summaries(team_goals, yearly_summary)


if __name__ == "__main__":
    main()
