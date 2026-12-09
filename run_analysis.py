from pathlib import Path

import matplotlib
matplotlib.use("Agg")  #lets the graphs save even if no plot window is open
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


#settings for the project folder, data folder, and results folder, 
#easily changed if I move the project somewhere else
DATASET_NAME = "2020-2025"

PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER / "data" / DATASET_NAME
RESULTS_FOLDER = PROJECT_FOLDER / "results" / DATASET_NAME

csv_files = sorted(DATA_FOLDER.glob("atp_matches_*.csv"))

YEARS = []

for file in csv_files:
    year = int(file.stem.split("_")[-1])
    YEARS.append(year)

YEARS.sort()

TEST_YEAR = YEARS[-1]
TRAIN_YEARS = YEARS[:-1]

RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

SURFACES = ["Hard", "Clay", "Grass"]
SEED = 439

#I only need a few columns from the CSVs, 
#so I can drop the rest to save memory.
COLUMNS_TO_KEEP = [
    "tourney_id", "tourney_date", "surface", "winner_name", "loser_name",
    "winner_rank", "loser_rank", "score",
]


def read_one_year(year):
    #Read the CSV for one year and check that it has the columns I need
    file_path = DATA_FOLDER / f"atp_matches_{year}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"I couldn't find {file_path}")

    matches = pd.read_csv(file_path)
    missing_columns = set(COLUMNS_TO_KEEP) - set(matches.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in {year}: {sorted(missing_columns)}")

    matches = matches[COLUMNS_TO_KEEP].copy()
    #Use the CSV's season, because some January tournaments begin in December.
    matches["season"] = year
    return matches


def clean_one_year(matches, year):
    #clean data for one year, returning the cleaned DataFrame and a summary of how many records were kept
    original_count = len(matches)

    #only keep matches on the three surfaces I want to compare
    matches = matches[matches["surface"].isin(SURFACES)].copy()
    surface_count = len(matches)

    #some rankings are empty or are not saved as numbers
    matches["winner_rank"] = pd.to_numeric(matches["winner_rank"], errors="coerce")
    matches["loser_rank"] = pd.to_numeric(matches["loser_rank"], errors="coerce")
    matches = matches.dropna(subset=["winner_rank", "loser_rank"])

    #rank 1 is the best, so I only want positive ranks
    matches = matches[
        (matches["winner_rank"] > 0)
        & (matches["loser_rank"] > 0)
        & (matches["winner_rank"] != matches["loser_rank"])
    ].copy()
    ranking_count = len(matches)

    #walkovers aren't really a match played, so I don't want to count it as one
    score_text = matches["score"].fillna("").astype(str).str.upper()
    walkovers = score_text.str.contains(r"\bW/O\b|WALKOVER", regex=True)
    matches = matches[~walkovers].copy()
    walkover_count = len(matches)

    #remove identical match entries in case a record was repeated
    matches = matches.drop_duplicates(
        subset=[
            "season", "tourney_id", "tourney_date", "winner_name",
            "loser_name", "score",
        ]
    ).copy()

    cleaning_info = {
        "year": year,
        "original_records": original_count,
        "after_surface_filter": surface_count,
        "after_ranking_filter": ranking_count,
        "after_walkover_filter": walkover_count,
        "final_records": len(matches),
    }
    return matches, cleaning_info


def load_and_clean_data():
    #load all the CSVs, clean them, and combine them into one DataFrame.
    cleaned_years = []
    cleaning_reports = []

    for year in YEARS:
        raw_matches = read_one_year(year)
        clean_matches, year_report = clean_one_year(raw_matches, year)
        cleaned_years.append(clean_matches)
        cleaning_reports.append(year_report)
        print(f"{year}: {len(raw_matches)} records -> {len(clean_matches)} kept")

    all_matches = pd.concat(cleaned_years, ignore_index=True)

    #creates coloumns for whether the higher-ranked player won and the absolute difference in ranking
    all_matches["higher_ranked_won"] = (
        all_matches["winner_rank"] < all_matches["loser_rank"]
    ).astype(int)
    all_matches["absolute_rank_gap"] = (
        all_matches["winner_rank"] - all_matches["loser_rank"]
    ).abs()

    pd.DataFrame(cleaning_reports).to_csv(
        RESULTS_FOLDER / "cleaning_summary.csv", index=False
    )
    all_matches.to_csv(RESULTS_FOLDER / "clean_matches.csv", index=False)
    return all_matches


def save_graph(file_name):
    #saves current graph to the results folder with a tight layout and a specified DPI
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / file_name, dpi=160)
    plt.close()


def make_surface_summary(matches):
    #counts the number of matches and the win percentage for higher-ranked players on each surface
    summary = matches.groupby("surface").agg(
        matches=("surface", "size"),
        higher_ranked_wins=("higher_ranked_won", "sum"),
        win_rate=("higher_ranked_won", "mean"),
    )
    summary = summary.reindex(SURFACES)
    summary.to_csv(RESULTS_FOLDER / "surface_summary.csv")
    return summary


def graph_surface_win_rates(summary):
    #compare the win percentage across hard, clay, and grass
    plt.figure(figsize=(7, 4))
    bars = plt.bar(summary.index, summary["win_rate"] * 100)

    for bar, win_rate in zip(bars, summary["win_rate"]):
        x_position = bar.get_x() + bar.get_width() / 2
        y_position = bar.get_height() + 1
        plt.text(x_position, y_position, f"{win_rate * 100:.1f}%", ha="center")

    plt.title(f"{DATASET_NAME}: Higher-ranked player win rate by surface")
    plt.ylabel("Win percentage")
    plt.ylim(0, 85)
    save_graph("01_surface_win_rate.png")


def graph_match_counts(summary):
    #check whether the three surfaces have similar sample sizes
    plt.figure(figsize=(7, 4))
    plt.bar(summary.index, summary["matches"])
    plt.title(f"{DATASET_NAME}: Number of matches by surface")
    plt.ylabel("Number of matches")
    save_graph("02_matches_by_surface.png")


def graph_ranking_gaps(matches):
    #look at how the win percentage changes as the difference in ATP rankings increases
    gap_edges = [0, 10, 25, 50, 100, 200, float("inf")]
    gap_labels = ["1–10", "11–25", "26–50", "51–100", "101–200", "201+"]

    working_data = matches.copy()
    working_data["gap_group"] = pd.cut(
        working_data["absolute_rank_gap"],
        bins=gap_edges,
        labels=gap_labels,
        include_lowest=True,
    )

    gap_summary = working_data.groupby(
        ["surface", "gap_group"], observed=True
    )["higher_ranked_won"].agg(["mean", "size"]).reset_index()
    gap_summary.to_csv(RESULTS_FOLDER / "ranking_gap_summary.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    for surface in SURFACES:
        one_surface = gap_summary[gap_summary["surface"] == surface]
        one_surface = one_surface.set_index("gap_group").reindex(gap_labels)
        plt.plot(gap_labels, one_surface["mean"] * 100, marker="o", label=surface)

    plt.title(f"{DATASET_NAME}: Higher-ranked win rate by ranking gap")
    plt.xlabel("Difference between ATP rankings")
    plt.ylabel("Higher-ranked player win percentage")
    plt.legend()
    plt.grid(alpha=0.2)
    save_graph("03_rank_gap_win_rate.png")


def graph_win_rate_by_year(matches):
    #checks whether the higher-ranked player win percentage is changing over time, and whether it differs by surface
    yearly = matches.groupby(["season", "surface"])["higher_ranked_won"].agg(
        ["mean", "size"]
    ).reset_index()
    yearly.to_csv(RESULTS_FOLDER / "year_surface_summary.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    for surface in SURFACES:
        one_surface = yearly[yearly["surface"] == surface]
        plt.plot(one_surface["season"], one_surface["mean"] * 100,
                 marker="o", label=surface)
    plt.xticks(sorted(matches["season"].unique()))
    plt.xlabel("Season")
    plt.ylabel("Higher-ranked win percentage")
    plt.title("Higher-ranked player win rate over time")
    plt.legend()
    plt.grid(alpha=0.2)
    save_graph("05_win_rate_by_year.png")


def explore_data(matches):
    #makes the graphs and summary tables for the exploratory data analysis section of my report
    surface_summary = make_surface_summary(matches)
    print("\nHigher-ranked player results by surface:")
    print(surface_summary)

    graph_surface_win_rates(surface_summary)
    graph_match_counts(surface_summary)
    graph_ranking_gaps(matches)
    graph_win_rate_by_year(matches)


def create_player_a_and_b(matches):
    #randomly assign one player to be A and the other to be B, so that the model can learn a symmetric relationship
    random_generator = np.random.default_rng(SEED)
    player_a_was_winner = random_generator.integers(0, 2, len(matches)).astype(bool)

    prepared = matches[[
        "season", "surface", "winner_name", "loser_name",
        "winner_rank", "loser_rank",
    ]].copy()

    prepared["player_a"] = np.where(
        player_a_was_winner, prepared["winner_name"], prepared["loser_name"]
    )
    prepared["player_b"] = np.where(
        player_a_was_winner, prepared["loser_name"], prepared["winner_name"]
    )
    prepared["rank_a"] = np.where(
        player_a_was_winner, prepared["winner_rank"], prepared["loser_rank"]
    )
    prepared["rank_b"] = np.where(
        player_a_was_winner, prepared["loser_rank"], prepared["winner_rank"]
    )

    #positive rank advantage means A has a smaller (better) ATP rank number.
    prepared["rank_advantage_a"] = prepared["rank_b"] - prepared["rank_a"]
    prepared["a_wins"] = player_a_was_winner.astype(int)
    return prepared


def make_model_features(prepared):
    #create the features for the machine learning models. 
    #The first version is just the difference in rankings, 
    # and the second version adds interaction terms with the court surface.
    rank_gap = prepared["rank_advantage_a"].astype(float)
    is_clay = (prepared["surface"] == "Clay").astype(float)
    is_grass = (prepared["surface"] == "Grass").astype(float)

    #first version: just the difference in rankings. This is the simplest model, and it is the one I use for the baseline comparison
    rank_only = pd.DataFrame({"rank_advantage_a": rank_gap}, index=prepared.index)

    #second version: rank difference plus its interaction with court surface.
    # Hard is the reference category. The model is allowed to learn a different
    # ranking effect for clay and grass. I intentionally don't add a standalone
    # surface dummy because swapping A/B should also swap the win probability.
    rank_and_surface = pd.DataFrame({
        "rank_advantage_a": rank_gap,
        "rank_times_clay": rank_gap * is_clay,
        "rank_times_grass": rank_gap * is_grass,
    }, index=prepared.index)
    return rank_only, rank_and_surface


def evaluate_predictions(model_name, actual, predicted, probabilities):
    #calculates the metrics for my report
    return {
        "model": model_name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "brier_score": brier_score_loss(actual, probabilities),
    }


def create_models():
    #sets up the three machine learning models I want to compare
    # with_mean=False keeps rank 0 at zero. That matters when the players are
    # swapped because their rank advantage changes sign.
    ranking_model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(fit_intercept=False, random_state=SEED, max_iter=1000),
    )

    surface_model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(fit_intercept=False, random_state=SEED, max_iter=1000),
    )

    forest_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=7,
        min_samples_leaf=30,
        random_state=SEED,
        n_jobs=-1,
    )
    return {
        "Logistic: rank only": ranking_model,
        "Logistic: rank + surface interaction": surface_model,
        "Random forest: rank + surface": forest_model,
    }


def save_confusion_chart(model_name, actual, predicted):
    #plot number of correct and incorrect predictions for each model, and save the chart to a file
    confusion = confusion_matrix(actual, predicted, labels=[0, 1])
    chart = ConfusionMatrixDisplay(confusion, display_labels=["B wins", "A wins"])
    chart.plot(cmap="Blues", colorbar=False)
    plt.title(model_name)
    safe_name = model_name.lower().replace(":", "").replace(" + ", "_and_")
    safe_name = safe_name.replace(" ", "_")
    save_graph(f"confusion_{safe_name}.png")


def save_model_comparison(metric_table):
    #make a bar chart comparing the models on 2019 matches
    plt.figure(figsize=(9, 4.5))
    plt.barh(metric_table["model"], metric_table["accuracy"] * 100)
    plt.xlabel("Test accuracy (%)")
    plt.xlim(0, 100)
    plt.gca().invert_yaxis()
    plt.title(f"Model comparison: testing on {TEST_YEAR} matches")
    save_graph("04_model_comparison.png")


def check_errors_by_surface(test_matches, actual, model_predictions):
    #see if one model makes more mistakes on a certain court surface
    comparisons = []

    for model_name, predicted in model_predictions.items():
        for surface in SURFACES:
            surface_mask = (test_matches["surface"] == surface).to_numpy()
            accuracy = accuracy_score(actual[surface_mask], predicted[surface_mask])
            comparisons.append({
                "model": model_name,
                "surface": surface,
                "test_matches": int(surface_mask.sum()),
                "accuracy": accuracy,
            })

    pd.DataFrame(comparisons).to_csv(
        RESULTS_FOLDER / f"accuracy_by_surface_{TEST_YEAR}.csv", index=False
    )


def train_and_test_models(prepared):
    #train the three models on the training years and test them on the test year, saving the results to CSVs and graphs
    train = prepared[prepared["season"].isin(TRAIN_YEARS)].copy()
    test = prepared[prepared["season"] == TEST_YEAR].copy()
    if train.empty or test.empty:
        raise ValueError("Training data or test data is empty. Check the year settings.")

    y_train = train["a_wins"].to_numpy()
    y_test = test["a_wins"].to_numpy()
    rank_train, surface_train = make_model_features(train)
    rank_test, surface_test = make_model_features(test)

    #simplest model to compare against: predict that the higher-ranked player always wins
    baseline_predictions = (test["rank_advantage_a"] > 0).astype(int).to_numpy()
    baseline_probabilities = baseline_predictions.astype(float)

    prediction_results = {"Baseline: higher-ranked wins": baseline_predictions}
    probability_results = {"Baseline: higher-ranked wins": baseline_probabilities}
    metric_rows = [evaluate_predictions(
        "Baseline: higher-ranked wins", y_test,
        baseline_predictions, baseline_probabilities,
    )]

    models = create_models()
    feature_sets_train = {
        "Logistic: rank only": rank_train,
        "Logistic: rank + surface interaction": surface_train,
        "Random forest: rank + surface": surface_train,
    }
    feature_sets_test = {
        "Logistic: rank only": rank_test,
        "Logistic: rank + surface interaction": surface_test,
        "Random forest: rank + surface": surface_test,
    }

    for model_name, model in models.items():
        print(f"Training: {model_name}")
        model.fit(feature_sets_train[model_name], y_train)
        probabilities = model.predict_proba(feature_sets_test[model_name])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        metric_rows.append(evaluate_predictions(
            model_name, y_test, predictions, probabilities
        ))
        prediction_results[model_name] = predictions
        probability_results[model_name] = probabilities

    metrics_table = pd.DataFrame(metric_rows)

    #Add information about the dataset used for each result
    metrics_table.insert(0, "dataset", DATASET_NAME)
    metrics_table.insert(1, "train_years", f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}")
    metrics_table.insert(2, "test_year", TEST_YEAR)

    metrics_table.to_csv(RESULTS_FOLDER / f"model_metrics_{TEST_YEAR}_test.csv", index=False)

    #keep the model's predictions and probabilities alongside the match info for later analysis
    predictions_table = test[[
        "season", "surface", "player_a", "player_b",
        "rank_a", "rank_b", "rank_advantage_a", "a_wins",
    ]].reset_index(drop=True)

    for model_name, predicted in prediction_results.items():
        short_name = model_name.lower().replace(":", "").replace(" + ", "_and_")
        short_name = short_name.replace(" ", "_")
        predictions_table[f"{short_name}_prediction"] = predicted
        predictions_table[f"{short_name}_probability"] = probability_results[model_name]
        save_confusion_chart(model_name, y_test, predicted)

    predictions_table.to_csv(RESULTS_FOLDER / f"{TEST_YEAR}_test_predictions.csv", index=False)
    check_errors_by_surface(test, y_test, prediction_results)
    save_model_comparison(metrics_table)

    print(f"\n{TEST_YEAR} test results (training was {TRAIN_YEARS}):")
    print(metrics_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return metrics_table


def main():
    print("Starting my CS 439 tennis analysis...\n")
    matches = load_and_clean_data()
    print(f"\nTotal cleaned matches: {len(matches)}")

    print("\nMaking exploratory data analysis graphs...")
    explore_data(matches)

    print("\nPreparing Player A and Player B data...")
    prepared_matches = create_player_a_and_b(matches)
    prepared_matches.to_csv(RESULTS_FOLDER / "prepared_player_a_b.csv", index=False)

    print("\nComparing machine learning models...")
    train_and_test_models(prepared_matches)

    print(f"\nAll the charts and CSV files are in: {RESULTS_FOLDER}")
    print("Note: walkovers are excluded here, unlike the older interim results.")


if __name__ == "__main__":
    main()
