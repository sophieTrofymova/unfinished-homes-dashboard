# Author: Sofiia.Trofymova
# CA3 - analysis logic module


import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# same seed on every split and model
RANDOM_STATE = 42

# the CA2 regression features (target: share of units never started)
REGRESSION_FEATURES = ["log_total_units", "apartment_share", "years_since_planning",
                       "province_Leinster", "province_Munster", "province_Ulster"]

# the CA2 decision tree features (target: construction activity yes/no)
CLASSIFICATION_FEATURES = ["occupancy_rate", "vacancy_rate", "unstarted_rate", "apartment_share",
                           "roads_complete_share", "lighting_complete_share", "years_since_planning",
                           "permission_expired", "log_total_units", "building_site_only",
                           "province_Leinster", "province_Munster", "province_Ulster"]

PROVINCES = ["Connacht", "Leinster", "Munster", "Ulster"]

# council name to province
COUNCIL_TO_PROVINCE = {
    "Carlow": "Leinster", "DLR": "Leinster", "Dublin City": "Leinster", "Fingal": "Leinster",
    "Kildare": "Leinster", "Kilkenny": "Leinster", "Laois": "Leinster", "Longford": "Leinster",
    "Louth": "Leinster", "Meath": "Leinster", "Offaly": "Leinster", "Westmeath": "Leinster",
    "Wexford": "Leinster", "Wicklow": "Leinster",
    "Clare": "Munster", "Cork City": "Munster", "Cork County": "Munster", "Kerry": "Munster",
    "Limerick": "Munster", "Tipperary": "Munster", "Waterford": "Munster",
    "Galway City": "Connacht", "Galway Co.": "Connacht", "Leitrim": "Connacht", "Mayo": "Connacht",
    "Roscommon": "Connacht", "Sligo": "Connacht",
    "Cavan": "Ulster", "Donegal": "Ulster", "Monaghan": "Ulster",
}


# ------------------------------------------------------------------ loading and cleaning 

def load_raw_survey(file_path):
    '''read the survey file (saved from Excel, so cp1252 encoding)'''
    return pd.read_csv(file_path, encoding="cp1252")


def get_stage_columns(dataframe):
    '''return the construction-stage count columns'''
    return [column for column in dataframe.columns
            if column.endswith(("_houses", "_apartments")) and "impacted" not in column]


def clean_survey(raw_dataframe):
    '''apply the CA1 cleaning steps'''
    cleaned_dataframe = raw_dataframe.copy()

    # remove the blank row and the totals row (no reference number)
    cleaned_dataframe = cleaned_dataframe[cleaned_dataframe["Department Ref Number"].notna()].reset_index(drop=True)

    # tidy column names and fix the typo
    cleaned_dataframe.columns = (cleaned_dataframe.columns.str.lower()
                                 .str.replace("(y/n)", "", regex=False).str.strip()
                                 .str.replace(" ", "_").str.replace("-", "_"))
    cleaned_dataframe = cleaned_dataframe.rename(columns={"plannig_expired_apt": "planning_expired_apartments",
                                                          "county": "council"})

    # remove hidden spaces in text
    cleaned_dataframe["council"] = cleaned_dataframe["council"].str.strip()
    cleaned_dataframe["development_name"] = cleaned_dataframe["development_name"].str.strip()

    # remove hidden spaces, then map Yes/No to 1/0
    for column_name in ["construction_activity", "building_site_only"]:
        cleaned_dataframe[column_name] = cleaned_dataframe[column_name].str.strip().str.upper().map({"YES": 1, "NO": 0})

    # add the province of each council
    cleaned_dataframe["province"] = cleaned_dataframe["council"].map(COUNCIL_TO_PROVINCE)

    # convert to dates; unreadable cells become missing
    for column_name in ["planning_date", "planning_expiry_date", "survey_date"]:
        cleaned_dataframe[column_name] = pd.to_datetime(cleaned_dataframe[column_name], format="%d/%m/%Y", errors="coerce")

    # placeholder and impossible expiry dates become missing
    placeholder_expiry = cleaned_dataframe["planning_expiry_date"] == pd.Timestamp("2000-01-01")
    impossible_expiry = cleaned_dataframe["planning_expiry_date"] < cleaned_dataframe["planning_date"]
    cleaned_dataframe.loc[placeholder_expiry | impossible_expiry, "planning_expiry_date"] = pd.NaT

    # blank stage counts (Rampark) can only be 0
    stage_columns = get_stage_columns(cleaned_dataframe)
    cleaned_dataframe[stage_columns] = cleaned_dataframe[stage_columns].fillna(0)
    return cleaned_dataframe


def share_of(part, whole):
    '''divide, giving a missing value when whole is 0'''
    return part / whole.replace(0, np.nan)


def add_features(cleaned_dataframe):
    '''add the CA2 features, plus the count of units never started'''
    featured_dataframe = cleaned_dataframe.copy()
    total_units = featured_dataframe["total_all_units"]

    # shares of each site's total, so sites of any size can be compared
    featured_dataframe["occupancy_rate"] = share_of(featured_dataframe["occupied_houses"] + featured_dataframe["occupied_apartments"], total_units)
    featured_dataframe["vacancy_rate"] = share_of(featured_dataframe["vacant_houses"] + featured_dataframe["vacant_apartments"], total_units)
    featured_dataframe["unstarted_units"] = (featured_dataframe["no_start_houses"] + featured_dataframe["no_start_apartments"]
                                             + featured_dataframe["planning_expired_houses"] + featured_dataframe["planning_expired_apartments"])
    featured_dataframe["unstarted_rate"] = share_of(featured_dataframe["unstarted_units"], total_units)
    featured_dataframe["apartment_share"] = share_of(featured_dataframe["apartment_units"] + featured_dataframe["duplex_units"], total_units)

    # share of units with finished roads and lighting
    road_units = featured_dataframe["roads_complete"] + featured_dataframe["road_base_complete"] + featured_dataframe["roads_none"]
    featured_dataframe["roads_complete_share"] = share_of(featured_dataframe["roads_complete"], road_units)
    lighting_units = featured_dataframe["lighting_complete"] + featured_dataframe["lighting_not_complete"]
    featured_dataframe["lighting_complete_share"] = share_of(featured_dataframe["lighting_complete"], lighting_units)

    # permission age in years, and whether it had expired
    featured_dataframe["years_since_planning"] = (featured_dataframe["survey_date"] - featured_dataframe["planning_date"]).dt.days / 365.25
    permission_expired = (featured_dataframe["planning_expiry_date"] < featured_dataframe["survey_date"]).astype(float)
    # unknown expiry date stays unknown
    permission_expired[featured_dataframe["planning_expiry_date"].isna()] = np.nan
    featured_dataframe["permission_expired"] = permission_expired

    # log of size, because size is right-skewed
    featured_dataframe["log_total_units"] = np.log1p(total_units)

    # one-hot encode province (Connacht dropped)
    province_columns = pd.get_dummies(featured_dataframe["province"], prefix="province", drop_first=True).astype(int)
    return pd.concat([featured_dataframe, province_columns], axis=1)


def prepare_dataset(file_path):
    '''load, clean and add features in one call'''
    return add_features(clean_survey(load_raw_survey(file_path)))


def fill_with_training_medians(features_train, features_test):
    '''fill gaps with medians from the training set only'''
    training_medians = features_train.median()
    return features_train.fillna(training_medians), features_test.fillna(training_medians), training_medians


# ------------------------------------------------------------------ two models

def train_regression(site_dataframe):
    '''fit the CA2 linear regression and its mean baseline'''
    features_train, features_test, target_train, target_test = train_test_split(
        site_dataframe[REGRESSION_FEATURES], site_dataframe["unstarted_rate"],
        test_size=0.25, random_state=RANDOM_STATE)
    features_train, features_test, training_medians = fill_with_training_medians(features_train, features_test)

    regression_model = LinearRegression().fit(features_train, target_train)
    baseline_model = DummyRegressor(strategy="mean").fit(features_train, target_train)
    return {"model": regression_model, "baseline": baseline_model, "medians": training_medians,
            "features_train": features_train, "target_train": target_train,
            "features_test": features_test, "target_test": target_test}


def evaluate_regression(regression_results):
    '''R2, MAE and RMSE on the test set for the model and the baseline'''
    target_test = regression_results["target_test"]
    scores = {}
    for model_name in ["model", "baseline"]:
        predictions = regression_results[model_name].predict(regression_results["features_test"])
        scores[model_name] = {"R2": r2_score(target_test, predictions),
                              "MAE": mean_absolute_error(target_test, predictions),
                              "RMSE": np.sqrt(mean_squared_error(target_test, predictions))}

    # 5-fold cross-validated R2 on the training set
    cv_scores = cross_val_score(LinearRegression(), regression_results["features_train"],
                                regression_results["target_train"], cv=5, scoring="r2")
    scores["cv_r2_mean"] = cv_scores.mean()
    return scores


def train_classification(site_dataframe):
    '''fit the CA2 decision tree (depth 3) and its most-frequent baseline'''
    features_train, features_test, target_train, target_test = train_test_split(
        site_dataframe[CLASSIFICATION_FEATURES], site_dataframe["construction_activity"],
        test_size=0.25, random_state=RANDOM_STATE, stratify=site_dataframe["construction_activity"])
    features_train, features_test, training_medians = fill_with_training_medians(features_train, features_test)

    tree_model = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_STATE).fit(features_train, target_train)
    baseline_model = DummyClassifier(strategy="most_frequent").fit(features_train, target_train)
    return {"model": tree_model, "baseline": baseline_model, "medians": training_medians,
            "features_train": features_train, "target_train": target_train,
            "features_test": features_test, "target_test": target_test}


def evaluate_classification(classification_results):
    '''test-set metrics and confusion matrix for the tree and the baseline'''
    target_test = classification_results["target_test"]
    scores = {}
    for model_name in ["model", "baseline"]:
        model = classification_results[model_name]
        predictions = model.predict(classification_results["features_test"])
        probabilities = model.predict_proba(classification_results["features_test"])[:, 1]
        scores[model_name] = {"Accuracy": model.score(classification_results["features_test"], target_test),
                              "Recall": recall_score(target_test, predictions),
                              "Precision": precision_score(target_test, predictions, zero_division=0),
                              "F1": f1_score(target_test, predictions),
                              "ROC-AUC": roc_auc_score(target_test, probabilities),
                              "confusion_matrix": confusion_matrix(target_test, predictions)}

    # 5-fold cross-validated ROC-AUC on the training set
    cv_scores = cross_val_score(DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RANDOM_STATE),
                                classification_results["features_train"], classification_results["target_train"],
                                cv=5, scoring="roc_auc")
    scores["cv_auc_mean"] = cv_scores.mean()
    return scores


def describe_tree_rules(classification_results):
    '''the tree's yes/no questions as text (class 1 = active)'''
    return export_text(classification_results["model"], feature_names=CLASSIFICATION_FEATURES, decimals=3)


# ------------------------------------------------------------------ what-if predictions

def build_what_if_row(what_if_inputs, feature_names, training_medians):
    '''turn the user's inputs into one row with the model's feature columns'''
    feature_values = {
        "log_total_units": np.log1p(what_if_inputs["total_units"]),
        "apartment_share": what_if_inputs["apartment_share"],
        "years_since_planning": what_if_inputs["years_since_planning"],
        "occupancy_rate": what_if_inputs["occupancy_rate"],
        "vacancy_rate": what_if_inputs["vacancy_rate"],
        "unstarted_rate": what_if_inputs["unstarted_rate"],
        "roads_complete_share": what_if_inputs["roads_complete_share"],
        "lighting_complete_share": what_if_inputs["lighting_complete_share"],
        "permission_expired": float(what_if_inputs["permission_expired"]),
        "building_site_only": float(what_if_inputs["building_site_only"]),
    }
    # one-hot province, with Connacht as the dropped baseline
    for province_name in ["Leinster", "Munster", "Ulster"]:
        feature_values[f"province_{province_name}"] = int(what_if_inputs["province"] == province_name)

    what_if_row = pd.DataFrame([{name: feature_values.get(name) for name in feature_names}])
    # anything the user did not give falls back to the training median
    return what_if_row.fillna(training_medians)


def predict_what_if(regression_results, classification_results, what_if_inputs):
    '''both models predict for the same user-described site'''
    regression_row = build_what_if_row(what_if_inputs, REGRESSION_FEATURES, regression_results["medians"])
    classification_row = build_what_if_row(what_if_inputs, CLASSIFICATION_FEATURES, classification_results["medians"])

    # a straight line can go below 0 or above 1, so the share is clipped to that range
    predicted_unstarted = float(np.clip(regression_results["model"].predict(regression_row)[0], 0, 1))
    activity_probability = float(classification_results["model"].predict_proba(classification_row)[0, 1])
    predicted_active = int(classification_results["model"].predict(classification_row)[0])
    return {"unstarted_share": predicted_unstarted, "activity_probability": activity_probability,
            "predicted_active": predicted_active}


# ------------------------------------------------------------------ dashboard helpers

def filter_sites(site_dataframe, selected_provinces, selected_council, minimum_total_units,
                 minimum_unstarted_share, only_no_activity):
    '''apply the dashboard's filters and return the matching rows'''
    keep_rows = (site_dataframe["province"].isin(selected_provinces)
                 & (site_dataframe["total_all_units"] >= minimum_total_units)
                 & (site_dataframe["unstarted_rate"].fillna(0) >= minimum_unstarted_share))
    # "All councils" means no council filter
    if selected_council != "All councils":
        keep_rows = keep_rows & (site_dataframe["council"] == selected_council)
    if only_no_activity:
        keep_rows = keep_rows & (site_dataframe["construction_activity"] == 0)
    return site_dataframe[keep_rows]


def calculate_headline_metrics(site_dataframe):
    '''the KPI values shown across the top of the dashboard'''
    # an empty selection returns zeros instead of crashing
    if site_dataframe.empty:
        return {"site_count": 0, "unstarted_units": 0, "average_unstarted_share": 0, "active_share": 0}
    return {"site_count": len(site_dataframe),
            "unstarted_units": int(site_dataframe["unstarted_units"].sum()),
            "average_unstarted_share": site_dataframe["unstarted_rate"].mean(),
            "active_share": site_dataframe["construction_activity"].mean()}


def summarise_by_council(site_dataframe):
    '''one row per council for the detail table'''
    if site_dataframe.empty:
        return pd.DataFrame(columns=["sites", "total_units", "unstarted_units", "average_unstarted_share", "active_sites"])
    council_summary = site_dataframe.groupby("council").agg(
        sites=("council", "count"),
        total_units=("total_all_units", "sum"),
        unstarted_units=("unstarted_units", "sum"),
        average_unstarted_share=("unstarted_rate", "mean"),
        active_sites=("construction_activity", "sum"),
    )
    return council_summary.sort_values("unstarted_units", ascending=False).round(2)


def summarise_by_province(site_dataframe):
    '''homes never started and estates per province, largest first'''
    return site_dataframe.groupby("province").agg(
        sites=("province", "count"),
        unstarted_units=("unstarted_units", "sum"),
    ).sort_values("unstarted_units", ascending=False)


def summarise_by_size_band(site_dataframe):
    '''units never started, grouped into site-size bands'''
    size_bands = pd.cut(site_dataframe["total_all_units"], bins=[0, 19, 49, 99, 10000],
                        labels=["Under 20 units", "20-49 units", "50-99 units", "100+ units"])
    return site_dataframe.groupby(size_bands, observed=False).agg(
        sites=("total_all_units", "count"),
        unstarted_units=("unstarted_units", "sum"))


def find_priority_sites(site_dataframe, minimum_total_units=50, minimum_unstarted_share=0.5):
    '''large, mostly unstarted sites with no construction going on (the recommendation list)'''
    return filter_sites(site_dataframe, PROVINCES, "All councils", minimum_total_units,
                        minimum_unstarted_share, only_no_activity=True)


def find_top_unstarted_sites(site_dataframe, how_many=10):
    '''sites with the most units never started'''
    display_columns = ["development_name", "council", "total_all_units", "unstarted_units",
                       "unstarted_rate", "construction_activity"]
    return site_dataframe.sort_values("unstarted_units", ascending=False).head(how_many)[display_columns]


# quick check that the module works without streamlit
if __name__ == "__main__":
    sites = prepare_dataset("data/unfinished_housing_survey_2017.csv")
    print("Sites:", len(sites))
    print("Headline metrics:", calculate_headline_metrics(sites))
    regression_scores = evaluate_regression(train_regression(sites))
    print("Regression R2:", round(regression_scores["model"]["R2"], 3), " baseline:", round(regression_scores["baseline"]["R2"], 3))
    tree_scores = evaluate_classification(train_classification(sites))
    print("Tree recall:", round(tree_scores["model"]["Recall"], 3), " baseline:", round(tree_scores["baseline"]["Recall"], 3))
