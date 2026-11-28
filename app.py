# Author: Sofiia.Trofymova
# CA3 - Streamlit dashboard over the CA2 regression and decision tree

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import housing_analysis as analysis

DATA_FILE_PATH = "data/unfinished_housing_survey_2017.csv"

# one colour for normal bars, one to highlight, used the same way on every chart
MAIN_COLOUR = "#6FBF95"
HIGHLIGHT_COLOUR = "#F2B84B"
GREY_COLOUR = "#5E7268"
# right answers green, wrong answers red, in the results grid
RIGHT_COLOUR = "#1F5A40"
WRONG_COLOUR = "#6B2E28"

# charts use the same very dark green background and light text as the page theme
PAGE_BACKGROUND = "#08140F"
LIGHT_TEXT = "#E8F1EC"
plt.rcParams.update({"figure.facecolor": PAGE_BACKGROUND, "axes.facecolor": PAGE_BACKGROUND,
                     "text.color": LIGHT_TEXT, "axes.labelcolor": LIGHT_TEXT, "axes.edgecolor": GREY_COLOUR,
                     "xtick.color": LIGHT_TEXT, "ytick.color": LIGHT_TEXT, "font.size": 11})

# plain-language names for the estate-size groups
SIZE_BAND_NAMES = {"Under 20 units": "Under 20 homes", "20-49 units": "20-49 homes",
                   "50-99 units": "50-99 homes", "100+ units": "100+ homes"}
WHOLE_COUNTRY = "Whole of Ireland"
ALL_COUNCILS = "All councils"


# page configuration and data loading
st.set_page_config(page_title="Unfinished Homes, Ireland 2017", page_icon="🏗️", layout="wide")

st.title("Unfinished Homes, Ireland 2017")
st.write("Where are Ireland's 10,000 never-started homes concentrated, and which unfinished estates should be reviewed first?")

# cache the data so the csv is not re-read on every interaction
@st.cache_data
def load_data_once():
    return analysis.prepare_dataset(DATA_FILE_PATH)


# cache the trained models 
@st.cache_resource
def train_models_once(site_dataframe):
    regression_results = analysis.train_regression(site_dataframe)
    classification_results = analysis.train_classification(site_dataframe)
    return regression_results, classification_results


site_dataframe = load_data_once()
regression_results, classification_results = train_models_once(site_dataframe)


def draw_bar_chart(labels, values, x_label, highlight_labels=(), value_format="{:,.0f}", other_colour=MAIN_COLOUR,
                   share_total=None, x_max=None):
    '''horizontal bar chart with the value (and optionally its share of a total) written at the end of each bar'''
    bar_colours = [HIGHLIGHT_COLOUR if label in highlight_labels else other_colour for label in labels]
    bar_labels = [value_format.format(value) for value in values]
    if share_total:
        bar_labels = [f"{label}  ({value / share_total:.0%})" for label, value in zip(bar_labels, values)]
    figure, axes = plt.subplots(figsize=(7, max(2.4, 0.42 * len(labels))))
    # reversed so the first item is drawn at the top
    bars = axes.barh(list(labels)[::-1], list(values)[::-1], color=bar_colours[::-1])
    axes.bar_label(bars, labels=bar_labels[::-1], padding=5, fontsize=11, fontweight="bold")
    axes.set_xlabel(x_label)
    axes.spines[["top", "right", "bottom"]].set_visible(False)
    if not x_max:
        axes.xaxis.set_visible(False)
    axes.margins(x=0.3)
    if x_max:
        axes.set_xlim(0, x_max)
        axes.spines["bottom"].set_visible(True)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def draw_results_grid(matrix):
    '''the confusion matrix as a plain 2x2 grid: green = right, red = wrong'''
    true_negatives, false_positives, false_negatives, true_positives = matrix.ravel()
    # (row, column, count, words, right or wrong); top row = estates that really had building going on
    grid_cells = [(0, 0, true_positives, "correct", True), (0, 1, false_negatives, "missed", False),
                  (1, 0, false_positives, "false alarms", False), (1, 1, true_negatives, "correct", True)]
    figure, axes = plt.subplots(figsize=(5.4, 3.4))
    for row, column, count, words, is_right in grid_cells:
        axes.add_patch(plt.Rectangle((column, 1 - row), 0.97, 0.95, color=RIGHT_COLOUR if is_right else WRONG_COLOUR))
        axes.text(column + 0.485, 1.55 - row, f"{count}", ha="center", va="center", fontsize=22, fontweight="bold")
        axes.text(column + 0.485, 1.25 - row, words, ha="center", va="center", fontsize=11)
    axes.set_xlim(0, 2)
    axes.set_ylim(0, 2)
    axes.set_xticks([0.485, 1.485], ["Predicted: active", "Predicted: not active"])
    axes.set_yticks([1.475, 0.475], ["Actual: active", "Actual: not active"])
    axes.xaxis.tick_top()
    axes.tick_params(length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def as_percent(value):
    '''0.286 -> "29%"'''
    return f"{value:.0%}"

# sidebar filters

st.sidebar.header("Filters")

# default = the whole country, so the page opens showing all the data
selected_area = st.sidebar.selectbox("Area", [WHOLE_COUNTRY] + analysis.PROVINCES)
selected_provinces = analysis.PROVINCES if selected_area == WHOLE_COUNTRY else [selected_area]

# the council list only offers councils in the chosen area
council_options = [ALL_COUNCILS] + sorted(site_dataframe.loc[site_dataframe["province"].isin(selected_provinces), "council"].unique())
selected_council = st.sidebar.selectbox("Council", council_options)

minimum_total_units = st.sidebar.slider("Minimum estate size (homes)", min_value=0, max_value=300, value=0, step=10)

minimum_unstarted_percent = st.sidebar.slider("Minimum share never started (%)", min_value=0, max_value=100, value=0, step=5)

only_no_activity = st.sidebar.checkbox("Only estates with no building going on")

# filter once; every metric and chart below is built from filtered_dataframe
filtered_dataframe = analysis.filter_sites(site_dataframe, selected_provinces, selected_council, minimum_total_units,
                                           minimum_unstarted_percent / 100, only_no_activity)


# handle the empty selection

# an empty selection would crash the charts or draw zeros that look like a real result
if filtered_dataframe.empty:
    st.warning("No estates match these filters. Reduce a minimum or select a wider area.")
    st.stop()

# KPI metrics, compared with the national figures
headline_metrics = analysis.calculate_headline_metrics(filtered_dataframe)
overall_metrics = analysis.calculate_headline_metrics(site_dataframe)

first_column, second_column, third_column, fourth_column = st.columns(4)

first_column.metric(
    "Estates",
    f"{headline_metrics['site_count']:,}",
    delta=f"of {overall_metrics['site_count']} nationally",
    delta_color="off",
)

second_column.metric(
    "Homes never started",
    f"{headline_metrics['unstarted_units']:,}",
    delta=f"{headline_metrics['unstarted_units'] / overall_metrics['unstarted_units']:.0%} of national total",
    delta_color="off",
)

# a higher share never started is worse, so the colour is inverted
third_column.metric(
    "Average share never started",
    as_percent(headline_metrics["average_unstarted_share"]),
    delta=f"{(headline_metrics['average_unstarted_share'] - overall_metrics['average_unstarted_share']) * 100:+.0f} pts vs national",
    delta_color="inverse",
)

fourth_column.metric(
    "Estates with construction activity",
    as_percent(headline_metrics["active_share"]),
    delta=f"{(headline_metrics['active_share'] - overall_metrics['active_share']) * 100:+.0f} pts vs national",
)

st.divider()


# the sections of the page

overview_tab, detail_tab, prediction_tab, model_tab, summary_tab = st.tabs(
    ["Overview", "Councils and estates", "Prediction", "Model performance", "Summary"])

has_unstarted_units = headline_metrics["unstarted_units"] > 0
no_unstarted_message = "All homes on the selected estates were started. No chart to show."

# ---- overview: the main finding and two charts
with overview_tab:
    size_summary = analysis.summarise_by_size_band(filtered_dataframe)

    # the headline: one number that carries the finding for the selection
    if has_unstarted_units and size_summary.loc["100+ units", "sites"]:
        large_estates_share = size_summary.loc["100+ units", "unstarted_units"] / headline_metrics["unstarted_units"]
        st.markdown(f"#### {large_estates_share:.0%} of homes never started are on "
                    f"{size_summary.loc['100+ units', 'sites']} estates of 100+ homes")

    size_column, province_column = st.columns(2, gap="large")

    with size_column:
        st.markdown("**Homes never started, by estate size**")
        if has_unstarted_units:
            draw_bar_chart([SIZE_BAND_NAMES[band] for band in size_summary.index.astype(str)], size_summary["unstarted_units"],
                           "Homes never started", highlight_labels=["100+ homes"],
                           share_total=headline_metrics["unstarted_units"])
        else:
            st.info(no_unstarted_message)

    with province_column:
        st.markdown("**Homes never started, by province**")
        # every province is shown (with the other filters applied), so the chosen one can be compared
        comparison_dataframe = analysis.filter_sites(site_dataframe, analysis.PROVINCES, ALL_COUNCILS, minimum_total_units,
                                                     minimum_unstarted_percent / 100, only_no_activity)
        province_summary = analysis.summarise_by_province(comparison_dataframe)
        province_total = province_summary["unstarted_units"].sum()
        if province_total > 0:
            draw_bar_chart(province_summary.index, province_summary["unstarted_units"], "Homes never started",
                           highlight_labels=[selected_area], share_total=province_total)
        else:
            st.info(no_unstarted_message)

# ---- councils and estates: where to look first
with detail_tab:
    council_summary = analysis.summarise_by_council(filtered_dataframe)
    top_estates = analysis.find_top_unstarted_sites(filtered_dataframe)

    council_column, estate_column = st.columns(2, gap="large")

    with council_column:
        st.markdown("**Top 10 councils, homes never started**")
        if has_unstarted_units:
            draw_bar_chart(council_summary.head(10).index, council_summary.head(10)["unstarted_units"], "Homes never started",
                           highlight_labels=[selected_council], share_total=headline_metrics["unstarted_units"])
        else:
            st.info(no_unstarted_message)

    with estate_column:
        st.markdown("**Top 10 estates, homes never started**")
        if has_unstarted_units:
            draw_bar_chart(top_estates["development_name"] + " (" + top_estates["council"] + ")", top_estates["unstarted_units"],
                           "Homes never started", share_total=headline_metrics["unstarted_units"])
        else:
            st.info(no_unstarted_message)

    # detail tables go in expanders so they do not crowd the charts
    with st.expander("Table: top 10 estates"):
        estate_table = top_estates.copy()
        estate_table["unstarted_rate"] = estate_table["unstarted_rate"].map(as_percent)
        estate_table["construction_activity"] = estate_table["construction_activity"].map({1: "Yes", 0: "No"})
        estate_table.columns = ["Estate", "Council", "Homes planned", "Never started", "Share never started", "Construction activity"]
        st.dataframe(estate_table, hide_index=True, width="stretch")

    with st.expander("Table: all councils"):
        council_table = council_summary.copy()
        council_table["average_unstarted_share"] = council_table["average_unstarted_share"].map(as_percent)
        council_table.columns = ["Estates", "Homes planned", "Never started", "Average share never started", "Estates with activity"]
        st.dataframe(council_table, width="stretch")


# ---- prediction: both CA2 models predict from the user's inputs
with prediction_tab:
    input_column, result_column = st.columns([3, 2], gap="large")

    with input_column:
        st.markdown("**Estate details**")
        size_column, place_column = st.columns(2)
        total_units_input = size_column.number_input("Homes planned", min_value=2, max_value=900, value=35, step=5)
        province_input = place_column.selectbox("Province of the estate", analysis.PROVINCES, index=1)
        apartment_percent_input = size_column.slider("Apartments (%)", 0, 100, 0, step=5)
        years_input = place_column.slider("Years since planning permission", 4, 20, 12)

        # the extra decision tree inputs are folded away to keep the form short
        with st.expander("Decision tree inputs"):
            occupied_column, other_column = st.columns(2)
            occupied_percent_input = occupied_column.slider("Homes lived in (%)", 0, 100, 24, step=1)
            vacant_percent_input = occupied_column.slider("Homes empty (%)", 0, 100, 0, step=1)
            unstarted_percent_input = occupied_column.slider("Homes never started (%)", 0, 100, 20, step=1)
            roads_percent_input = other_column.slider("Roads finished (%)", 0, 100, 28, step=1)
            lighting_percent_input = other_column.slider("Lighting finished (%)", 0, 100, 100, step=1)
            permission_expired_input = other_column.checkbox("Planning permission expired", value=True)
            building_site_only_input = other_column.checkbox("Bare building site", value=False)

    what_if_inputs = {
        "total_units": total_units_input, "province": province_input,
        "apartment_share": apartment_percent_input / 100, "years_since_planning": years_input,
        "occupancy_rate": occupied_percent_input / 100, "vacancy_rate": vacant_percent_input / 100,
        "unstarted_rate": unstarted_percent_input / 100, "roads_complete_share": roads_percent_input / 100,
        "lighting_complete_share": lighting_percent_input / 100,
        "permission_expired": permission_expired_input, "building_site_only": building_site_only_input,
    }
    what_if_prediction = analysis.predict_what_if(regression_results, classification_results, what_if_inputs)

    with result_column:
        st.markdown("**Predictions**")
        st.metric("Share of homes never started", as_percent(what_if_prediction["unstarted_share"]),
                  delta=f"{(what_if_prediction['unstarted_share'] - overall_metrics['average_unstarted_share']) * 100:+.0f} pts vs national average",
                  delta_color="inverse")
        st.caption("Linear regression. Typical error ±21 percentage points.")

        # the three stage shares cannot add up to more than the whole estate
        stage_total = occupied_percent_input + vacant_percent_input + unstarted_percent_input
        if stage_total > 100:
            st.warning(f"Lived in + empty + never started = {stage_total}%. Reduce to 100% or less.")
        else:
            tree_label = "Active" if what_if_prediction["predicted_active"] == 1 else "Not active"
            st.metric("Construction activity", tree_label,
                      delta=f"probability {what_if_prediction['activity_probability']:.2f}", delta_color="off")
            st.caption("Decision tree. Indicative only: identifies 8 of 14 active estates, with 57 false alarms.")


# ---- model performance: each model against its baseline
with model_tab:
    regression_scores = analysis.evaluate_regression(regression_results)
    classification_scores = analysis.evaluate_classification(classification_results)
    tree_matrix = classification_scores["model"]["confusion_matrix"]
    tree_found = tree_matrix[1, 1]
    active_test_sites = tree_matrix[1].sum()

    st.caption("Test set: 106 estates not used for training. Each model is compared with a baseline.")
    regression_column, tree_column = st.columns(2, gap="large")

    with regression_column:
        st.markdown("**Linear regression: average error (percentage points)**")
        draw_bar_chart(["Baseline (mean)", "Linear regression"],
                       [regression_scores["baseline"]["MAE"] * 100, regression_scores["model"]["MAE"] * 100],
                       "Average error", highlight_labels=["Linear regression"],
                       value_format="{:.1f} pts", other_colour=GREY_COLOUR)
        st.caption(f"Lower is better. Explains {regression_scores['cv_r2_mean']:.0%} of the variation between estates (cross-validated R²).")

    with tree_column:
        st.markdown(f"**Decision tree: active estates identified (of {active_test_sites})**")
        draw_bar_chart(["Baseline (always 'no')", "Decision tree"],
                       [classification_scores["baseline"]["confusion_matrix"][1, 1], tree_found],
                       "Active estates identified", highlight_labels=["Decision tree"],
                       other_colour=GREY_COLOUR, value_format="{:.0f} of " + str(active_test_sites), x_max=active_test_sites)
        st.caption("Higher is better.")

    st.markdown("**Decision tree results on the test set**")
    grid_column, technical_column = st.columns(2, gap="large")
    with grid_column:
        draw_results_grid(tree_matrix)
    with technical_column:
        metric_names = ["Accuracy", "Recall", "Precision", "F1", "ROC-AUC"]
        st.dataframe(pd.DataFrame({
            "Decision tree": [classification_scores["model"][name] for name in metric_names],
            "Baseline": [classification_scores["baseline"][name] for name in metric_names],
        }, index=metric_names).round(3), width="stretch")
        st.dataframe(pd.DataFrame({
            "Linear regression": [regression_scores["model"]["R2"], regression_scores["model"]["MAE"], regression_scores["model"]["RMSE"]],
            "Baseline": [regression_scores["baseline"]["R2"], regression_scores["baseline"]["MAE"], regression_scores["baseline"]["RMSE"]],
        }, index=["R²", "MAE", "RMSE"]).round(3), width="stretch")

    with st.expander("Decision tree rules"):
        st.code(analysis.describe_tree_rules(classification_results), language="text")


# ---- summary: the data story, one number per step
with summary_tab:
    priority_sites = analysis.find_priority_sites(site_dataframe)
    size_summary_all = analysis.summarise_by_size_band(site_dataframe)
    large_estate_count = size_summary_all.loc["100+ units", "sites"]
    large_estate_share = size_summary_all.loc["100+ units", "unstarted_units"] / overall_metrics["unstarted_units"]
    priority_homes = int(priority_sites["unstarted_units"].sum())

    st.markdown("**1. Context**")
    st.write(f"In 2017, {overall_metrics['site_count']} housing estates in Ireland remained unfinished, "
             f"with {overall_metrics['unstarted_units']:,} planned homes never started.")

    st.markdown("**2. Question**")
    st.write("Where are these homes concentrated, and on which type of estate?")

    st.markdown("**3. Evidence**")
    first_evidence, second_evidence, third_evidence = st.columns(3)
    first_evidence.metric("Homes never started on estates of 100+ homes", as_percent(large_estate_share),
                          delta=f"{large_estate_count} of {overall_metrics['site_count']} estates", delta_color="off")
    second_evidence.metric("Estates with no construction activity", as_percent(1 - overall_metrics["active_share"]),
                           delta="at the 2017 survey", delta_color="off")
    third_evidence.metric("Regression error vs baseline",
                          f"{regression_scores['model']['MAE'] * 100:.1f} vs {regression_scores['baseline']['MAE'] * 100:.1f} pts",
                          delta="larger estates: higher share never started", delta_color="off")

    st.markdown("**4. Insight**")
    st.write("The problem is concentrated in a small number of large estates with no construction activity.")

    st.markdown("**5. Recommendation**")
    action_column, target_column = st.columns(2)
    action_column.metric("Estates to review", f"{len(priority_sites)}",
                         delta=f"across {priority_sites['council'].nunique()} councils", delta_color="off")
    target_column.metric("Homes never started on these estates", f"{priority_homes:,}",
                         delta=f"{priority_homes / overall_metrics['unstarted_units']:.0%} of national total", delta_color="off")
    st.markdown("""
- **Action:** review each estate (50+ homes, at least half never started, no activity) and decide: restart, enforce, or let permission lapse.
- **Owner:** Department of Housing unfinished housing team, with the councils concerned.
- **Measure:** a decision recorded for every estate within 12 months; change in homes never started at the next survey.
""")

    st.markdown("**Limitations**")
    st.markdown("""
- Single survey (2017): no trend over time.
- Model accuracy is modest: suitable for confirming patterns, not for judging individual estates.
- No location, financial or demand data; results show associations, not causes.
""")
    st.caption("Source: Unfinished Housing Survey 2017, Department of Housing, Local Government and Heritage (data.gov.ie, CC BY-SA 4.0).")


