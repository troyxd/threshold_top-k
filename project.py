import streamlit as st
import os
import pandas as pd
import numpy as np
import time


def threshold_algorithm(
    normalized_df: pd.DataFrame,
    top_k: int,
    aggregationfunction: callable,
    index_dict: dict,
) -> pd.Series:
    sorted_columns = []
    for column in normalized_df.columns:
        sorted_columns.append(normalized_df[column].sort_values(ascending=False))

    result = pd.Series(name="aggr_score", dtype="float64")
    result.index.name = "object ID"
    while True:
        # IDs of objects seen in this parallel scan
        object_ids = [
            column.index.values[index_dict["parallel_index"]]
            for column in sorted_columns
        ]
        for id in object_ids:
            # if object already in the top-k seen so far, skip it
            if id in result.index:
                continue
            # find the attributes of the object with the given ID using random access
            object_attributes = [column[id] for column in sorted_columns]
            # calculate the aggregation function value for the object
            result.loc[id] = aggregationfunction(object_attributes)
        # if the number of objects seen so far is less than top-k
        # increase the parallel index and continue
        if len(result.index) < top_k:
            index_dict["parallel_index"] += 1
            continue
        # keep only the top-k objects, drop the rest
        while len(result.index) > top_k:
            result.drop(result.idxmin(), inplace=True)
        # calculate the threshold value
        threshold = aggregationfunction(
            [column.iloc[index_dict["parallel_index"]] for column in sorted_columns]
        )
        index_dict["parallel_index"] += 1
        if result.min() >= threshold:
            break

    return result.sort_values(ascending=False)


def naive_algorithm(
    normalized_df: pd.DataFrame, top_k: int, aggregationfunction: callable
) -> pd.Series:
    aggregation_ranking = normalized_df.aggregate(aggregationfunction, axis=1)
    aggregation_ranking.sort_values(ascending=False, inplace=True)
    return aggregation_ranking.head(top_k)


def show_search_results(
    dataframe: pd.DataFrame,
    normalized_df: pd.DataFrame,
    top_k: int,
    aggregation_func: callable,
):
    container_threshold, container_naive = st.columns(2)
    container_threshold.subheader("Threshold algorithm")
    container_naive.subheader("Naive sequencial algorithm")
    start_time = time.perf_counter()
    index_dict = {"parallel_index": 0}
    result_threshold = threshold_algorithm(
        normalized_df, top_k, aggregation_func, index_dict
    )
    stop_time = time.perf_counter()
    container_threshold.dataframe(
        dataframe[normalized_df.columns]
        .loc[result_threshold.index]
        .assign(score=result_threshold)
    )
    container_threshold.caption(f"Time elapsed: {stop_time - start_time:.4f} seconds")
    container_threshold.caption(f"Stopped at index: {index_dict['parallel_index']}")
    start_time = time.perf_counter()
    result_naive = naive_algorithm(normalized_df, top_k, aggregation_func)
    stop_time = time.perf_counter()
    container_naive.dataframe(
        dataframe[normalized_df.columns]
        .loc[result_naive.index]
        .assign(score=result_naive.values)
    )
    container_naive.caption(f"Time elapsed: {stop_time - start_time:.4f} seconds")

    st.balloons()


@st.cache_data
def normalize_dataframe(df, sort_dict):
    normalized_df = pd.DataFrame()
    for column, ascending in sort_dict.items():
        if column in df.columns:
            column_values = df[column]
            min_value = column_values.min()
            max_value = column_values.max()
            if ascending:
                normalized_values = (column_values - min_value) / (
                    max_value - min_value
                )
            else:
                normalized_values = (max_value - column_values) / (
                    max_value - min_value
                )
            normalized_df[column] = normalized_values
    return normalized_df


def columns_selected(columns_dict: dict, df: pd.DataFrame):
    df_normalized = normalize_dataframe(df, columns_dict)
    st.header("Select atributtes for the search")
    container_top_k, container_aggr_func = st.columns(2)
    container_top_k.subheader("Number of top objects:")
    selected_top_k = container_top_k.number_input(
        " ", min_value=1, max_value=len(df.index), value=3
    )

    container_aggr_func.subheader("Aggregation function:")
    aggr_functions = {
        "min": np.min,
        "max": np.max,
        "average": np.average,
        "sum": np.sum,
    }
    selected_aggr_func = container_aggr_func.selectbox(" ", aggr_functions.keys())

    _, _, center_container, _, _ = st.columns([1, 1, 1.5, 1, 1])

    if center_container.button(
        f"Find top-{selected_top_k} objects", use_container_width=True
    ):
        show_search_results(
            df, df_normalized, selected_top_k, aggr_functions[selected_aggr_func]
        )


@st.cache_data
def load_data(file: str) -> pd.DataFrame:
    df = pd.read_csv(f"./files/{file}", dtype="Int64")
    df.index.name = "object ID"
    return df


def file_selected(file):
    btn_container = st.empty()
    btn_show_data = btn_container.button("Show data")
    df = load_data(file)
    if btn_show_data:
        st.dataframe(df, use_container_width=True)
        btn_container.button("Hide data")

    container_columns, container_order = st.columns(2)
    container_columns.subheader("Select columns to sort by")
    selected_columns = container_columns.multiselect(" ", df.keys())
    container_order.subheader("Select sorting order")
    selected_columns_dict = {}
    for column in selected_columns:
        selected_order = container_order.selectbox(
            f"Sort {column} by", ["High to low", "Low to high"]
        )
        selected_columns_dict[column] = selected_order == "High to low"
    _, _, _, container_right = st.columns(4)
    btn_clicked = container_right.button("Confirm selection")
    if "columns_selected" not in st.session_state:
        st.session_state.columns_selected = False
    if len(selected_columns) == 0:
        st.session_state.columns_selected = False
    if btn_clicked:
        if len(selected_columns) == 0:
            st.warning("No columns selected")
        else:
            st.session_state.columns_selected = True
    if st.session_state.columns_selected:
        columns_selected(selected_columns_dict, df)


def main():
    data_files = os.listdir("./files")
    options = ["<no file selected>"]
    options.extend(data_files)

    st.set_page_config(page_title="BI-VWM - Projekt", page_icon=":sunglasses:")
    st.title("Threshold top-k operator")
    st.header("Select a file to load")
    selected_file = st.selectbox(" ", options)

    if options.index(selected_file) != 0:
        file_selected(selected_file)


if __name__ == "__main__":
    main()
