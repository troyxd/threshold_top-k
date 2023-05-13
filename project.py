import streamlit as st
import os
import pandas as pd
import numpy as np


def threshold_algorithm(
    dataframe: pd.DataFrame, top_k: int, columns: list, aggregationfunction: callable
) -> pd.Series:
    sorted_columns = []
    for column in columns:
        sorted_columns.append(dataframe[column].sort_values(ascending=False))

    result = pd.Series(name="Aggregate rank", dtype="float64")
    parallel_index = 0
    while True:
        object_ids = [column.index.values[parallel_index] for column in sorted_columns]
        for id in object_ids:
            if id in result.index:
                continue
            object_attributes = [column[id] for column in sorted_columns]
            result.loc[id] = aggregationfunction(object_attributes)
        parallel_index += 1
        if len(result.index) < top_k:
            continue
        while len(result.index) > top_k:
            result.drop(result.idxmin(), inplace=True)
        threshold = aggregationfunction(
            [column.iloc[parallel_index] for column in sorted_columns]
        )
        if result.min() >= threshold:
            break

    return result


def naive_algorithm(
    dataframe: pd.DataFrame, top_k: int, columns: list, aggregationfunction: callable
) -> pd.Series:
    chosen_columns = dataframe.drop(
        columns=dataframe.columns.difference(columns), inplace=False
    )
    aggregation_ranking = chosen_columns.aggregate(aggregationfunction, axis=1)
    aggregation_ranking.sort_values(ascending=False, inplace=True)
    return aggregation_ranking.head(top_k)


@st.cache_data
def load_data(file: str) -> pd.DataFrame:
    return pd.read_csv(f"./files/{file}", dtype="Int64")


def file_selected(file):
    btn_container = st.empty()
    btn_show_data = btn_container.button("Show data")
    df = load_data(file)
    if btn_show_data:
        st.dataframe(df, use_container_width=True)
        btn_container.button("Hide data")

    st.subheader("Select columns to sort by")
    selected_columns = st.multiselect(" ", df.keys())

    st.subheader("Select the number of top objects to find")
    top_k = st.number_input(" ", min_value=1, max_value=len(df.index), value=3)

    st.subheader("Select aggregation function")
    aggregate_functions = {
        "min": np.min,
        "max": np.max,
        "average": np.average,
        "sum": np.sum,
    }
    selected_agg_func = st.selectbox(" ", aggregate_functions.keys())

    if st.button(f"Find top-{top_k} objects"):
        result = threshold_algorithm(
            df, top_k, selected_columns, aggregate_functions[selected_agg_func]
        )
        display_df = df[selected_columns].loc[result.index].assign(aggregate=result)
        st.dataframe(display_df)
        # st.dataframe({"object ID": result.index, "Aggregate rank": result.values})
        st.balloons()


def main():
    data_files = os.listdir("./files")
    options = ["<no file selected>"]
    options.extend(data_files)

    st.set_page_config(page_title="BI-VWM - Projekt", page_icon=":sunglasses:")
    # st.title("BI-VWM - Projekt")
    st.title("Threshold top-k operator")
    st.subheader("Select a file to load")
    selected_file = st.selectbox(" ", options)

    if options.index(selected_file) != 0:
        file_selected(selected_file)


if __name__ == "__main__":
    main()
