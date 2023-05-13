import pandas as pd
import numpy as np


def naive_algorithm(
    dataframe: pd.DataFrame,
    top_k: int,
    columns: list,
    ascending: bool,
    aggregationfunction: callable,
):
    chosen_columns = dataframe.drop(
        columns=dataframe.columns.difference(columns), inplace=False
    )
    aggregation_ranking = chosen_columns.aggregate(aggregationfunction, axis=1)
    aggregation_ranking.sort_values(ascending=ascending, inplace=True)
    print(aggregation_ranking.head(top_k))


dataframe = pd.read_csv("./files/MOCK_DATA.csv", dtype="Int64")
columns = ["rok_vyroby", "najete_kilometry", "cena"]
naive_algorithm(dataframe, 10, ["rok_vyroby", "najete_kilometry"], False, np.min)
