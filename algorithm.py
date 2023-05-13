import pandas as pd
import numpy as np
import os

def threshold_algorithm(dataframe: pd.DataFrame, top_k: int, columns: list, ascending: bool, aggregationfunction: callable):
    sorted_columns = []
    for column in columns:
        sorted_columns.append(dataframe[column].sort_values(ascending=ascending))

    result = pd.Series(name='aggregate', dtype='float64')
    parallel_index = 0
    while (True):
        object_ids = [column.index.values[parallel_index] for column in sorted_columns]
        for id in object_ids:
            if id in result.index:
                continue
            object_attributes = [column[id] for column in sorted_columns]
            result.loc[id] = aggregationfunction(object_attributes)
        parallel_index += 1
        if (len(result.index) < top_k):
            continue
        while (len(result.index) > top_k):
            result.drop(result.idxmin(), inplace=True)
        threshold = aggregationfunction([column.iloc[parallel_index] for column in sorted_columns])
        if (result.min() >= threshold):
            break
        
    print(result)


dataframe = pd.read_csv('./files/car_data_1.csv', dtype='Int64')
columns = ['rok_vyroby', 'najete_kilometry']
col = dataframe['rok_vyroby'].sort_values(ascending=False)
threshold_algorithm(dataframe, 12, ['rok_vyroby', 'najete_kilometry'], False, np.min)
 