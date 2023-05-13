import pandas as pd
import numpy as np
import os

def threshold_algorithm(dataframe: pd.DataFrame, top_k: int, columns: list, ascending: bool, aggregationfunction: callable):
    sorted_columns = []
    for column in columns:
        sorted_columns.append(dataframe[column].sort_values(ascending=ascending))
        
    result_columns = columns.copy()
    result_columns.append('aggregate')
    result_df = pd.DataFrame(columns=result_columns)
    parallel_index = 0
    while (len(result_df.index) < top_k):
        new_row = {}
        new_row_values = []
        current_object_id = sorted_columns[0].index.values[parallel_index]
        for column in sorted_columns:
            new_row_values.append(column[current_object_id])
            new_row[column.name] = column[current_object_id]
        new_row['aggregate'] = aggregationfunction(new_row_values)
        result_df.loc[current_object_id] = new_row
        parallel_index += 1
    print(result_df)


dataframe = pd.read_csv('./files/car_data_1.csv', dtype='Int64')
columns = ['rok_vyroby', 'najete_kilometry']
col = dataframe['rok_vyroby'].sort_values(ascending=True)
threshold_algorithm(dataframe, 3, ['rok_vyroby', 'najete_kilometry'], True, np.average)
 