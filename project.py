import streamlit as st
import os
import pandas as pd

def function1(file):
    btn_container = st.empty()
    btn_show_data = btn_container.button('Show data')
        
    dataframe = pd.read_csv(f'./files/{file}', dtype='Int64')
    sorted_columns = {}
    for i in dataframe.columns:
        sorted_columns[dataframe[i].name] = dataframe[i].sort_values()
    
    if btn_show_data:
        st.write(dataframe)
        btn_container.button('Hide data')
    
    show_sorted = st.multiselect('Sort by column:', dataframe.keys())
    for column in show_sorted:
        st.write(sorted_columns[column])



data_files = os.listdir("./files")
options = ['<select file>']
options.extend(data_files)

selected_file = st.selectbox(' ', options)


if options.index(selected_file) == 0:
    st.write('no file selected, please select a file')
else:
    function1(selected_file)