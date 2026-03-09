import pandas as pd
import streamlit as st

class file_uploder:

    def __init__(self, uploaded_file):
        self.uploaded_file = uploaded_file
        self.df = None

    def load_file(self):

        if self.uploaded_file is not None:
            file_name = self.uploaded_file.name.lower()

            try:
                if file_name.endswith(".csv"):
                    self.df = pd.read_csv(self.uploaded_file)

                elif file_name.endswith(".txt"):
                    self.df = pd.read_csv(self.uploaded_file, sep=None, engine="python")

                elif file_name.endswith(".xls"):
                    self.df = pd.read_excel(self.uploaded_file, engine="xlrd")

                elif file_name.endswith(".xlsx"):
                    self.df = pd.read_excel(self.uploaded_file, engine="openpyxl")
                else:
                     raise ValueError("Unsupported file format")
                
                return self.df
            except Exception as e:
                raise RuntimeError(f"Error reading file: {e}")

#file = open("C:\\Users\\gsuni\\Downloads\\100_Unique_QA_Dataset.csv", "rb")
#uploader = file_uploder(file)
#df = uploader.load_file()
#print(df.head)

#st.title("File Upload Demo")
"""
# File uploader widget
uploaded_file = st.file_uploader(
    "Upload CSV, TXT, XLS or XLSX file", 
    type=["csv", "txt", "xls", "xlsx"]
)

if uploaded_file is not None:
    try:
        uploader = file_uploder(uploaded_file)
        df = uploader.load_file()

        st.success("File loaded successfully!")
        st.dataframe(df)  # Display dataframe in Streamlit

    except Exception as e:
        st.error(f"Error: {e}")

"""