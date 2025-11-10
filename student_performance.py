import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Title of the app
st.title('Exploratory Data Analysis with Streamlit')

# File uploader
uploaded_file = st.file_uploader("Upload CSV file here", type="csv")

if uploaded_file is not None:
    # 1. Load the data
    df = pd.read_csv(uploaded_file, delimiter=';')

    # 2. Basic Data Exploration - Check the first few rows of the dataset 
    # to get an initial sense of the data's structure.
    st.subheader('Data Preview')
    st.write(df.head())

    # 3. Data Summary - Generate descriptive statistics for the data, including mean, median, 
    # standard deviation, and quartiles, to understand the central tendency and spread of the data.
    st.subheader('Summary Statistics')
    st.write(df.describe())

    #4. Data Information - check the data types of each column, 
    # the number of non-null values, and memory usage.
    st.subheader('Data Info')
    buffer = io.StringIO()
    df.info(buf=buffer) #writes the DataFrame's information to the buffer.
    s = buffer.getvalue()
    st.text(s) #displays the string content in Streamlit.

    # 5. Handling Missing Data - identify and handle missing values using techniques 
    # like imputation or removal.
    st.subheader('Missing Values')
    st.write(df.isnull().sum())
    
    # Only fill missing values for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mean())

    # 6. Data Visualization - Create visualizations to explore data distributions, relationships, and patterns.
    # Plot histograms for each numerical feature
    st.subheader('Histograms')
    num_cols = df.select_dtypes(include=[np.number]).columns
    cols_list = list(num_cols)
    for i in range(0, len(cols_list), 2):
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            df[cols_list[i]].hist(ax=ax, bins=20)
            ax.set_title(f'Histogram of {cols_list[i]}')
            st.pyplot(fig)
        if i + 1 < len(cols_list):
            with col2:
                fig, ax = plt.subplots()
                df[cols_list[i+1]].hist(ax=ax, bins=20)
                ax.set_title(f'Histogram of {cols_list[i+1]}')
                st.pyplot(fig)

    # Plot density plots
    st.subheader('Density Plots')
    cols_list = list(num_cols)
    for i in range(0, len(cols_list), 2):
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            sns.kdeplot(df[cols_list[i]], ax=ax, fill=True)
            ax.set_title(f'Density Plot of {cols_list[i]}')
            st.pyplot(fig)
        if i + 1 < len(cols_list):
            with col2:
                fig, ax = plt.subplots()
                sns.kdeplot(df[cols_list[i+1]], ax=ax, fill=True)
                ax.set_title(f'Density Plot of {cols_list[i+1]}')
                st.pyplot(fig)

  

    # Assuming df is your DataFrame
    num_cols = df.select_dtypes(include=['number']).columns  # Only numeric columns

    st.subheader('Box and Whisker Plots')

    valid_cols = []
    for col in num_cols:
        try:
            # Ensure that the column is numeric and doesn't contain lists/arrays
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].apply(lambda x: isinstance(x, (int, float))).all():
                valid_cols.append(col)
            else:
                st.write(f"Skipping column {col} as it doesn't contain simple numeric data.")
        except ValueError as e:
            st.write(f"Error plotting column {col}: {e}")
    
    for i in range(0, len(valid_cols), 2):
        col1, col2 = st.columns(2)
        with col1:
            try:
                fig, ax = plt.subplots()
                sns.boxplot(x=df[valid_cols[i]], ax=ax)
                ax.set_title(f'Box and Whisker Plot of {valid_cols[i]}')
                st.pyplot(fig)
            except Exception as e:
                st.write(f"Error plotting column {valid_cols[i]}: {e}")
        if i + 1 < len(valid_cols):
            with col2:
                try:
                    fig, ax = plt.subplots()
                    sns.boxplot(x=df[valid_cols[i+1]], ax=ax)
                    ax.set_title(f'Box and Whisker Plot of {valid_cols[i+1]}')
                    st.pyplot(fig)
                except Exception as e:
                    st.write(f"Error plotting column {valid_cols[i+1]}: {e}")


    # Plot correlations heatmap
    st.subheader('Correlation Heatmap')
    try:
        # Select only numeric columns for correlation
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            st.write('No numeric columns found for correlation analysis.')
        elif len(numeric_df.columns) < 2:
            st.write('Need at least 2 numeric columns for correlation analysis.')
        else:
            # Calculate correlation matrix
            corr = numeric_df.corr()
            
            # Check if correlation matrix is valid
            if corr.isnull().all().all():
                st.write('Unable to calculate correlations. Data may contain only constant values.')
            else:
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, 
                           center=0, square=True, linewidths=0.5)
                ax.set_title('Correlation Heatmap')
                plt.tight_layout()
                st.pyplot(fig)
                
    except Exception as e:
        st.write(f'Error creating correlation heatmap: {e}')
        st.write('Skipping correlation heatmap.')


    # Scatter Plot
    st.subheader('Scatter Plots')
    num_cols = df.select_dtypes(include=[np.number]).columns

    # Create scatter plots for all pairs of numerical features
    scatter_pairs = []
    for i, col1 in enumerate(num_cols):
        for col2 in num_cols[i+1:]:
            scatter_pairs.append((col1, col2))
    
    for i in range(0, len(scatter_pairs), 2):
        col1, col2 = st.columns(2)
        with col1:
            pair = scatter_pairs[i]
            fig, ax = plt.subplots()
            ax.scatter(df[pair[0]], df[pair[1]])
            ax.set_xlabel(pair[0])
            ax.set_ylabel(pair[1])
            ax.set_title(f'Scatter Plot of {pair[0]} vs {pair[1]}')
            st.pyplot(fig)
        if i + 1 < len(scatter_pairs):
            with col2:
                pair = scatter_pairs[i+1]
                fig, ax = plt.subplots()
                ax.scatter(df[pair[0]], df[pair[1]])
                ax.set_xlabel(pair[0])
                ax.set_ylabel(pair[1])
                ax.set_title(f'Scatter Plot of {pair[0]} vs {pair[1]}')
                st.pyplot(fig)


    # 7. Identifying and Handling Outliers
    st.subheader('Outlier Detection')

    # Z-Score method
    st.subheader('Outlier Detection using Z-Score')
    numeric_data = df.select_dtypes(include=[np.number])
    
    # Check for infinite or NaN values and handle them
    if numeric_data.isnull().any().any() or np.isinf(numeric_data).any().any():
        st.write('Warning: Data contains NaN or infinite values. Cleaning data first...')
        numeric_data = numeric_data.replace([np.inf, -np.inf], np.nan)
        numeric_data = numeric_data.fillna(numeric_data.mean())
    
    try:
        z_scores = np.abs(stats.zscore(numeric_data))
        outliers_zscore = (z_scores > 3).sum(axis=0)
        st.write('Number of outliers detected using Z-Score:')
        st.write(outliers_zscore)
    except Exception as e:
        st.write(f'Error calculating z-scores: {e}')
        st.write('Skipping z-score outlier detection.')

    
    # Handling Outliers
    st.subheader('Handling Outliers')

    # Remove outliers
    st.write('Removing Outliers...')
    df_no_outliers = df.copy()
    try:
        df_no_outliers = df_no_outliers[~((z_scores > 3).any(axis=1))]
    except NameError:
        st.write('Z-scores not available, skipping outlier removal.')
        df_no_outliers = df.copy()

    st.write('Data shape before removing outliers:', df.shape)
    st.write('Data shape after removing outliers:', df_no_outliers.shape)

    # Transforming Data (example: log transformation)
    st.write('Applying log transformation...')
    df_transformed = df.copy()
    num_cols = df_transformed.select_dtypes(include=[np.number]).columns
    
    for col in num_cols:
        try:
            # Check if column has negative values
            if (df_transformed[col] < 0).any():
                st.write(f'Warning: Column {col} contains negative values. Shifting values before log transformation.')
                # Shift values to make them positive
                min_val = df_transformed[col].min()
                if min_val <= 0:
                    df_transformed[col] = df_transformed[col] - min_val + 1
            
            # Apply log transformation
            df_transformed[col] = np.log1p(df_transformed[col])
        except Exception as e:
            st.write(f'Error transforming column {col}: {e}')
            st.write(f'Skipping transformation for column {col}')
    
    st.write('Data after log transformation:')
    st.write(df_transformed.head())

    # Winsorizing
    st.write('Winsorizing...')
    from scipy.stats.mstats import winsorize
    df_winsorized = df.copy()
    
    for col in num_cols:
        try:
            # Check if column has enough data for winsorizing
            if len(df_winsorized[col].dropna()) < 10:
                st.write(f'Warning: Column {col} has insufficient data for winsorizing. Skipping.')
                continue
                
            # Check for infinite values
            if np.isinf(df_winsorized[col]).any():
                st.write(f'Warning: Column {col} contains infinite values. Cleaning before winsorizing.')
                df_winsorized[col] = df_winsorized[col].replace([np.inf, -np.inf], np.nan)
                df_winsorized[col] = df_winsorized[col].fillna(df_winsorized[col].mean())
            
            # Apply winsorizing
            df_winsorized[col] = winsorize(df_winsorized[col], limits=[0.05, 0.05])
        except Exception as e:
            st.write(f'Error winsorizing column {col}: {e}')
            st.write(f'Skipping winsorizing for column {col}')
    
    st.write('Data after winsorizing:')
    st.write(df_winsorized.head())



    # 3. Data Summary - Generate descriptive statistics for the data, including mean, median, 
    # standard deviation, and quartiles, to understand the central tendency and spread of the data.
    st.subheader('Summary Statistics')
    st.write(df_winsorized.describe())

    #4. Data Information - check the data types of each column, 
    # the number of non-null values, and memory usage.
    st.subheader('Data Info')
    buffer = io.StringIO()
    df_winsorized.info(buf=buffer) #writes the DataFrame's information to the buffer.
    s = buffer.getvalue()
    st.text(s) #displays the string content in Streamlit.