import pandas as pd
import numpy as np
from google.colab import files
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, OneHotEncoder, OrdinalEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
from IPython.display import display, HTML

class PlottingMethods:
    """
    Handles granular chart generation returning HTML-wrapped figures 
    for flexible embedding in Google Colab.
    """
    def __init__(self):
        pass

    def display_image(self, result):
        """Helper method to render the HTML dictionary in Colab."""
        if isinstance(result, dict) and 'html' in result:
            display(HTML(result['html']))
        else:
            print("Error: Could not render image. Invalid format returned.")

    def plot_bar_chart(self, x, y, data, color=None, barmode='group'):
        """Generates an HTML-wrapped Bar Chart."""
        if x not in data.columns or y not in data.columns:
            return {'status': 'error', 'message': 'Columns not found in dataset.'}
            
        fig = px.bar(data, x=x, y=y, color=color, barmode=barmode, title=f"Bar Chart: {x} vs {y}")
        
        # Convert the Plotly figure to an HTML string
        html_string = fig.to_html(full_html=False, include_plotlyjs='cdn')
        return {'status': 'success', 'html': html_string}

    def plot_pie_chart(self, names, values, data, hole=0.0, title="Pie Chart"):
        """Generates an HTML-wrapped Pie or Donut Chart."""
        if names not in data.columns or values not in data.columns:
            return {'status': 'error', 'message': 'Columns not found in dataset.'}
            
        fig = px.pie(data, names=names, values=values, hole=hole, title=title)
        html_string = fig.to_html(full_html=False, include_plotlyjs='cdn')
        return {'status': 'success', 'html': html_string}

    def plot_histogram(self, x, data, title="Histogram"):
        """Generates an HTML-wrapped Histogram."""
        if x not in data.columns:
            return {'status': 'error', 'message': 'Column not found in dataset.'}
            
        fig = px.histogram(data, x=x, title=title)
        html_string = fig.to_html(full_html=False, include_plotlyjs='cdn')
        return {'status': 'success', 'html': html_string}


class DataInspector:
    """
    An end-to-end tool for CSV data ingestion, advanced cleaning,
    feature engineering preparation, and high-level statistical visualization.
    """

    def __init__(self):
        """Initializes the DataInspector with an empty DataFrame and a plotting engine."""
        self.df = None
        self.plotter = PlottingMethods()
    # ==========================================
    # STEP 1: INGESTION & SANITIZATION
    # ==========================================

    def upload_data(self):
        """
        Handles local file uploads in Google Colab.
        Reads the first uploaded CSV file into a pandas DataFrame and triggers sanitization.
        """
        print("Please upload your CSV file:")
        try:
            uploaded = files.upload()

            if not uploaded:
                print("No file was uploaded.")
                return

            # Grab the first uploaded file
            for filename in uploaded.keys():
                self.df = pd.read_csv(filename)
                print(f"\nSuccessfully loaded: {filename}")

                # Automatically sanitize data upon ingestion
                self._sanitize_data()
                break

        except Exception as e:
            print(f"An error occurred during file upload: {e}")

    def _sanitize_data(self):
        """
        Automatically recognizes and converts garbage strings into NaN values.
        Force-converts columns to numeric types if the conversion is valid.
        """
        if self.df is None or self.df.empty:
            print("Warning: DataFrame is empty or None. Cannot sanitize.")
            return

        # --- 1. Garbage String Handling ---
        # List of common null representations
        garbage_strings = ['?', 'n/a', 'N/A', 'na', 'NA', 'NULL', 'null', ' ', '']

        # Replace these exact strings with numpy's NaN
        self.df.replace(garbage_strings, np.nan, inplace=True)
        print("Sanitization: Garbage strings successfully replaced with NaN.")

        # --- 2. Auto-Type Correction ---
        converted_count = 0
        for col in self.df.columns:
            # pd.to_numeric with errors='coerce' forces invalid parsing to NaN
            converted_col = pd.to_numeric(self.df[col], errors='coerce')

            # If the entire column becomes NaN after conversion, it means it wasn't numeric to begin with
            # We only apply the conversion if it doesn't result in an entirely null column
            if not converted_col.isna().all():
                self.df[col] = converted_col
                converted_count += 1

        print(f"Sanitization: Auto-type correction completed. Converted {converted_count} columns to numeric types.")



    # ==========================================
    # STEP 2: STRUCTURAL ANALYSIS & CLEANING
    # ==========================================

    def data_summary(self):
        """Displays row/column counts, previews data, and shows numerical vs categorical breakdowns."""
        if self.df is None or self.df.empty:
            print("No data loaded. Please upload a dataset first.")
            return
            
        print(f"Dataset Shape: {self.df.shape[0]} Rows, {self.df.shape[1]} Columns\n")
        
        # Separate numerical and categorical columns
        num_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = self.df.select_dtypes(exclude=np.number).columns.tolist()
        
        print(f"Numerical Columns ({len(num_cols)}): {num_cols}")
        print(f"Categorical Columns ({len(cat_cols)}): {cat_cols}\n")
        
        print("First 20 Rows Preview:")
        # In Google Colab, 'display()' renders DataFrames beautifully
        display(self.df.head(20))

    def handle_missing_values(self, strategy='median', constant_value=None):
        """
        Imputes missing values.
        Supported strategies: 'mean', 'median', 'mode', or 'constant'.
        """
        if self.df is None or self.df.empty: return
            
        for col in self.df.columns:
            if self.df[col].isnull().sum() > 0:
                if strategy == 'constant' and constant_value is not None:
                    self.df[col].fillna(constant_value, inplace=True)
                elif pd.api.types.is_numeric_dtype(self.df[col]):
                    if strategy == 'mean':
                        self.df[col].fillna(self.df[col].mean(), inplace=True)
                    elif strategy == 'median':
                        self.df[col].fillna(self.df[col].median(), inplace=True)
                    elif strategy == 'mode':
                        self.df[col].fillna(self.df[col].mode()[0], inplace=True)
                else:
                    # For categorical columns, always default to mode (most frequent)
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
                    
        print(f"Missing values handled using the '{strategy}' strategy.")

    def remove_duplicates(self):
        """Prunes exact row matches from the dataset."""
        if self.df is None: return
            
        initial_rows = self.df.shape[0]
        self.df.drop_duplicates(inplace=True)
        final_rows = self.df.shape[0]
        
        print(f"Removed {initial_rows - final_rows} duplicate rows.")

    def delete_columns(self):
        """Interactively deletes columns based on comma-separated user input."""
        if self.df is None: return
        
        print(f"Current columns: {self.df.columns.tolist()}")
        user_input = input("Enter the columns to delete (comma-separated): ")
        
        cols_to_delete = [col.strip() for col in user_input.split(',')]
        valid_cols = [col for col in cols_to_delete if col in self.df.columns]
        
        if valid_cols:
            self.df.drop(columns=valid_cols, inplace=True)
            print(f"Successfully deleted columns: {valid_cols}")
        else:
            print("No valid columns found to delete.")

    def delete_rows(self):
        """Interactively deletes rows based on comma-separated index input."""
        if self.df is None: return
        
        user_input = input("Enter the row indices to delete (comma-separated): ")
        
        try:
            rows_to_delete = [int(idx.strip()) for idx in user_input.split(',')]
            valid_rows = [idx for idx in rows_to_delete if idx in self.df.index]
            
            if valid_rows:
                self.df.drop(index=valid_rows, inplace=True)
                print(f"Successfully deleted rows at indices: {valid_rows}")
            else:
                print("No valid row indices found to delete.")
        except ValueError:
            print("Invalid input. Please enter numbers only.")

    def handle_outliers(self, columns=None, find_and_delete=False):
        """
        Detects outliers using the IQR method. 
        If find_and_delete is True, it removes those rows. Otherwise, it just flags them.
        """
        if self.df is None: return
        
        # Default to all numeric columns if none are specified
        if columns is None:
            columns = self.df.select_dtypes(include=np.number).columns.tolist()
            
        total_outliers_removed = 0
            
        for col in columns:
            if col not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[col]):
                continue 
                
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            
            if not outliers.empty:
                print(f"Column '{col}': Found {len(outliers)} outliers.")
                
                if find_and_delete:
                    # Filter the dataframe to keep only rows within bounds
                    self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
                    total_outliers_removed += len(outliers)
                    
        if find_and_delete:
            print(f"Total outlier rows removed across selected columns: {total_outliers_removed}")
    # ==========================================
    # STEP 3: FEATURE ENGINEERING PREPARATION
    # ==========================================

    def extract_normalized_numeric_data(self, method='standard'):
        """
        Scales numeric data. 
        Supported methods: 'minmax', 'standard' (Z-score), 'robust' (IQR-based).
        """
        if self.df is None or self.df.empty: return None
        
        num_cols = self.df.select_dtypes(include=np.number).columns
        if len(num_cols) == 0: 
            print("No numeric columns to scale.")
            return pd.DataFrame()
        
        num_df = self.df[num_cols].copy()
        
        if method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            print("Invalid method. Choose 'minmax', 'standard', or 'robust'.")
            return pd.DataFrame()
            
        scaled_data = scaler.fit_transform(num_df)
        scaled_df = pd.DataFrame(scaled_data, columns=num_cols, index=self.df.index)
        
        print(f"Numeric data successfully scaled using '{method}' method.")
        return scaled_df

    def extract_normalized_categorical_data(self, method='onehot'):
        """
        Encodes categorical data.
        Supported methods: 'onehot', 'ordinal', 'uniform' (scaled 0-1).
        """
        if self.df is None or self.df.empty: return None
        
        cat_cols = self.df.select_dtypes(exclude=np.number).columns
        if len(cat_cols) == 0: 
            print("No categorical columns to encode.")
            return pd.DataFrame()
        
        cat_df = self.df[cat_cols].copy()
        
        if method == 'onehot':
            # sparse_output=False ensures we get a dense array back
            encoder = OneHotEncoder(sparse_output=False, drop='first') 
            encoded_data = encoder.fit_transform(cat_df)
            cols = encoder.get_feature_names_out(cat_cols)
            encoded_df = pd.DataFrame(encoded_data, columns=cols, index=self.df.index)
            
        elif method == 'ordinal':
            encoder = OrdinalEncoder()
            encoded_data = encoder.fit_transform(cat_df)
            encoded_df = pd.DataFrame(encoded_data, columns=cat_cols, index=self.df.index)
            
        elif method == 'uniform':
            # Uniform encoding: Ordinal encoding followed by MinMax scaling (0-1)
            encoder = OrdinalEncoder()
            encoded_data = encoder.fit_transform(cat_df)
            scaler = MinMaxScaler()
            uniform_data = scaler.fit_transform(encoded_data)
            encoded_df = pd.DataFrame(uniform_data, columns=cat_cols, index=self.df.index)
            
        else:
            print("Invalid method. Choose 'onehot', 'ordinal', or 'uniform'.")
            return pd.DataFrame()
            
        print(f"Categorical data successfully encoded using '{method}' method.")
        return encoded_df

    def create_normalized_data_df(self):
        """
        Creates a unified DataFrame containing original numeric data 
        alongside encoded categorical data (using one-hot encoding).
        """
        if self.df is None or self.df.empty: return None
        
        # Get original numeric data
        num_df = self.df.select_dtypes(include=np.number).copy()
        
        # Get encoded categorical data
        encoded_cat_df = self.extract_normalized_categorical_data(method='onehot')
        
        if encoded_cat_df is not None and not encoded_cat_df.empty:
            unified_df = pd.concat([num_df, encoded_cat_df], axis=1)
            print("Unified DataFrame created successfully.")
            return unified_df
            
        print("Unified DataFrame created (only numeric data found).")
        return num_df
    # ==========================================
    # STEP 4: ADVANCED INTERACTIVE VISUALIZATION
    # ==========================================

    def plot_numerical(self, column_names=None):
        """Generates a 3-panel subplot for numeric columns: Box, Scatter, and Histogram."""
        if self.df is None or self.df.empty: return
        
        if column_names is None:
            column_names = self.df.select_dtypes(include=np.number).columns.tolist()
            
        for col in column_names:
            if col not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            
            # Create a 1x3 subplot grid
            fig = make_subplots(rows=1, cols=3, subplot_titles=("Box Plot", "Index Scatter", "Histogram"))
            
            # 1. Horizontal Box Plot (could also be Violin by changing go.Box to go.Violin)
            fig.add_trace(go.Box(x=self.df[col], name=col, orientation='h'), row=1, col=1)
            
            # 2. Scatter Plot (Index vs Value)
            fig.add_trace(go.Scatter(x=self.df.index, y=self.df[col], mode='markers', name=col), row=1, col=2)
            
            # 3. Histogram
            fig.add_trace(go.Histogram(x=self.df[col], name=col), row=1, col=3)
            
            fig.update_layout(title_text=f"Univariate Analysis: {col}", showlegend=False, height=400)
            fig.show()

    def plot_categorical(self, column_names=None):
        """Creates bar charts displaying raw counts and percentage labels for categorical data."""
        if self.df is None or self.df.empty: return
        
        if column_names is None:
            column_names = self.df.select_dtypes(exclude=np.number).columns.tolist()
            
        for col in column_names:
            if col not in self.df.columns: continue
            
            # Calculate counts and percentages
            counts = self.df[col].value_counts().reset_index()
            counts.columns = [col, 'Count']
            counts['Percentage'] = (counts['Count'] / counts['Count'].sum() * 100).round(1)
            
            # Build chart
            fig = px.bar(counts, x=col, y='Count', text='Percentage', 
                         title=f"Categorical Frequency: {col}",
                         color=col)
            
            fig.update_traces(texttemplate='%{text}%', textposition='outside')
            fig.update_layout(height=400)
            fig.show()

    def plot_relationship(self, col1, col2):
        """
        Smart Relationship Plotter:
        - Num vs Num: Scatter with OLS Trendline
        - Cat vs Num: Box plot with all data points
        - Cat vs Cat: Grouped Bar chart
        """
        if self.df is None or self.df.empty: return
        
        if col1 not in self.df.columns or col2 not in self.df.columns:
            print("Error: One or both columns not found in dataset.")
            return
            
        is_num1 = pd.api.types.is_numeric_dtype(self.df[col1])
        is_num2 = pd.api.types.is_numeric_dtype(self.df[col2])
        
        # Num vs Num -> Scatter + OLS
        if is_num1 and is_num2:
            fig = px.scatter(self.df, x=col1, y=col2, trendline="ols", 
                             title=f"Relationship (Num-Num): {col1} vs {col2}")
            
        # Cat vs Cat -> Grouped Bar
        elif not is_num1 and not is_num2:
            fig = px.histogram(self.df, x=col1, color=col2, barmode='group', 
                               title=f"Relationship (Cat-Cat): {col1} vs {col2}")
            
        # Cat vs Num -> Box plot with points
        else:
            cat_col = col1 if not is_num1 else col2
            num_col = col2 if not is_num1 else col1
            fig = px.box(self.df, x=cat_col, y=num_col, points="all", color=cat_col,
                         title=f"Relationship (Cat-Num): {cat_col} vs {num_col}")
            
        fig.show()
    # ==========================================
    # STEP 5: DEEP STATISTICAL INSIGHTS
    # ==========================================

    def plot_all_associations_heatmap(self):
        """
        Generates a unified heatmap for all data types:
        - Numeric-Numeric: Pearson's r
        - Categorical-Categorical: Cramér's V
        - Mixed (Num-Cat): Correlation Ratio (Eta)
        """
        if self.df is None or self.df.empty: return
        
        print("Calculating complex statistical associations... This might take a moment.")
        
        # Drop NaNs temporarily just for the mathematical calculations
        df_clean = self.df.dropna() 
        cols = df_clean.columns
        n = len(cols)
        
        # Create an empty matrix to hold our correlation scores
        corr_matrix = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)
        
        # --- Helper Function: Cramér's V ---
        def cramers_v(x, y):
            confusion_matrix = pd.crosstab(x, y)
            chi2 = stats.chi2_contingency(confusion_matrix)[0]
            n_total = confusion_matrix.sum().sum()
            phi2 = chi2 / n_total
            r, k = confusion_matrix.shape
            # Apply bias correction
            phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n_total-1))    
            rcorr = r - ((r-1)**2)/(n_total-1)
            kcorr = k - ((k-1)**2)/(n_total-1)
            if min((kcorr-1), (rcorr-1)) == 0: return 0
            return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))
            
        # --- Helper Function: Correlation Ratio (Eta) ---
        def correlation_ratio(categories, measurements):
            fcat, _ = pd.factorize(categories)
            cat_num = np.max(fcat) + 1
            y_avg_array = np.zeros(cat_num)
            n_array = np.zeros(cat_num)
            
            for i in range(0, cat_num):
                cat_measures = measurements.iloc[np.argwhere(fcat == i).flatten()]
                n_array[i] = len(cat_measures)
                y_avg_array[i] = np.average(cat_measures)
                
            y_total_avg = np.sum(np.multiply(y_avg_array, n_array)) / np.sum(n_array)
            numerator = np.sum(np.multiply(n_array, np.power(np.subtract(y_avg_array, y_total_avg), 2)))
            denominator = np.sum(np.power(np.subtract(measurements, y_total_avg), 2))
            
            if numerator == 0 or denominator == 0: return 0.0
            return np.sqrt(numerator / denominator)

        # --- Matrix Calculation Loop ---
        for col1 in cols:
            for col2 in cols:
                if col1 == col2:
                    corr_matrix.loc[col1, col2] = 1.0
                    continue
                    
                is_num1 = pd.api.types.is_numeric_dtype(df_clean[col1])
                is_num2 = pd.api.types.is_numeric_dtype(df_clean[col2])
                
                try:
                    if is_num1 and is_num2:
                        # Pearson (Taking absolute value so scale is 0 to 1 like the others)
                        corr, _ = stats.pearsonr(df_clean[col1], df_clean[col2])
                        corr_matrix.loc[col1, col2] = abs(corr) 
                        
                    elif not is_num1 and not is_num2:
                        # Cramér's V
                        corr_matrix.loc[col1, col2] = cramers_v(df_clean[col1], df_clean[col2])
                        
                    else:
                        # Mixed (Eta)
                        if is_num1:
                            corr_matrix.loc[col1, col2] = correlation_ratio(df_clean[col2], df_clean[col1])
                        else:
                            corr_matrix.loc[col1, col2] = correlation_ratio(df_clean[col1], df_clean[col2])
                except Exception:
                    corr_matrix.loc[col1, col2] = 0.0 # Fallback in case of zero variance

        # --- Plot the Matrix ---
        fig = px.imshow(
            corr_matrix, 
            text_auto=".2f", 
            color_continuous_scale="Blues",
            title="Unified Association Heatmap (Pearson / Cramér's V / Eta)",
            labels=dict(color="Association Strength (0-1)")
        )
        fig.update_layout(width=800, height=800)
        fig.show()