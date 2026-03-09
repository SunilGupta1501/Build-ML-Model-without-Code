import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error, explained_variance_score,
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
import time

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier



class MLModels:
    def __init__(self, df, features, target, task='regression', test_size=0.2, random_state=42):
        self.df = df.copy()
        self.features = features
        self.target = target
        self.task = task.lower()
        if self.task not in ['regression', 'classification']:
            raise ValueError("Task must be 'regression' or 'classification'")
        self.test_size = test_size
        self.random_state = random_state

        self.numeric_cols = []
        self.categorical_cols = []
        self.results_df = None
        self.trained_models = {}

        # Define models
        if self.task == 'regression':
            self.models = {
                "Linear Regression": LinearRegression(),
                "Ridge": Ridge(alpha=1.0),
                "Lasso": Lasso(alpha=0.1),
                "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
                "Decision Tree": DecisionTreeRegressor(random_state=random_state),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=random_state),
                "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=random_state),
                "SVR": SVR(kernel='rbf', C=1.0, epsilon=0.1),
                "KNN": KNeighborsRegressor(n_neighbors=5)
            }
        else:
            self.models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(random_state=random_state),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
                "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=random_state),
                "SVC": SVC(kernel='rbf', C=1.0, probability=True),
                "KNN": KNeighborsClassifier(n_neighbors=5)
            }

        self._preprocess()

    def _preprocess(self):
        df = self.df
        self.numeric_cols = df[self.features].select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_cols = df[self.features].select_dtypes(include=['object', 'category']).columns.tolist()
        if self.task == "regression":
            df[self.target] =  df[self.target]
        else:  # classification
            df[self.target] = df[self.target].astype("category").cat.codes
            unique_values = df[self.target].nunique()

            # Binary classification
            if unique_values == 2:
                df[self.target] = df[self.target].astype(int)

            # Multiclass classification
            elif unique_values > 2:
                df[self.target] = df[self.target].astype("category").cat.codes

            else:
                raise ValueError(
                    "Target column must contain at least two classes for classification.")
                
    
        # If target is categorical/object → encode
        if df[self.target].dtype == "object" or str(df[self.target].dtype) == "category":
            df[self.target] = df[self.target].astype("category").cat.codes

        # If target is numeric
        else:
            unique_values = df[self.target].nunique()

            # Binary classification (0/1 or two unique values)
            if unique_values == 2:
                df[self.target] = df[self.target].astype(int)

            # Multiclass classification
            elif unique_values > 2:
                df[self.target] = df[self.target].astype("category").cat.codes

            else:
                raise ValueError("Target column must contain at least two classes for classification.")
            

            if self.numeric_cols:
                df[self.numeric_cols] = df[self.numeric_cols].fillna(df[self.numeric_cols].median())
            if self.categorical_cols:
                df[self.categorical_cols] = df[self.categorical_cols].fillna(df[self.categorical_cols].mode().iloc[0])

        df_encoded = pd.get_dummies(df[self.features], columns=self.categorical_cols, drop_first=True)

        X_train, X_test, y_train, y_test = train_test_split(
            df_encoded, df[self.target], test_size=self.test_size, random_state=self.random_state
        )

        scaler = StandardScaler()
        if self.numeric_cols:
            X_train[self.numeric_cols] = scaler.fit_transform(X_train[self.numeric_cols])
            X_test[self.numeric_cols] = scaler.transform(X_test[self.numeric_cols])

        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test

    def run_models(self):
        results = []
        for name, model in self.models.items():
            start = pd.Timestamp.now()

            model.fit(self.X_train, self.y_train.values.ravel())
            y_pred = model.predict(self.X_test)

            end = pd.Timestamp.now()
            
            runtime = (end - start).total_seconds()

            if self.task == 'regression':
                rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
                r2 = r2_score(self.y_test, y_pred)
                mae = mean_absolute_error(self.y_test, y_pred)
                mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
                evs = explained_variance_score(self.y_test, y_pred)
                results.append({
                    "Model": name, "RMSE": rmse, "R2": r2, "MAE": mae, "MAPE": mape, "Explained Var": evs, "runtime": runtime
                })
            else:
                acc = accuracy_score(self.y_test, y_pred)
                f1 = f1_score(self.y_test, y_pred, average='weighted')
                prec = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                rec = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                try:
                    roc = roc_auc_score(self.y_test, model.predict_proba(self.X_test), multi_class='ovr')
                except:
                    roc = np.nan
                results.append({
                    "Model": name, "Accuracy": acc, "F1 Score": f1, "Precision": prec, "Recall": rec, "ROC AUC": roc, "runtime": runtime
                })

            self.trained_models[name] = model

        self.results_df = pd.DataFrame(results)
        if self.task == 'regression':
            self.results_df = self.results_df.sort_values(by="RMSE").reset_index(drop=True)
        else:
            self.results_df = self.results_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
        return self.results_df

    def get_model(self, model_name):
        if self.trained_models.get(model_name):
            return self.trained_models[model_name]
        else:
            raise ValueError(f"Model '{model_name}' not trained yet or does not exist.")

    def save_model(self, model_name, filename=None):
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained yet.")
        model = self.trained_models[model_name]
        if filename is None:
            filename = f"{model_name.replace(' ', '_')}.joblib"
        joblib.dump(model, filename)
        return filename

    def summary(self, model_name):
        if self.results_df is None or model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained yet.")

        model = self.trained_models[model_name]

        if self.task == 'regression':
            y_pred = model.predict(self.X_test)
            summary_dict = {
                "Model": model_name,
                "RMSE": np.sqrt(mean_squared_error(self.y_test, y_pred)),
                "R2": r2_score(self.y_test, y_pred),
                "MAE": mean_absolute_error(self.y_test, y_pred),
                "MAPE": np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100,
                "Explained Variance": explained_variance_score(self.y_test, y_pred)
            }
            if model_name in ["Linear Regression", "Ridge", "Lasso", "ElasticNet"]:
                summary_dict["Coefficients"] = dict(zip(self.X_train.columns, model.coef_))
                summary_dict["Intercept"] = model.intercept_
            elif model_name in ["Decision Tree", "Random Forest", "Gradient Boosting"]:
                summary_dict["Feature Importances"] = dict(zip(self.X_train.columns, model.feature_importances_))
        else:
            y_pred = model.predict(self.X_test)
            summary_dict = {
                "Model": model_name,
                "Accuracy": accuracy_score(self.y_test, y_pred),
                "F1 Score": f1_score(self.y_test, y_pred, average='weighted'),
                "Precision": precision_score(self.y_test, y_pred, average='weighted', zero_division=0),
                "Recall": recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            }
            try:
                summary_dict["ROC AUC"] = roc_auc_score(self.y_test, model.predict_proba(self.X_test), multi_class='ovr')
            except:
                summary_dict["ROC AUC"] = np.nan
            if model_name in ["Decision Tree", "Random Forest", "Gradient Boosting"]:
                summary_dict["Feature Importances"] = dict(zip(self.X_train.columns, model.feature_importances_))

        return summary_dict


