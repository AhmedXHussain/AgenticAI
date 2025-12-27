import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for speed (must be before pyplot import)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from sklearn.ensemble import IsolationForest
from scipy import stats
import numpy as np

def generate_visuals(df):
    """
    Professional-grade deterministic visualization generator.
    Uses smart logic to create diverse, publication-ready charts without LLM calls.
    OPTIMIZED: No AI calls = 2+ seconds saved.
    """

    print("🎨 Generating professional visualizations using smart deterministic logic...")

    # Ensure output folder
    os.makedirs("Results/visualization", exist_ok=True)

    # Clean column names
    df.columns = df.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()

    # Identify column types
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    # Check for date columns
    date_cols = [col for col in df.columns if any(term in col.lower() for term in ['date', 'time', 'year', 'month', 'day'])]

    # Universal aesthetic improvements - Professional look
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (8, 5)
    })

    vis_count = 0

    # SMART DETERMINISTIC LOGIC: Generate charts based on data structure
    
    # 1. HEATMAP: If numeric cols > 1
    if len(numeric_cols) > 1:
        try:
            plt.figure(figsize=(10, 8))
            corr = df[numeric_cols[:15]].corr()  # Limit to 15 for readability
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0, 
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
            plt.title('Correlation Heatmap: Feature Relationships', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig("Results/visualization/ai_visual_1.png", dpi=96, format='png', bbox_inches='tight')
            plt.close()
            vis_count += 1
            print("✅ Saved: ai_visual_1.png (Heatmap)")
        except Exception as e:
            print(f"⚠️ Heatmap generation failed: {e}")

    # 2. TIME SERIES: If date column exists
    if date_cols and len(numeric_cols) > 0:
        try:
            df_temp = df.copy()
            df_temp[date_cols[0]] = pd.to_datetime(df_temp[date_cols[0]], errors='coerce')
            df_temp = df_temp.dropna(subset=[date_cols[0]])
            if len(df_temp) > 0:
                plt.figure(figsize=(10, 6))
                # Sort by date
                df_temp = df_temp.sort_values(date_cols[0])
                # Plot top 3 numeric columns
                for col in numeric_cols[:3]:
                    plt.plot(df_temp[date_cols[0]], df_temp[col], label=col, marker='o', markersize=2, linewidth=1.5)
                plt.xlabel(date_cols[0].capitalize())
                plt.ylabel('Value')
                plt.title('Time Series Analysis: Trends Over Time', fontsize=14, fontweight='bold')
                plt.legend()
                plt.xticks(rotation=45)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig("Results/visualization/ai_visual_2.png", dpi=96, format='png', bbox_inches='tight')
                plt.close()
                vis_count += 1
                print("✅ Saved: ai_visual_2.png (Time Series)")
        except Exception as e:
            print(f"⚠️ Time series generation failed: {e}")

    # 3. BAR CHART: If category column exists (Top 10)
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        try:
            cat_col = categorical_cols[0]
            num_col = numeric_cols[0]
            df_grouped = df.groupby(cat_col)[num_col].sum().sort_values(ascending=False).head(10)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x=df_grouped.index, y=df_grouped.values, palette="viridis")
            plt.title(f'{num_col.capitalize()} by {cat_col.capitalize()} (Top 10)', fontsize=14, fontweight='bold')
            plt.xlabel(cat_col.capitalize())
            plt.ylabel(num_col.capitalize())
            plt.xticks(rotation=45, ha='right')
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig("Results/visualization/ai_visual_3.png", dpi=96, format='png', bbox_inches='tight')
            plt.close()
            vis_count += 1
            print("✅ Saved: ai_visual_3.png (Bar Chart)")
        except Exception as e:
            print(f"⚠️ Bar chart generation failed: {e}")

    # 4. HISTOGRAM: If numeric column exists
    if len(numeric_cols) > 0:
        try:
            plt.figure(figsize=(10, 6))
            # Plot distribution of first numeric column
            data = df[numeric_cols[0]].dropna()
            sns.histplot(data, bins=30, kde=True, color='steelblue', alpha=0.7)
            plt.title(f'Distribution Analysis: {numeric_cols[0].capitalize()}', fontsize=14, fontweight='bold')
            plt.xlabel(numeric_cols[0].capitalize())
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig("Results/visualization/ai_visual_4.png", dpi=96, format='png', bbox_inches='tight')
            plt.close()
            vis_count += 1
            print("✅ Saved: ai_visual_4.png (Histogram)")
        except Exception as e:
            print(f"⚠️ Histogram generation failed: {e}")

    # 5. SCATTER PLOT: If numeric cols >= 2
    if len(numeric_cols) >= 2:
        try:
            plt.figure(figsize=(10, 6))
            # Sample if too large for performance
            df_sample = df.sample(n=min(1000, len(df)), random_state=42) if len(df) > 1000 else df
            sns.scatterplot(x=numeric_cols[0], y=numeric_cols[1], data=df_sample, alpha=0.6, s=50)
            plt.title(f'{numeric_cols[1].capitalize()} vs {numeric_cols[0].capitalize()}', fontsize=14, fontweight='bold')
            plt.xlabel(numeric_cols[0].capitalize())
            plt.ylabel(numeric_cols[1].capitalize())
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("Results/visualization/ai_visual_5.png", dpi=96, format='png', bbox_inches='tight')
            plt.close()
            vis_count += 1
            print("✅ Saved: ai_visual_5.png (Scatter Plot)")
        except Exception as e:
            print(f"⚠️ Scatter plot generation failed: {e}")

    print(f"✅ Generated {vis_count} professional visualizations using smart deterministic logic.")


def generate_trends_visualizations(df):
    """
    Generate visualizations focused on trends and patterns.
    Creates line charts, bar charts, and time series patterns.
    """
    print("📈 Generating trend-focused visualizations...")
    
    os.makedirs("Results/visualization", exist_ok=True)
    
    # Clean column names
    df.columns = df.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (10, 6)
    })
    
    vis_count = 0
    
    # 1. Line chart for trends over time (if applicable)
    if len(numeric_cols) > 0:
        # Try to find date/time columns or use index
        date_cols = [col for col in df.columns if any(term in col.lower() for term in ['date', 'time', 'year', 'month', 'day'])]
        if date_cols and len(numeric_cols) > 0:
            try:
                df_temp = df.copy()
                df_temp[date_cols[0]] = pd.to_datetime(df_temp[date_cols[0]], errors='coerce')
                df_temp = df_temp.dropna(subset=[date_cols[0]])
                if len(df_temp) > 0:
                    plt.figure(figsize=(10, 6))
                    for col in numeric_cols[:3]:  # Show up to 3 numeric columns
                        plt.plot(df_temp[date_cols[0]], df_temp[col], label=col, marker='o', markersize=3)
                    plt.xlabel(date_cols[0])
                    plt.ylabel('Value')
                    plt.title('Trend Analysis Over Time', fontsize=14, fontweight='bold')
                    plt.legend()
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig("Results/visualization/trend_time_series.png", dpi=96, bbox_inches='tight')
                    plt.close()
                    vis_count += 1
                    print("✅ Saved: trend_time_series.png")
            except:
                pass
    
    # 2. Bar chart for categorical trends
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        plt.figure(figsize=(10, 6))
        top_cat = categorical_cols[0]
        top_num = numeric_cols[0]
        df_grouped = df.groupby(top_cat)[top_num].sum().sort_values(ascending=False).head(10)
        sns.barplot(x=df_grouped.index, y=df_grouped.values, palette="viridis")
        plt.title(f'Trend Analysis: {top_num.capitalize()} by {top_cat.capitalize()}', fontsize=14, fontweight='bold')
        plt.xlabel(top_cat)
        plt.ylabel(top_num)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig("Results/visualization/trend_categorical.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: trend_categorical.png")
    
    # 3. Correlation heatmap for trend relationships
    if len(numeric_cols) > 1:
        plt.figure(figsize=(10, 8))
        corr = df[numeric_cols[:10]].corr()  # Limit to first 10 for readability
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Trend Relationships: Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig("Results/visualization/trend_correlation.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: trend_correlation.png")
    
    # 4. Multiple line chart for comparing trends
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(10, 6))
        df_sample = df.head(100) if len(df) > 100 else df  # Sample for clarity
        x_range = range(len(df_sample))
        for col in numeric_cols[:3]:
            # Normalize for comparison
            values = df_sample[col].values
            if values.max() != values.min():
                normalized = (values - values.min()) / (values.max() - values.min())
                plt.plot(x_range, normalized, label=col, linewidth=2)
        plt.xlabel('Data Points')
        plt.ylabel('Normalized Value')
        plt.title('Comparative Trend Analysis', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("Results/visualization/trend_comparative.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: trend_comparative.png")
    
    print(f"✅ Generated {vis_count} trend visualizations.")


def generate_anomalies_visualizations(df):
    """
    Generate visualizations focused on anomaly detection.
    Creates box plots, outlier detection plots, and scatter plots with outliers highlighted.
    """
    print("🔍 Generating anomaly detection visualizations...")
    
    os.makedirs("Results/visualization", exist_ok=True)
    
    # Clean column names
    df.columns = df.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (10, 6)
    })
    
    vis_count = 0
    
    # 1. Box plots for outlier detection
    if len(numeric_cols) > 0:
        num_to_plot = min(6, len(numeric_cols))  # Show up to 6 columns
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(numeric_cols[:num_to_plot]):
            if idx < len(axes):
                df[col].dropna().plot(kind='box', ax=axes[idx], vert=True)
                axes[idx].set_title(f'Outlier Detection: {col}', fontweight='bold')
                axes[idx].set_ylabel('Value')
                axes[idx].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(num_to_plot, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Anomaly Detection: Box Plot Analysis', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig("Results/visualization/anomaly_boxplots.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: anomaly_boxplots.png")
    
    # 2. Isolation Forest outlier detection visualization
    if len(numeric_cols) >= 2:
        try:
            df_clean = df[numeric_cols[:5]].dropna()  # Use first 5 numeric columns
            if len(df_clean) > 10:
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outliers = iso_forest.fit_predict(df_clean.iloc[:, :2].values)
                
                plt.figure(figsize=(10, 6))
                normal = df_clean[outliers == 1]
                anomaly = df_clean[outliers == -1]
                
                plt.scatter(normal.iloc[:, 0], normal.iloc[:, 1], c='blue', label='Normal', alpha=0.6, s=50)
                plt.scatter(anomaly.iloc[:, 0], anomaly.iloc[:, 1], c='red', label='Anomaly', alpha=0.8, s=100, marker='x')
                plt.xlabel(numeric_cols[0])
                plt.ylabel(numeric_cols[1])
                plt.title('Anomaly Detection: Isolation Forest Results', fontsize=14, fontweight='bold')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig("Results/visualization/anomaly_isolation_forest.png", dpi=96, bbox_inches='tight')
                plt.close()
                vis_count += 1
                print("✅ Saved: anomaly_isolation_forest.png")
        except Exception as e:
            print(f"⚠️ Isolation Forest visualization skipped: {e}")
    
    # 3. Z-score based outlier visualization
    if len(numeric_cols) > 0:
        plt.figure(figsize=(12, 8))
        num_cols_to_show = min(4, len(numeric_cols))
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(numeric_cols[:num_cols_to_show]):
            if idx < len(axes):
                data = df[col].dropna()
                z_scores = np.abs(stats.zscore(data))
                outliers = z_scores > 3
                
                axes[idx].scatter(range(len(data)), data, c=outliers, cmap='RdYlGn', alpha=0.6, s=30)
                axes[idx].axhline(y=data[~outliers].mean() + 3 * data[~outliers].std(), 
                                color='r', linestyle='--', label='Upper Limit (3σ)')
                axes[idx].axhline(y=data[~outliers].mean() - 3 * data[~outliers].std(), 
                                color='r', linestyle='--', label='Lower Limit (3σ)')
                axes[idx].set_title(f'Z-Score Outliers: {col}', fontweight='bold')
                axes[idx].set_xlabel('Data Point')
                axes[idx].set_ylabel('Value')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
        
        plt.suptitle('Anomaly Detection: Z-Score Analysis (Outliers in Red)', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig("Results/visualization/anomaly_zscore.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: anomaly_zscore.png")
    
    # 4. Distribution comparison for anomalies
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(10, 6))
        for col in numeric_cols[:3]:
            data = df[col].dropna()
            if len(data) > 0:
                sns.histplot(data, kde=True, alpha=0.5, label=col)
        plt.title('Distribution Analysis: Identifying Deviations', fontsize=14, fontweight='bold')
        plt.xlabel('Value')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("Results/visualization/anomaly_distribution.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: anomaly_distribution.png")
    
    print(f"✅ Generated {vis_count} anomaly detection visualizations.")


def generate_actions_visualizations(df):
    """
    Generate visualizations focused on business actions and recommendations.
    Creates feature importance charts, performance metrics, and actionable insights.
    """
    print("💡 Generating business action visualizations...")
    
    os.makedirs("Results/visualization", exist_ok=True)
    
    # Clean column names
    df.columns = df.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
    
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.figsize": (10, 6)
    })
    
    vis_count = 0
    
    # 1. Feature importance / Top performers
    if len(numeric_cols) > 0:
        # Calculate variance/importance of each numeric column
        importance_scores = {}
        for col in numeric_cols:
            data = df[col].dropna()
            if len(data) > 0:
                # Use coefficient of variation as importance metric
                if data.mean() != 0:
                    importance_scores[col] = data.std() / abs(data.mean())
                else:
                    importance_scores[col] = data.std()
        
        if importance_scores:
            sorted_importance = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)[:10]
            features, scores = zip(*sorted_importance)
            
            plt.figure(figsize=(10, 6))
            sns.barplot(x=list(scores), y=list(features), palette="mako")
            plt.xlabel('Variability Score (Std/Mean)')
            plt.ylabel('Feature')
            plt.title('Key Business Drivers: Feature Importance Analysis', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig("Results/visualization/action_feature_importance.png", dpi=96, bbox_inches='tight')
            plt.close()
            vis_count += 1
            print("✅ Saved: action_feature_importance.png")
    
    # 2. Performance metrics comparison
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        plt.figure(figsize=(12, 6))
        cat_col = categorical_cols[0]
        num_cols = numeric_cols[:3]  # Compare top 3 numeric metrics
        
        x_pos = np.arange(len(df[cat_col].unique()[:10]))  # Top 10 categories
        width = 0.25
        
        categories = df[cat_col].value_counts().head(10).index
        for idx, num_col in enumerate(num_cols):
            values = [df[df[cat_col] == cat][num_col].mean() for cat in categories]
            plt.bar(x_pos + idx * width, values, width, label=num_col, alpha=0.8)
        
        plt.xlabel(cat_col)
        plt.ylabel('Average Value')
        plt.title('Performance Comparison: Key Metrics by Category', fontsize=14, fontweight='bold')
        plt.xticks(x_pos + width, categories, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.savefig("Results/visualization/action_performance_comparison.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: action_performance_comparison.png")
    
    # 3. Pareto chart for top actionable items
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        cat_col = categorical_cols[0]
        num_col = numeric_cols[0]
        
        df_grouped = df.groupby(cat_col)[num_col].sum().sort_values(ascending=False).head(15)
        cumulative_pct = (df_grouped.cumsum() / df_grouped.sum() * 100)
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        ax1.bar(range(len(df_grouped)), df_grouped.values, color='steelblue', alpha=0.7)
        ax1.set_xlabel(cat_col)
        ax1.set_ylabel(f'Total {num_col}', color='steelblue')
        ax1.set_xticks(range(len(df_grouped)))
        ax1.set_xticklabels(df_grouped.index, rotation=45, ha='right')
        ax1.tick_params(axis='y', labelcolor='steelblue')
        
        ax2 = ax1.twinx()
        ax2.plot(range(len(df_grouped)), cumulative_pct.values, color='red', marker='o', linewidth=2, markersize=6)
        ax2.set_ylabel('Cumulative Percentage', color='red')
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.set_ylim([0, 105])
        
        plt.title('Pareto Analysis: Focus Areas for Business Action', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig("Results/visualization/action_pareto.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: action_pareto.png")
    
    # 4. Scatter plot showing actionable insights (high impact areas)
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(10, 6))
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        scatter = plt.scatter(df[x_col], df[y_col], c=df[numeric_cols[2] if len(numeric_cols) > 2 else numeric_cols[0]], 
                             cmap='viridis', alpha=0.6, s=50)
        plt.colorbar(scatter, label=numeric_cols[2] if len(numeric_cols) > 2 else numeric_cols[0])
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title('Action Planning: Multi-Dimensional Business View', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("Results/visualization/action_insights.png", dpi=96, bbox_inches='tight')
        plt.close()
        vis_count += 1
        print("✅ Saved: action_insights.png")
    
    print(f"✅ Generated {vis_count} business action visualizations.")

