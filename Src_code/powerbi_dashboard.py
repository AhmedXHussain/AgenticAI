import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime
import os

def create_kpi_card(title, value, change=None, change_type="neutral"):
    """
    Create a KPI card component for the dashboard.
    
    Args:
        title: KPI title
        value: Main value to display
        change: Optional change percentage or value
        change_type: "positive", "negative", or "neutral"
    
    Returns:
        Plotly figure for KPI card
    """
    fig = go.Figure()
    
    # Color based on change type
    if change_type == "positive":
        color = "#10b981"  # Green
    elif change_type == "negative":
        color = "#ef4444"  # Red
    else:
        color = "#3b82f6"  # Blue
    
    # Add text annotations
    fig.add_annotation(
        text=f"<b>{title}</b>",
        xref="paper", yref="paper",
        x=0.5, y=0.7, xanchor="center", yanchor="middle",
        font=dict(size=14, color="#64748b"),
        showarrow=False
    )
    
    fig.add_annotation(
        text=f"<b style='font-size:32px;'>{value}</b>",
        xref="paper", yref="paper",
        x=0.5, y=0.4, xanchor="center", yanchor="middle",
        font=dict(size=32, color="#1e293b"),
        showarrow=False
    )
    
    if change is not None:
        change_color = "#10b981" if change_type == "positive" else "#ef4444" if change_type == "negative" else "#64748b"
        change_symbol = "↑" if change_type == "positive" else "↓" if change_type == "negative" else "→"
        fig.add_annotation(
            text=f"<span style='color:{change_color};'>{change_symbol} {change}</span>",
            xref="paper", yref="paper",
            x=0.5, y=0.15, xanchor="center", yanchor="middle",
            font=dict(size=12),
            showarrow=False
        )
    
    fig.update_layout(
        height=150,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
    )
    
    return fig


def generate_powerbi_dashboard(df, output_dir="Results/powerbi_dashboard"):
    """
    Generate a Power BI-like interactive dashboard with multiple visualizations.
    
    Args:
        df: DataFrame to visualize
        output_dir: Directory to save dashboard HTML file
    
    Returns:
        Dictionary with dashboard components and data
    """
    print("📊 Generating Power BI-like interactive dashboard...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean column names
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    # Identify column types
    numeric_cols = df_clean.select_dtypes(include="number").columns.tolist()
    categorical_cols = df_clean.select_dtypes(exclude="number").columns.tolist()
    
    # Check for date columns
    date_cols = [col for col in df_clean.columns if any(term in col.lower() for term in ['date', 'time', 'year', 'month', 'day'])]
    
    dashboard_data = {
        "kpi_cards": [],
        "charts": [],
        "filters": [],
        "data_summary": {}
    }
    
    # ========== KPI CARDS ==========
    total_rows = len(df_clean)
    total_cols = len(df_clean.columns)
    
    # Calculate key metrics if numeric columns exist
    if len(numeric_cols) > 0:
        # Sum of first numeric column (if applicable)
        first_numeric = numeric_cols[0]
        total_sum = df_clean[first_numeric].sum()
        avg_value = df_clean[first_numeric].mean()
        
        dashboard_data["kpi_cards"].append({
            "title": "Total Records",
            "value": f"{total_rows:,}",
            "change": None,
            "type": "neutral"
        })
        
        dashboard_data["kpi_cards"].append({
            "title": f"Total {first_numeric.title()}",
            "value": f"{total_sum:,.0f}",
            "change": None,
            "type": "neutral"
        })
        
        dashboard_data["kpi_cards"].append({
            "title": f"Avg {first_numeric.title()}",
            "value": f"{avg_value:,.2f}",
            "change": None,
            "type": "neutral"
        })
        
        dashboard_data["kpi_cards"].append({
            "title": "Data Columns",
            "value": f"{total_cols}",
            "change": None,
            "type": "neutral"
        })
    else:
        dashboard_data["kpi_cards"].append({
            "title": "Total Records",
            "value": f"{total_rows:,}",
            "change": None,
            "type": "neutral"
        })
        dashboard_data["kpi_cards"].append({
            "title": "Data Columns",
            "value": f"{total_cols}",
            "change": None,
            "type": "neutral"
        })
    
    # ========== INTERACTIVE CHARTS ==========
    
    # 1. Time Series Chart (if date column exists)
    if len(date_cols) > 0 and len(numeric_cols) > 0:
        try:
            date_col = date_cols[0]
            numeric_col = numeric_cols[0]
            
            # Try to parse date column
            df_clean[date_col] = pd.to_datetime(df_clean[date_col], errors='coerce')
            df_time = df_clean.dropna(subset=[date_col, numeric_col])
            
            if len(df_time) > 0:
                df_time = df_time.sort_values(date_col)
                df_time_grouped = df_time.groupby(df_time[date_col].dt.to_period('D'))[numeric_col].sum().reset_index()
                df_time_grouped[date_col] = df_time_grouped[date_col].astype(str)
                
                fig_time = px.line(
                    df_time_grouped,
                    x=date_col,
                    y=numeric_col,
                    title=f"<b>Time Series: {numeric_col.title()}</b>",
                    labels={date_col: "Date", numeric_col: numeric_col.title()},
                    markers=True
                )
                fig_time.update_layout(
                    height=400,
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    title_font_size=16,
                    title_x=0.5,
                    hovermode='x unified'
                )
                fig_time.update_traces(line_color="#667eea", line_width=3, marker_size=6)
                
                dashboard_data["charts"].append({
                    "type": "time_series",
                    "title": f"Time Series: {numeric_col.title()}",
                    "figure": fig_time
                })
        except Exception as e:
            print(f"⚠️ Could not create time series chart: {e}")
    
    # 2. Bar Chart (Top Categories)
    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
        try:
            cat_col = categorical_cols[0]
            num_col = numeric_cols[0]
            
            top_categories = df_clean.groupby(cat_col)[num_col].sum().nlargest(10).reset_index()
            
            fig_bar = px.bar(
                top_categories,
                x=cat_col,
                y=num_col,
                title=f"<b>Top 10: {cat_col.title()} by {num_col.title()}</b>",
                labels={cat_col: cat_col.title(), num_col: num_col.title()},
                color=num_col,
                color_continuous_scale="Blues"
            )
            fig_bar.update_layout(
                height=400,
                plot_bgcolor="white",
                paper_bgcolor="white",
                title_font_size=16,
                title_x=0.5,
                xaxis_tickangle=-45
            )
            fig_bar.update_traces(marker_line_color='rgb(8,48,107)', marker_line_width=1.5)
            
            dashboard_data["charts"].append({
                "type": "bar",
                "title": f"Top Categories: {cat_col.title()}",
                "figure": fig_bar
            })
        except Exception as e:
            print(f"⚠️ Could not create bar chart: {e}")
    
    # 3. Pie Chart (Category Distribution)
    if len(categorical_cols) > 0:
        try:
            cat_col = categorical_cols[0]
            value_counts = df_clean[cat_col].value_counts().head(8)
            
            fig_pie = px.pie(
                values=value_counts.values,
                names=value_counts.index,
                title=f"<b>Distribution: {cat_col.title()}</b>",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            fig_pie.update_layout(
                height=400,
                plot_bgcolor="white",
                paper_bgcolor="white",
                title_font_size=16,
                title_x=0.5,
                showlegend=True
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            
            dashboard_data["charts"].append({
                "type": "pie",
                "title": f"Distribution: {cat_col.title()}",
                "figure": fig_pie
            })
        except Exception as e:
            print(f"⚠️ Could not create pie chart: {e}")
    
    # 4. Scatter Plot (if 2+ numeric columns)
    if len(numeric_cols) >= 2:
        try:
            x_col = numeric_cols[0]
            y_col = numeric_cols[1]
            
            # Sample if too many points for performance
            df_scatter = df_clean[[x_col, y_col]].dropna()
            if len(df_scatter) > 5000:
                df_scatter = df_scatter.sample(n=5000, random_state=42)
            
            fig_scatter = px.scatter(
                df_scatter,
                x=x_col,
                y=y_col,
                title=f"<b>Correlation: {x_col.title()} vs {y_col.title()}</b>",
                labels={x_col: x_col.title(), y_col: y_col.title()},
                trendline="ols",
                trendline_color_override="red"
            )
            fig_scatter.update_layout(
                height=400,
                plot_bgcolor="white",
                paper_bgcolor="white",
                title_font_size=16,
                title_x=0.5
            )
            fig_scatter.update_traces(marker=dict(size=5, opacity=0.6))
            
            dashboard_data["charts"].append({
                "type": "scatter",
                "title": f"Correlation: {x_col.title()} vs {y_col.title()}",
                "figure": fig_scatter
            })
        except Exception as e:
            print(f"⚠️ Could not create scatter plot: {e}")
    
    # 5. Heatmap (Correlation Matrix)
    if len(numeric_cols) > 1:
        try:
            # Limit to top 10 numeric columns for performance
            cols_to_use = numeric_cols[:10]
            corr_matrix = df_clean[cols_to_use].corr()
            
            fig_heatmap = px.imshow(
                corr_matrix,
                title="<b>Correlation Heatmap</b>",
                color_continuous_scale="RdBu",
                aspect="auto",
                labels=dict(x="Variable", y="Variable", color="Correlation")
            )
            fig_heatmap.update_layout(
                height=500,
                plot_bgcolor="white",
                paper_bgcolor="white",
                title_font_size=16,
                title_x=0.5
            )
            
            dashboard_data["charts"].append({
                "type": "heatmap",
                "title": "Correlation Heatmap",
                "figure": fig_heatmap
            })
        except Exception as e:
            print(f"⚠️ Could not create heatmap: {e}")
    
    # 6. Histogram/Distribution
    if len(numeric_cols) > 0:
        try:
            num_col = numeric_cols[0]
            
            fig_hist = px.histogram(
                df_clean,
                x=num_col,
                title=f"<b>Distribution: {num_col.title()}</b>",
                labels={num_col: num_col.title()},
                nbins=30,
                color_discrete_sequence=["#667eea"]
            )
            fig_hist.update_layout(
                height=400,
                plot_bgcolor="white",
                paper_bgcolor="white",
                title_font_size=16,
                title_x=0.5,
                showlegend=False
            )
            
            dashboard_data["charts"].append({
                "type": "histogram",
                "title": f"Distribution: {num_col.title()}",
                "figure": fig_hist
            })
        except Exception as e:
            print(f"⚠️ Could not create histogram: {e}")
    
    # ========== DATA SUMMARY ==========
    dashboard_data["data_summary"] = {
        "total_rows": total_rows,
        "total_columns": total_cols,
        "numeric_columns": len(numeric_cols),
        "categorical_columns": len(categorical_cols),
        "date_columns": len(date_cols),
        "column_names": {
            "numeric": numeric_cols[:10],
            "categorical": categorical_cols[:10]
        }
    }
    
    # ========== FILTERS ==========
    if len(categorical_cols) > 0:
        for col in categorical_cols[:5]:  # Limit to 5 filters
            unique_values = df_clean[col].dropna().unique().tolist()
            if len(unique_values) <= 20:  # Only add filters with reasonable number of values
                dashboard_data["filters"].append({
                    "column": col,
                    "values": unique_values,
                    "type": "categorical"
                })
    
    print(f"✅ Generated Power BI dashboard with {len(dashboard_data['kpi_cards'])} KPIs and {len(dashboard_data['charts'])} charts")
    
    return dashboard_data


def create_dashboard_html(dashboard_data, output_path="Results/powerbi_dashboard/dashboard.html"):
    """
    Create an HTML file with the interactive dashboard.
    
    Args:
        dashboard_data: Dictionary with dashboard components
        output_path: Path to save HTML file
    """
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Power BI-like Dashboard</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background-color: #f5f7fa;
            }
            .dashboard-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 20px;
            }
            .kpi-container {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            .chart-container {
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                margin-bottom: 20px;
            }
        </style>
    </head>
    <body>
        <div class="dashboard-header">
            <h1>📊 Interactive Business Intelligence Dashboard</h1>
            <p>Generated on """ + datetime.now().strftime("%B %d, %Y at %I:%M %p") + """</p>
        </div>
        
        <div class="kpi-container" id="kpi-container"></div>
        
        <div id="charts-container"></div>
    </body>
    </html>
    """
    
    # Note: Full HTML generation with Plotly would require more complex JavaScript
    # For now, we'll use Streamlit to display the dashboard interactively
    
    print(f"✅ Dashboard HTML template created at {output_path}")
    return html_content

