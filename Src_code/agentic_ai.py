import pandas as pd
import json
import os

# Try to import ChatGroq, fallback to ChatOpenAI if not available
try:
    from langchain_groq import ChatGroq
    USE_GROQ = True
except ImportError:
    try:
        from langchain_openai import ChatOpenAI
        USE_GROQ = False
        print("⚠️ langchain-groq not found, falling back to OpenAI")
    except ImportError:
        print("⚠️ No LLM library found. Install langchain-groq or langchain-openai")
        USE_GROQ = None

# Get Groq API key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

def generate_ai_insights(df):
    """
    Uses LLM (Groq/Llama-3 or OpenAI) to produce 20–25 deep insights from any dataset.
    Works dynamically based on dataset columns.
    OPTIMIZED: Uses Groq with llama-3.1-8b-instant + df.describe() for maximum speed.
    """
    # Identify numeric and categorical columns
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(exclude='number').columns.tolist()

    # PERFORMANCE OPTIMIZATION: Use df.describe() instead of full dataset
    # This provides statistical summary (mean, std, min, max, quartiles) without sending all rows
    stats_summary = {}
    if len(numeric_cols) > 0:
        stats_summary = df[numeric_cols].describe().to_dict()
    
    # Get sample of categorical value counts (top 10 per category)
    categorical_summary = {}
    for col in categorical_cols[:5]:  # Limit to first 5 categorical columns
        try:
            categorical_summary[col] = df[col].value_counts().head(10).to_dict()
        except:
            pass

    # Create structured dataset summary with optimized data
    dataset_summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_statistics": stats_summary,  # Statistical summary instead of raw data
        "categorical_distributions": categorical_summary,  # Top values per category
    }

    # Convert the summary to a JSON string safely (outside the f-string)
    dataset_json = json.dumps(dataset_summary, indent=2)

    # Build the LLM prompt - OPTIMIZED for 20-25 insights
    prompt = f"""
You are an expert Data Science and Business Intelligence Analyst.

The user has provided a dataset with the following statistical summary and structure:
{dataset_json}

Your task:
- Perform a thorough analytical review and extract **20–25 meaningful, data-driven insights**.
- Each insight should be concise, specific, and written in **natural business language** — no placeholders or generic statements.
- Do not use placeholders like "$X" or "Region B" - use actual column names and patterns from the data.
- Avoid numbering (no "Insight 1", "Insight 2", etc.).
- Instead, organize your response into short **paragraphs or bullet points**, grouped by themes such as:
  • Sales and Profit Trends  
  • Customer Behavior  
  • Regional or Category Insights  
  • Discount and Pricing Patterns  
  • Operational or Shipping Observations 
  • Statistical Patterns (use the provided statistics: mean, std, min, max, quartiles)
  • Strategic Recommendations 

Each insight should:
- Reference real patterns from the statistical summary (mean, std, distributions, value counts).
- Analyze relationships between numeric columns using the correlation patterns implied by the statistics.
- Identify category-based performance differences using the categorical distributions.
- Read like a business consultant's summary — crisp, confident, and actionable.
- Be at least **20 separate insights** (but merge related points naturally for flow).

End your response with a short section titled:
**Strategic Recommendations**
Summarize 3–5 key actions the business could take based on these findings.

"""


    # Initialize the model - OPTIMIZED: Use Groq with Llama-3 for speed
    if USE_GROQ:
        if GROQ_API_KEY:
            llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, api_key=GROQ_API_KEY)
        else:
            print("⚠️ GROQ_API_KEY not found in environment. Trying without explicit key...")
            llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1)
    elif USE_GROQ is False:
        llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
    else:
        print("❌ No LLM available. Skipping insight generation.")
        return

    # Generate insights
    try:
        response = llm.invoke(prompt)
        response_content = response.content if hasattr(response, 'content') else str(response)
    except Exception as e:
        print(f"❌ Error generating insights: {e}")
        response_content = "Error: Could not generate insights. Please check your API key configuration."

    # Save output
    with open("Results/insights.txt", "w", encoding="utf-8") as f:
        f.write(response_content)

    print("✅ 20–25 detailed insights generated and saved to Results/insights.txt.")
