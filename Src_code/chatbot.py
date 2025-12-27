import pandas as pd
import json
import os
from typing import List, Dict

# Use OpenAI for chatbot
try:
    from langchain_openai import ChatOpenAI
    USE_OPENAI = True
except ImportError:
    try:
        from langchain_groq import ChatGroq
        USE_OPENAI = False
        print("⚠️ langchain-openai not found, falling back to Groq")
    except ImportError:
        print("⚠️ No LLM library found. Install langchain-openai or langchain-groq")
        USE_OPENAI = None

# Get OpenAI API key from environment
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

def get_dataset_context(df: pd.DataFrame) -> str:
    """
    Generate a comprehensive context summary of the dataset for the chatbot.
    Uses df.describe() for efficiency.
    """
    if df is None or df.empty:
        return "No dataset loaded."
    
    # Clean column names
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    numeric_cols = df_clean.select_dtypes(include='number').columns.tolist()
    categorical_cols = df_clean.select_dtypes(exclude='number').columns.tolist()
    
    context_parts = []
    
    # Basic info
    context_parts.append(f"Dataset Overview:")
    context_parts.append(f"- Total Rows: {len(df_clean):,}")
    context_parts.append(f"- Total Columns: {len(df_clean.columns)}")
    context_parts.append(f"- Number Columns: {len(numeric_cols)}")
    context_parts.append(f"- Category/Text Columns: {len(categorical_cols)}")
    
    # Column names
    context_parts.append(f"\nColumn Names:")
    context_parts.append(f"- Number Columns: {', '.join(numeric_cols[:10])}")
    if len(numeric_cols) > 10:
        context_parts.append(f"  (and {len(numeric_cols) - 10} more number columns)")
    context_parts.append(f"- Category Columns: {', '.join(categorical_cols[:10])}")
    if len(categorical_cols) > 10:
        context_parts.append(f"  (and {len(categorical_cols) - 10} more category columns)")
    
    # Statistical summary for numeric columns (simplified language)
    if len(numeric_cols) > 0:
        context_parts.append(f"\nNumber Column Summary:")
        stats = df_clean[numeric_cols].describe()
        for col in numeric_cols[:10]:  # Limit to first 10 for context size
            col_stats = stats[col]
            avg_val = round(col_stats['mean'], 2)
            min_val = round(col_stats['min'], 2)
            max_val = round(col_stats['max'], 2)
            context_parts.append(
                f"- {col}: average={avg_val}, lowest={min_val}, highest={max_val}"
            )
    
    # Categorical distributions
    if len(categorical_cols) > 0:
        context_parts.append(f"\nCategorical Column Distributions (Top 5 values):")
        for col in categorical_cols[:5]:  # Limit to first 5 categories
            try:
                top_values = df_clean[col].value_counts().head(5)
                context_parts.append(f"- {col}: {dict(top_values)}")
            except:
                pass
    
    # Check for date columns
    date_cols = [col for col in df_clean.columns if any(term in col.lower() for term in ['date', 'time', 'year', 'month', 'day'])]
    if date_cols:
        context_parts.append(f"\nDate/Time Columns: {', '.join(date_cols)}")
    
    return "\n".join(context_parts)


def get_chatbot_response(user_query: str, df: pd.DataFrame, conversation_history: List[Dict[str, str]] = None) -> str:
    """
    Generate a chatbot response based on user query and dataset context.
    
    Args:
        user_query: The user's question
        df: The dataset DataFrame
        conversation_history: List of previous messages [{"role": "user/assistant", "content": "..."}]
    
    Returns:
        str: The chatbot's response
    """
    if USE_OPENAI is None:
        return "❌ No LLM available. Please install langchain-openai or langchain-groq."
    
    if df is None or df.empty:
        return "⚠️ No dataset loaded. Please upload a dataset first."
    
    # Get dataset context
    dataset_context = get_dataset_context(df)
    
    # Build conversation context
    conversation_context = ""
    if conversation_history:
        # Include last 5 exchanges for context (to keep prompt size manageable)
        recent_history = conversation_history[-10:]  # Last 10 messages (5 exchanges)
        conversation_context = "\n\nPrevious Conversation:\n"
        for msg in recent_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            conversation_context += f"{role.capitalize()}: {content}\n"
    
    # Build the prompt
    prompt = f"""You are a friendly and approachable Data Assistant. Your goal is to help users understand their data in simple, conversational language - like explaining to a friend, not a technical expert.

Current Dataset Context:
{dataset_context}
{conversation_context}

User Question: {user_query}

Instructions:
- Answer in a warm, conversational tone - avoid technical jargon and mathematical formulas
- Use everyday language instead of statistical terms (e.g., say "average" not "mean", "spread out" not "standard deviation")
- Be concise but helpful (2-4 sentences typically)
- When mentioning numbers, round them to make them easy to understand (e.g., "about 1,500" instead of "1,523.47")
- Focus on what the data means in practical terms, not just the numbers
- If the question requires data that isn't in the context, say so politely
- Use the statistical summaries provided, but explain them in simple terms
- Be friendly, encouraging, and make the user feel comfortable asking questions
- If the question is about the dataset structure, explain it clearly without technical complexity

Your Response:"""

    # Initialize the model
    try:
        if USE_OPENAI:
            if OPENAI_API_KEY:
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=OPENAI_API_KEY)
            else:
                # Try to get from environment variable (langchain_openai reads OPENAI_API_KEY automatically)
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
        else:
            # Fallback to Groq if OpenAI not available
            from langchain_groq import ChatGroq
            GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
            if GROQ_API_KEY:
                llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1, api_key=GROQ_API_KEY)
            else:
                llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1)
        
        response = llm.invoke(prompt)
        response_content = response.content if hasattr(response, 'content') else str(response)
        
        return response_content.strip()
    
    except Exception as e:
        return f"❌ Error generating response: {str(e)}\n\nPlease check your API key configuration. Make sure OPENAI_API_KEY is set in your environment."


def query_dataset_directly(df: pd.DataFrame, query: str) -> str:
    """
    Attempt to answer simple queries by directly querying the dataset.
    This provides fast answers for basic questions without LLM calls.
    """
    if df is None or df.empty:
        return None
    
    df_clean = df.copy()
    df_clean.columns = df_clean.columns.str.strip().str.replace("\xa0", "", regex=True).str.lower()
    
    query_lower = query.lower()
    
    # Direct dataset queries (fast, no LLM needed)
    try:
        # "How many rows?"
        if any(phrase in query_lower for phrase in ["how many rows", "number of rows", "total rows", "row count"]):
            row_count = len(df_clean)
            return f"Your dataset has **{row_count:,}** rows of data. That's quite a bit of information to work with!"
        
        # "How many columns?"
        if any(phrase in query_lower for phrase in ["how many columns", "number of columns", "total columns", "column count"]):
            col_count = len(df_clean.columns)
            return f"Your dataset has **{col_count}** columns. Each column represents a different piece of information about your data."
        
        # "What are the column names?"
        if any(phrase in query_lower for phrase in ["column names", "what columns", "list columns", "column list"]):
            numeric_cols = df_clean.select_dtypes(include='number').columns.tolist()
            categorical_cols = df_clean.select_dtypes(exclude='number').columns.tolist()
            result = f"Here are the columns in your dataset:\n\n"
            result += f"**Numbers/Values ({len(numeric_cols)}):** {', '.join(numeric_cols[:15])}"
            if len(numeric_cols) > 15:
                result += f" (and {len(numeric_cols) - 15} more)"
            if len(categorical_cols) > 0:
                result += f"\n\n**Categories/Text ({len(categorical_cols)}):** {', '.join(categorical_cols[:15])}"
                if len(categorical_cols) > 15:
                    result += f" (and {len(categorical_cols) - 15} more)"
            return result
        
        # "What is the mean/average of [column]?"
        numeric_cols = df_clean.select_dtypes(include='number').columns.tolist()
        for col in numeric_cols:
            if col in query_lower and any(word in query_lower for word in ["mean", "average", "avg"]):
                mean_val = df_clean[col].mean()
                rounded_val = round(mean_val, 2) if mean_val < 1000 else round(mean_val, 0)
                return f"The average value for **{col}** is about **{rounded_val:,.2f}**. This gives you a sense of the typical value in this column."
        
        # "What is the max/min of [column]?"
        for col in numeric_cols:
            if col in query_lower:
                if "max" in query_lower or "maximum" in query_lower or "highest" in query_lower:
                    max_val = df_clean[col].max()
                    rounded_val = round(max_val, 2) if max_val < 1000 else round(max_val, 0)
                    return f"The highest value in **{col}** is **{rounded_val:,.2f}**. This is the peak value found in your data."
                if "min" in query_lower or "minimum" in query_lower or "lowest" in query_lower:
                    min_val = df_clean[col].min()
                    rounded_val = round(min_val, 2) if min_val < 1000 else round(min_val, 0)
                    return f"The lowest value in **{col}** is **{rounded_val:,.2f}**. This is the smallest value found in your data."
        
    except Exception as e:
        pass  # Fall back to LLM if direct query fails
    
    return None  # Return None to trigger LLM response

